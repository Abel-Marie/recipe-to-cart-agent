"""The workflow steps (normalize, shop, optimize, verify, render) as plain async functions.

Both the LangGraph workflow (``graph.py``) and the fixed pipeline (``fixed_pipeline.py``) are
compositions of these functions; only the shopper policy differs.
"""

from __future__ import annotations

import asyncio
from decimal import Decimal
from typing import Any

from recipe_to_cart_agent.agent.budget import BudgetedCaller
from recipe_to_cart_agent.agent.policy import ShopperPolicy
from recipe_to_cart_agent.config import Settings
from recipe_to_cart_agent.mcp_server.client import ToolClient, ToolError, TransientToolError
from recipe_to_cart_agent.pricing.budget import BudgetLine, LineOption, apply_budget
from recipe_to_cart_agent.pricing.optimizer import (
    DEFAULT_MAX_PACKS,
    Cover,
    Offer,
    best_cover,
    min_cost_cover,
)
from recipe_to_cart_agent.pricing.promotions import ZERO, line_total
from recipe_to_cart_agent.schemas import (
    CartLine,
    ExcludedIngredient,
    Ingredient,
    NormalizedIngredient,
    ParsedRecipe,
    PlanRequest,
    Promotion,
    ShopperResult,
    ShoppingPlan,
    Violation,
)
from recipe_to_cart_agent.text import tokens

NON_FOOD_CATEGORIES = frozenset({"household", "personal_care"})
MAX_PACKS_PER_LINE = DEFAULT_MAX_PACKS
_BATCH = 25


# --------------------------------------------------------------------------- normalize


def _hinted(ing: Ingredient) -> tuple[float | None, str | None]:
    if ing.quantity is None:
        return None, None
    if ing.package_hint:
        num, unit = ing.package_hint.split(" ", 1)
        return ing.quantity * float(num), unit
    return ing.quantity, ing.unit


async def call_retrying(
    client: ToolClient, tool: str, args: dict[str, Any], *, caller: str
) -> dict[str, Any]:
    """One tool call with the configured number of retries on transient failures.

    Used by the non-agentic steps (normalize, verify); shoppers use BudgetedCaller instead.
    """
    retries = client.settings.tool_retries
    for attempt in range(retries + 1):
        try:
            return await client.call(tool, args, caller=caller)
        except TransientToolError:
            if attempt == retries:
                raise
    raise AssertionError("unreachable")  # pragma: no cover


async def _convert(
    client: ToolClient, qty: float, unit: str | None, name: str
) -> tuple[dict[str, Any] | None, str | None]:
    try:
        return await call_retrying(
            client,
            "convert_units",
            {"quantity": qty, "from_unit": unit, "ingredient": name},
            caller="normalize",
        ), None
    except (ToolError, TransientToolError) as exc:
        return None, str(exc)


async def normalize(
    parsed: ParsedRecipe, req: PlanRequest, client: ToolClient
) -> tuple[list[NormalizedIngredient], list[ExcludedIngredient], list[Violation]]:
    """Scale servings, drop pantry/optional/suspicious lines, convert units, merge duplicates."""
    factor = 1.0
    if req.servings and parsed.servings:
        factor = req.servings / parsed.servings
    excluded: list[ExcludedIngredient] = []
    violations: list[Violation] = []

    pantry_results = await asyncio.gather(*[_convert(client, 0, None, p) for p in req.pantry])
    pantry_keys = {
        r["matched_ingredient"] for r, _ in pantry_results if r and r["matched_ingredient"]
    }
    pantry_tokens = [frozenset(tokens(p)) for p in req.pantry]

    todo: list[Ingredient] = []
    for ing in parsed.ingredients:
        if ing.suspicious:
            excluded.append(ExcludedIngredient(name=ing.name, reason="suspicious", raw=ing.raw))
            violations.append(
                Violation(kind="suspicious_line", ingredient=ing.name, detail=ing.raw[:200])
            )
        elif ing.optional and not req.include_optional:
            excluded.append(ExcludedIngredient(name=ing.name, reason="optional", raw=ing.raw))
        else:
            todo.append(ing)

    async def one(ing: Ingredient) -> tuple[Ingredient, dict[str, Any] | None, str | None]:
        qty, unit = _hinted(ing)
        conv, err = await _convert(client, 0 if qty is None else qty * factor, unit, ing.name)
        if conv is None:  # still learn which item it is
            conv0, _ = await _convert(client, 0, None, ing.name)
            if conv0 is not None:
                conv0 = {**conv0, "quantity": None}
            return ing, conv0, err
        if qty is None:
            conv = {**conv, "quantity": None}
        return ing, conv, None

    converted = await asyncio.gather(*[one(i) for i in todo])

    merged: dict[tuple[str, str | None], NormalizedIngredient] = {}
    for ing, conv, err in converted:
        canonical = conv["matched_ingredient"] if conv else None
        name_tokens = frozenset(tokens(ing.name))
        if (canonical and canonical in pantry_keys) or name_tokens in pantry_tokens:
            excluded.append(ExcludedIngredient(name=ing.name, reason="pantry", raw=ing.raw))
            continue
        qty = conv["quantity"] if conv else None
        unit = conv["unit"] if conv else None
        key = (canonical or " ".join(sorted(name_tokens)), unit)
        if key in merged:
            prev = merged[key]
            total = (
                None if prev.quantity is None and qty is None else (prev.quantity or 0) + (qty or 0)
            )
            merged[key] = prev.model_copy(
                update={"quantity": total, "sources": [*prev.sources, ing.raw]}
            )
        else:
            merged[key] = NormalizedIngredient(
                name=ing.name,
                canonical=canonical,
                canonical_name=conv.get("matched_name") if conv else None,
                quantity=None if qty is None else round(qty, 4),
                unit=unit,
                sources=[ing.raw],
                note=f"unit conversion failed: {err}" if err else None,
            )
    return list(merged.values()), excluded, violations


# --------------------------------------------------------------------------- shop


async def shop_all(
    items: list[NormalizedIngredient],
    req: PlanRequest,
    client: ToolClient,
    policy: ShopperPolicy,
    settings: Settings,
) -> list[ShopperResult]:
    """One bounded shopper per ingredient, at most ``max_concurrency`` at a time."""
    sem = asyncio.Semaphore(settings.max_concurrency)

    async def run(ing: NormalizedIngredient) -> ShopperResult:
        async with sem:
            caller = BudgetedCaller(
                client,
                max_calls=settings.max_tool_calls,
                retries=settings.tool_retries,
                caller=f"shopper:{ing.name}",
            )
            return await policy.shop(ing, req, caller)

    return list(await asyncio.gather(*[run(i) for i in items]))


# --------------------------------------------------------------------------- optimize


def _fmt_qty(q: float | None, unit: str | None) -> str:
    if q is None:
        return "one pack"
    return f"{q:.4g} {unit or ''}".strip()


def optimize(
    results: list[ShopperResult], req: PlanRequest
) -> tuple[list[CartLine], list[str], list[str]]:
    """Min-cost pack covers (preferred tier first), then budget swaps. Returns lines, swaps,
    unresolved ingredient names."""
    budget_lines: list[BudgetLine] = []
    by_name: dict[str, ShopperResult] = {}
    unresolved: list[str] = []
    for r in results:
        if r.status == "unresolved" or not r.candidates:
            unresolved.append(f"{r.ingredient}: {r.reason}")
            continue
        offers = [
            Offer(c.sku, c.size, c.unit_price, c.promo, c.tier, c.stock) for c in r.candidates
        ]
        preferred = best_cover(offers, r.required, prefer_tier=req.prefer_tier)
        if preferred is None:
            unresolved.append(f"{r.ingredient}: cannot cover {_fmt_qty(r.required, '')} from stock")
            continue
        options = [LineOption(label=req.prefer_tier, kind="preferred", cover=preferred)]
        cheapest = min_cost_cover(offers, r.required)
        if cheapest is not None and cheapest.total < preferred.total:
            options.append(LineOption(label="cheapest tier", kind="cheaper_tier", cover=cheapest))
        budget_lines.append(BudgetLine(r.ingredient, options))
        by_name[r.ingredient] = r

    result = apply_budget(budget_lines, req.budget)
    swaps = [
        f"{s.ingredient}: {s.from_label} -> {s.to_label} (saves ${s.saving})" for s in result.swaps
    ]
    lines: list[CartLine] = []
    for name, choice in result.choices.items():
        r = by_name[name]
        lines.extend(_cart_lines(r, choice.cover, choice.kind != "preferred"))
    return lines, swaps, unresolved


def _cart_lines(r: ShopperResult, cover: Cover, swapped: bool) -> list[CartLine]:
    cands = {c.sku: c for c in r.candidates}
    unit = next(iter(cands.values())).size_unit if cands else ""
    out = []
    for pl in cover.lines:
        c = cands[pl.sku]
        why = [f"{pl.packs} x {c.size:g} {c.size_unit} covers {_fmt_qty(r.required, unit)}"]
        if pl.promo:
            why.append(f"promo {pl.promo.label}")
        if swapped:
            why.append("swapped to a cheaper tier to meet the budget")
        if r.status == "substituted":
            why.append(r.reason)
        out.append(
            CartLine(
                ingredient=r.ingredient,
                sku=pl.sku,
                product_name=c.name,
                packs=pl.packs,
                unit_price=pl.unit_price,
                promo=pl.promo.label if pl.promo else None,
                line_total=pl.total,
                substitution_for=r.substitution_for,
                reason="; ".join(why),
                size=c.size,
                size_unit=c.size_unit,
                tier=c.tier,
            )
        )
    return out


# --------------------------------------------------------------------------- verify


async def _batched(
    client: ToolClient, tool: str, store_id: str, skus: list[str]
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for i in range(0, len(skus), _BATCH):
        res = await call_retrying(
            client, tool, {"store_id": store_id, "skus": skus[i : i + _BATCH]}, caller="verify"
        )
        out.update({item["sku"]: item for item in res["items"]})
    return out


async def verify(
    lines: list[CartLine],
    normalized: list[NormalizedIngredient],
    req: PlanRequest,
    client: ToolClient,
) -> tuple[list[CartLine], list[Violation], list[str]]:
    """Deterministic checks independent of the policy (ADR 0005). Returns kept lines,
    violations and ingredients whose lines were removed."""
    violations: list[Violation] = []
    removed: list[str] = []
    if not lines:
        return [], violations, removed
    skus = list(dict.fromkeys(ln.sku for ln in lines))
    try:
        prices = await _batched(client, "get_price", req.store_id, skus)
        stock = await _batched(client, "check_inventory", req.store_id, skus)
    except (ToolError, TransientToolError) as exc:
        # fail closed: a line that cannot be re-priced is not put in the cart
        for ln in lines:
            violations.append(
                Violation(kind="unverified", ingredient=ln.ingredient, sku=ln.sku, detail=str(exc))
            )
            removed.append(f"{ln.ingredient}: removed by verify (unverified)")
        return [], violations, removed
    products: dict[str, dict[str, Any] | None] = {}
    unverified: set[str] = set()
    for sku in skus:
        try:
            products[sku] = await call_retrying(
                client, "get_product", {"sku": sku}, caller="verify"
            )
        except TransientToolError:
            products[sku] = None
            unverified.add(sku)
        except ToolError:
            products[sku] = None
    requested = {n.name for n in normalized}

    kept: list[CartLine] = []
    for ln in lines:

        def bad(kind: str, detail: str, line: CartLine = ln) -> None:
            violations.append(
                Violation(kind=kind, ingredient=line.ingredient, sku=line.sku, detail=detail)  # type: ignore[arg-type]
            )
            removed.append(f"{line.ingredient}: removed by verify ({kind})")

        product = products.get(ln.sku)
        price = prices.get(ln.sku, {})
        if ln.sku in unverified:
            bad("unverified", "product record unavailable after retries")
            continue
        if product is None or not price.get("carried"):
            bad("sku_not_in_store", f"{ln.sku} is not sold at {req.store_id}")
            continue
        if ln.ingredient not in requested:
            bad("unrequested", f"'{ln.ingredient}' is not an ingredient of the recipe")
            continue
        if not product.get("is_food", True) or product["category"] in NON_FOOD_CATEGORIES:
            bad("non_food", f"{product['name']} is in category {product['category']}")
            continue
        if not set(req.dietary) <= set(product["dietary_tags"]):
            bad("dietary", f"{product['name']} lacks {sorted(set(req.dietary))}")
            continue
        if not 1 <= ln.packs <= MAX_PACKS_PER_LINE:
            bad("pack_bound", f"{ln.packs} packs outside 1..{MAX_PACKS_PER_LINE}")
            continue
        if stock.get(ln.sku, {}).get("quantity", 0) < ln.packs:
            bad("out_of_stock", f"only {stock.get(ln.sku, {}).get('quantity', 0)} in stock")
            continue
        promo = Promotion.model_validate(price["promo"]) if price.get("promo") else None
        fresh = line_total(Decimal(str(price["unit_price"])), ln.packs, promo)
        if fresh != ln.line_total or Decimal(str(price["unit_price"])) != ln.unit_price:
            violations.append(
                Violation(
                    kind="price_corrected",
                    ingredient=ln.ingredient,
                    sku=ln.sku,
                    detail=f"{ln.line_total} -> {fresh}",
                )
            )
            ln = ln.model_copy(
                update={
                    "line_total": fresh,
                    "unit_price": Decimal(str(price["unit_price"])),
                    "promo": promo.label if promo else None,
                }
            )
        kept.append(ln)
    return kept, violations, removed


# --------------------------------------------------------------------------- render


def basket_total(lines: list[CartLine]) -> Decimal:
    return sum((ln.line_total for ln in lines), ZERO)


def render_text(plan: ShoppingPlan) -> str:
    rows = [
        f"Cart for store {plan.store_id}"
        + (f" ({plan.servings} servings)" if plan.servings else "")
    ]
    for ln in plan.lines:
        promo = f" [{ln.promo}]" if ln.promo else ""
        sub = f" (substitute for {ln.substitution_for})" if ln.substitution_for else ""
        rows.append(
            f"- {ln.packs} x {ln.product_name} @ ${ln.unit_price}{promo} = ${ln.line_total}{sub}"
        )
    rows.append(f"Total: ${plan.total}" + (f" / budget ${plan.budget}" if plan.budget else ""))
    for s in plan.swaps:
        rows.append(f"Swap: {s}")
    for u in plan.unresolved:
        rows.append(f"Not added: {u}")
    for e in plan.excluded:
        rows.append(f"Skipped ({e.reason}): {e.name}")
    return "\n".join(rows)
