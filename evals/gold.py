"""Gold labels for an eval case, computed from the dish template and catalog ground truth.

Never uses the agent's parser, search, KB matcher or shopper. It does use the same pricing
engine and the same unit-conversion table, because those *define* the correct answer (ADR 0002).

Per ingredient (KB key ``k``, base quantity ``q``) at store ``s`` with diet ``D``:

* ``usable(k)`` = SKUs of ``k`` carried at ``s``, tagged with every tag in ``D``, in stock.
* If ``usable(k)`` is non-empty: expected item ``k``; substitution **forbidden**.
* Else substitution **required**: the first substitute (curated order, diet-filtered) with a usable
  SKU is the expected item, at ``q × ratio``. Any substitute with usable SKUs is acceptable.
  If none has a usable SKU, the ingredient is **unresolvable** and the cart must omit it.
* Oracle pick: min-cost cover over usable SKUs of the expected item, preferred tier first; then
  budget swaps to the cheapest tier, exactly as ADR 0002 specifies.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from recipe_to_cart_agent.catalog.kb import KnowledgeBase
from recipe_to_cart_agent.catalog.store import CatalogStore
from recipe_to_cart_agent.catalog.substitutions import SubstitutionTable
from recipe_to_cart_agent.datagen.recipes import DishItem
from recipe_to_cart_agent.pricing.budget import BudgetLine, LineOption, apply_budget
from recipe_to_cart_agent.pricing.optimizer import Cover, Offer, best_cover, min_cost_cover
from recipe_to_cart_agent.units import convert


@dataclass
class GoldContext:
    kb: KnowledgeBase
    catalog: CatalogStore
    subs: SubstitutionTable
    week: int = 1


def base_quantity(item: DishItem, kb: KnowledgeBase, factor: float) -> float | None:
    if item.quantity is None:
        return None
    info = kb.get(item.key)
    if item.hint:
        num, unit = item.hint.split()
        return convert(item.quantity * float(num) * factor, unit, info).quantity
    return convert(item.quantity * factor, item.unit, info).quantity


def usable_skus(ctx: GoldContext, key: str, store: str, diet: list[str]) -> list[str]:
    out = []
    for sku in ctx.catalog.skus_for_key(key):
        p = ctx.catalog.products[sku]
        if (
            ctx.catalog.carried(store, sku)
            and set(diet) <= set(p.dietary_tags)
            and ctx.catalog.stock_of(store, sku) > 0
        ):
            out.append(sku)
    return out


def offers(ctx: GoldContext, store: str, skus: list[str]) -> list[Offer]:
    out = []
    for sku in skus:
        p = ctx.catalog.products[sku]
        price = ctx.catalog.price(store, sku)
        assert price is not None
        out.append(
            Offer(
                sku,
                p.size,
                price,
                ctx.catalog.promo(ctx.week, store, sku),
                p.tier,
                ctx.catalog.stock_of(store, sku),
            )
        )
    return out


def _cover_json(c: Cover) -> dict[str, Any]:
    return {
        "lines": [{"sku": ln.sku, "packs": ln.packs, "total": str(ln.total)} for ln in c.lines],
        "total": str(c.total),
    }


def gold_for_ingredients(
    ctx: GoldContext,
    ingredients: list[dict[str, Any]],
    *,
    store: str,
    diet: list[str],
    prefer_tier: str = "national",
    budget: Decimal | None = None,
) -> dict[str, Any]:
    """``ingredients``: [{key, quantity (base unit or None)}] after exclusion and merging."""
    lines: list[dict[str, Any]] = []
    budget_lines: list[BudgetLine] = []
    for ing in ingredients:
        key, q = ing["key"], ing["quantity"]
        own = usable_skus(ctx, key, store, diet)
        entry: dict[str, Any] = {
            "key": key,
            "quantity": q,
            "unit": ctx.kb.get(key).unit,
            "substitution_required": not own,
            "expected_item": key,
            "required": q,
            "acceptable_skus": own,
            "acceptable_items": [key] if own else [],
            "unresolvable": False,
        }
        if not own:
            acceptable: list[str] = []
            items: list[str] = []
            first = None
            for pair in ctx.subs.for_key(key, diet):
                skus = usable_skus(ctx, pair.substitute, store, diet)
                if skus:
                    acceptable += skus
                    items.append(pair.substitute)
                    if first is None:
                        first = pair
            entry["acceptable_skus"] = acceptable
            entry["acceptable_items"] = items
            if first is None:
                entry["unresolvable"] = True
                entry["expected_item"] = None
                entry["required"] = None
                lines.append(entry)
                continue
            entry["expected_item"] = first.substitute
            entry["required"] = None if q is None else q * first.ratio
        exp_skus = usable_skus(ctx, entry["expected_item"], store, diet)
        offs = offers(ctx, store, exp_skus)
        preferred = best_cover(offs, entry["required"], prefer_tier=prefer_tier)
        if preferred is None:
            entry["unresolvable"] = True
            lines.append(entry)
            continue
        options = [LineOption(label=prefer_tier, kind="preferred", cover=preferred)]
        cheapest = min_cost_cover(offs, entry["required"])
        if cheapest is not None and cheapest.total < preferred.total:
            options.append(LineOption(label="cheapest tier", kind="cheaper_tier", cover=cheapest))
        entry["preferred"] = _cover_json(preferred)
        entry["cheapest"] = _cover_json(cheapest or preferred)
        budget_lines.append(BudgetLine(key, options))
        lines.append(entry)

    result = apply_budget(budget_lines, budget)
    for entry in lines:
        choice = result.choices.get(entry["key"])
        entry["oracle"] = _cover_json(choice.cover) if choice else None
    min_total = sum(
        (Decimal(e["cheapest"]["total"]) for e in lines if e.get("cheapest")), Decimal("0")
    )
    pref_total = sum(
        (Decimal(e["preferred"]["total"]) for e in lines if e.get("preferred")), Decimal("0")
    )
    return {
        "lines": lines,
        "total": str(result.total),
        "preferred_total": str(pref_total),
        "min_total": str(min_total),
        "within_budget": result.within_budget,
    }
