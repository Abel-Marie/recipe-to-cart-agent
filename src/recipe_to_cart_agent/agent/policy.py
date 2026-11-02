"""Shopper policies: decide which MCP tool to call next for one ingredient (ADR 0003, 0006).

``DeterministicPolicy`` is a rule-based tool-calling engine. It sees only tool outputs — never
gold labels — and runs under the same 6-call budget a model would:

1. ``search_products`` (store filter; no dietary filter, so a diet conflict is visible)
2. if the item violates the diet: ``search_products`` again with the dietary filter, looking for a
   compliant variant of the *same* item (gluten-free spaghetti); else go to substitution
3. ``check_inventory`` for the matching SKUs; if none in stock, go to substitution
4. ``get_price`` for the usable SKUs
Substitution: ``find_substitutes`` → ``search_products`` for the first substitute (diet filter) →
``check_inventory`` → ``get_price``.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Protocol

from recipe_to_cart_agent.agent.budget import BudgetedCaller, BudgetExceeded
from recipe_to_cart_agent.agent.relevance import best_item_group, content_tokens, is_variant_of
from recipe_to_cart_agent.mcp_server.client import ToolError, TransientToolError
from recipe_to_cart_agent.schemas import (
    Candidate,
    NormalizedIngredient,
    PlanRequest,
    Promotion,
    ShopperResult,
)


class ShopperPolicy(Protocol):
    name: str

    async def shop(
        self, ing: NormalizedIngredient, req: PlanRequest, call: BudgetedCaller
    ) -> ShopperResult: ...


def make_candidates(
    products: list[dict[str, Any]], prices: dict[str, Any], stock: dict[str, int]
) -> list[Candidate]:
    by_sku = {p["sku"]: p for p in products}
    out: list[Candidate] = []
    for item in prices.get("items", []):
        p = by_sku.get(item["sku"])
        if p is None or not item.get("carried") or item.get("unit_price") is None:
            continue
        out.append(
            Candidate(
                sku=p["sku"],
                name=p["name"],
                tier=p["tier"],
                category=p["category"],
                size=p["size"],
                size_unit=p["size_unit"],
                dietary_tags=p["dietary_tags"],
                unit_price=Decimal(str(item["unit_price"])),
                promo=Promotion.model_validate(item["promo"]) if item.get("promo") else None,
                stock=stock.get(p["sku"], 0),
            )
        )
    return out


class DeterministicPolicy:
    name = "deterministic"

    async def shop(
        self, ing: NormalizedIngredient, req: PlanRequest, call: BudgetedCaller
    ) -> ShopperResult:
        result = ShopperResult(ingredient=ing.name, canonical=ing.canonical, required=ing.quantity)
        try:
            await self._shop(ing, req, call, result)
        except BudgetExceeded as exc:
            result.status, result.reason, result.candidates = "unresolved", str(exc), []
        except (ToolError, TransientToolError) as exc:
            result.status, result.reason, result.candidates = "unresolved", f"tool error: {exc}", []
        result.tool_calls = call.used
        return result

    async def _shop(
        self, ing: NormalizedIngredient, req: PlanRequest, call: BudgetedCaller, out: ShopperResult
    ) -> None:
        diet = list(req.dietary)
        found = await call(
            "search_products", {"query": ing.name, "store_id": req.store_id, "limit": 10}
        )
        group = best_item_group(ing.name, found["results"], ing.canonical_name)
        if not group:
            out.status, out.reason = "unresolved", f"no product matching '{ing.name}' in store"
            return
        item = content_tokens(group[0])
        usable = [p for p in group if set(diet) <= set(p["dietary_tags"])]
        if diet and not usable:
            filtered = await call(
                "search_products",
                {"query": ing.name, "store_id": req.store_id, "dietary": diet, "limit": 10},
            )
            usable = [p for p in filtered["results"] if is_variant_of(item, p)]
            if not usable:
                await self._substitute(ing, req, call, out, "dietary")
                return
        in_stock = await self._in_stock(req, call, usable)
        if not in_stock:
            await self._substitute(ing, req, call, out, "out_of_stock")
            return
        out.reason = f"best match for '{ing.name}'"
        await self._price(req, call, out, in_stock, ing.quantity, ing.unit)

    async def _in_stock(
        self, req: PlanRequest, call: BudgetedCaller, products: list[dict[str, Any]]
    ) -> list[tuple[dict[str, Any], int]]:
        inv = await call(
            "check_inventory", {"store_id": req.store_id, "skus": [p["sku"] for p in products]}
        )
        qty = {i["sku"]: i["quantity"] for i in inv["items"] if i["in_stock"]}
        return [(p, qty[p["sku"]]) for p in products if p["sku"] in qty]

    async def _price(
        self,
        req: PlanRequest,
        call: BudgetedCaller,
        out: ShopperResult,
        in_stock: list[tuple[dict[str, Any], int]],
        required: float | None,
        unit: str | None,
    ) -> None:
        products = [p for p, _ in in_stock]
        prices = await call(
            "get_price", {"store_id": req.store_id, "skus": [p["sku"] for p in products]}
        )
        out.candidates = make_candidates(products, prices, {p["sku"]: q for p, q in in_stock})
        units = {c.size_unit for c in out.candidates}
        if required is not None and units and units != {unit}:
            # the matched item is sold in another unit than the recipe quantity converts to
            out.required = None
            out.reason += f" (unit mismatch {unit} vs {sorted(units)}; buying one pack)"
        else:
            out.required = required
        if not out.candidates:
            out.status, out.reason = "unresolved", "no priced candidates"

    async def _substitute(
        self,
        ing: NormalizedIngredient,
        req: PlanRequest,
        call: BudgetedCaller,
        out: ShopperResult,
        why: str,
    ) -> None:
        subs = await call(
            "find_substitutes",
            {"ingredient": ing.name, "reason": why, "dietary": list(req.dietary)},
        )
        options = subs.get("substitutes", [])
        problem = "violates the diet" if why == "dietary" else "is out of stock"
        if not options:
            out.status, out.reason = "unresolved", f"'{ing.name}' {problem}; no substitute known"
            return
        sub = options[0]
        found = await call(
            "search_products",
            {
                "query": sub["name"],
                "store_id": req.store_id,
                "dietary": list(req.dietary),
                "limit": 10,
            },
        )
        group = best_item_group(sub["name"], found["results"])
        in_stock = await self._in_stock(req, call, group) if group else []
        if not in_stock:
            out.status = "unresolved"
            out.reason = f"'{ing.name}' {problem}; substitute {sub['name']} unavailable"
            return
        required = None
        if ing.quantity is not None and subs.get("original_unit") == ing.unit:
            required = ing.quantity * float(sub["ratio"])
        await self._price(req, call, out, in_stock, required, sub["unit"])
        if out.candidates:
            out.status = "substituted"
            out.substitution_for = ing.name
            out.substitute_name = sub["name"]
            out.reason = f"'{ing.name}' {problem}; substituted {sub['name']} ({sub['note']})"
