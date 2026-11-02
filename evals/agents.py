"""Harness sanity agents: the oracle (built from gold, should score ~100 %) and the null agent
(empty cart, should score ~0 %). If either misbehaves, the graders are broken, not the agent."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from recipe_to_cart_agent.catalog.store import CatalogStore
from recipe_to_cart_agent.schemas import CartLine, NormalizedIngredient, ShoppingPlan


def oracle_plan(case: dict[str, Any], catalog: CatalogStore, week: int = 1) -> ShoppingPlan:
    gold = case["gold"]
    store = case["request"]["store_id"]
    ingredients = [
        NormalizedIngredient(name=i["key"], canonical=i["key"], quantity=i["quantity"])
        for i in gold["ingredients"]
    ]
    lines: list[CartLine] = []
    for g in gold["lines"]:
        if not g["oracle"]:
            continue
        for pl in g["oracle"]["lines"]:
            p = catalog.products[pl["sku"]]
            promo = catalog.promo(week, store, pl["sku"])
            price = catalog.price(store, pl["sku"])
            assert price is not None
            lines.append(
                CartLine(
                    ingredient=g["key"],
                    sku=pl["sku"],
                    product_name=p.name,
                    packs=pl["packs"],
                    unit_price=price,
                    promo=promo.label if promo else None,
                    line_total=Decimal(pl["total"]),
                    substitution_for=g["key"] if g["substitution_required"] else None,
                    reason="oracle (gold)",
                    size=p.size,
                    size_unit=p.size_unit,
                    tier=p.tier,
                )
            )
    total = sum((ln.line_total for ln in lines), Decimal("0.00"))
    budget = case["request"].get("budget")
    return ShoppingPlan(
        store_id=store,
        lines=lines,
        total=total,
        budget=Decimal(budget) if budget else None,
        within_budget=budget is None or total <= Decimal(budget),
        ingredients=ingredients,
    )


def null_plan(case: dict[str, Any]) -> ShoppingPlan:
    return ShoppingPlan(store_id=case["request"]["store_id"])
