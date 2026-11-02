"""Pricing engine tests. CI requires 100 % line coverage of recipe_to_cart_agent.pricing."""

from __future__ import annotations

from decimal import Decimal as D

import pytest

from recipe_to_cart_agent.pricing.budget import (
    BudgetLine,
    LineOption,
    apply_budget,
    basket_total,
)
from recipe_to_cart_agent.pricing.optimizer import (
    Offer,
    best_cover,
    min_cost_cover,
    packs_needed,
    scale_offers,
)
from recipe_to_cart_agent.pricing.promotions import line_total, money, savings
from recipe_to_cart_agent.schemas import Promotion

BOGO = Promotion(type="BOGO", label="Buy 1 Get 1 Free")
PCT15 = Promotion(type="PCT_OFF", label="15% OFF", pct=15)
TWO_FOR_5 = Promotion(type="MULTI_BUY", label="2 for $5.00", bundle_qty=2, bundle_price=D("5.00"))
DOLLAR_OFF = Promotion(type="AMOUNT_OFF", label="$1.00 OFF", amount=D("1.00"))


# --------------------------------------------------------------------------- promotions


@pytest.mark.parametrize(
    ("price", "packs", "promo", "expected"),
    [
        ("2.99", 0, None, "0.00"),
        ("2.99", 3, None, "8.97"),
        ("2.99", 1, BOGO, "2.99"),
        ("2.99", 2, BOGO, "2.99"),
        ("2.99", 3, BOGO, "5.98"),
        ("3.49", 1, PCT15, "2.97"),  # 2.9665 -> 2.97 (half-up)
        ("3.49", 3, PCT15, "8.90"),  # rounded once per line: 8.8995 -> 8.90
        ("2.79", 1, TWO_FOR_5, "2.79"),
        ("2.79", 2, TWO_FOR_5, "5.00"),
        ("2.79", 5, TWO_FOR_5, "12.79"),
        ("4.49", 2, DOLLAR_OFF, "6.98"),
        ("0.79", 2, DOLLAR_OFF, "0.00"),  # never below zero
    ],
)
def test_line_total(price: str, packs: int, promo: Promotion | None, expected: str) -> None:
    assert line_total(D(price), packs, promo) == D(expected)


def test_promo_edge_cases() -> None:
    no_bundle_price = Promotion(type="MULTI_BUY", label="3 for ?", bundle_qty=3)
    assert line_total(D("1.00"), 4, no_bundle_price) == D("4.00")
    no_qty = Promotion(type="MULTI_BUY", label="for $1", bundle_price=D("1.00"))
    assert line_total(D("1.50"), 3, no_qty) == D("3.00")  # bundle_qty defaults to 1
    no_pct = Promotion(type="PCT_OFF", label="0%")
    assert line_total(D("1.10"), 2, no_pct) == D("2.20")
    no_amount = Promotion(type="AMOUNT_OFF", label="$? OFF")
    assert line_total(D("1.10"), 2, no_amount) == D("2.20")
    with pytest.raises(ValueError):
        line_total(D("1.00"), -1)
    assert money("1.005") == D("1.01")
    assert savings(D("2.99"), 2, BOGO) == D("2.99")
    assert savings(D("2.99"), 2, None) == D("0.00")


# --------------------------------------------------------------------------- optimizer


def test_packs_needed() -> None:
    assert packs_needed(454, 454) == 1
    assert packs_needed(460, 454) == 2
    assert packs_needed(0.1, 454) == 1
    assert packs_needed(822.1, 411) == 2  # within the 1 % cover tolerance


def test_single_sku_minimum_cost() -> None:
    offers = [
        Offer("A", 454, D("2.00")),  # 2 packs = 4.00
        Offer("B", 907, D("3.50")),  # 1 pack = 3.50
    ]
    c = min_cost_cover(offers, 800)
    assert c is not None
    assert [(ln.sku, ln.packs) for ln in c.lines] == [("B", 1)]
    assert c.total == D("3.50") and c.waste == pytest.approx(107)


def test_mixed_cover_beats_single() -> None:
    # need 600 g: 3xSMALL = 7.50, BIG+SMALL = 7.50, 2xBIG = 10.00
    offers = [Offer("BIG", 500, D("5.00")), Offer("SMALL", 200, D("2.50"))]
    c = min_cost_cover(offers, 600)
    assert c is not None
    assert c.total == D("7.50")  # 3 x SMALL = 7.50 ties with BIG + SMALL = 7.50
    # tie on cost -> least waste: 3xSMALL covers 600 (waste 0), BIG+SMALL covers 700
    assert [(ln.sku, ln.packs) for ln in c.lines] == [("SMALL", 3)]
    c2 = min_cost_cover(offers, 600, allow_mix=False)
    assert c2 is not None and c2.lines[0].sku == "SMALL"


def test_mixed_cover_wins_when_cheaper() -> None:
    offers = [Offer("BIG", 500, D("4.00")), Offer("SMALL", 200, D("2.50"))]
    c = min_cost_cover(offers, 600)
    assert c is not None
    assert [(ln.sku, ln.packs) for ln in c.lines] == [("BIG", 1), ("SMALL", 1)]
    assert c.total == D("6.50") and c.packs == 2


def test_promotions_change_the_choice() -> None:
    offers = [Offer("A", 400, D("3.00"), BOGO), Offer("B", 800, D("4.50"))]
    c = min_cost_cover(offers, 800)
    assert c is not None
    assert [(ln.sku, ln.packs) for ln in c.lines] == [("A", 2)]
    assert c.total == D("3.00")


def test_bogo_tie_prefers_least_waste() -> None:
    c = min_cost_cover([Offer("A", 100, D("1.00"), BOGO)], 50)
    assert c is not None and c.packs == 1


def test_stock_and_pack_limits() -> None:
    offers = [Offer("A", 100, D("1.00"), stock=0), Offer("B", 100, D("2.00"), stock=2)]
    assert min_cost_cover(offers, 250) is None  # B alone needs 3 packs, has 2
    assert min_cost_cover([Offer("A", 1, D("1.00"))], 100, max_packs=24) is None
    assert min_cost_cover([], 1) is None
    mix = min_cost_cover(
        [Offer("A", 100, D("1.00"), stock=2), Offer("B", 50, D("0.60"), stock=1)], 250
    )
    assert mix is not None and mix.covered == 250


def test_unquantified_items_get_cheapest_single_pack() -> None:
    offers = [Offer("A", 737, D("2.49")), Offer("B", 454, D("1.99"))]
    for req in (None, 0):
        c = min_cost_cover(offers, req)
        assert c is not None
        assert [(ln.sku, ln.packs) for ln in c.lines] == [("B", 1)]
    assert min_cost_cover(offers, None).waste == 0.0  # type: ignore[union-attr]


def test_best_cover_prefers_tier_then_falls_back() -> None:
    offers = [
        Offer("STORE", 454, D("1.99"), tier="store"),
        Offer("NAT", 454, D("2.49"), tier="national"),
    ]
    c = best_cover(offers, 400, prefer_tier="national")
    assert c is not None and c.lines[0].sku == "NAT"
    c = best_cover(offers, 400, prefer_tier="premium")
    assert c is not None and c.lines[0].sku == "STORE"
    c = best_cover(offers, 400)
    assert c is not None and c.lines[0].sku == "STORE"


def test_scale_offers() -> None:
    [o] = scale_offers([Offer("A", 100, D("1.00"))], 0.5)
    assert o.size == 50
    with pytest.raises(ValueError):
        scale_offers([Offer("A", 100, D("1.00"))], 0)


# --------------------------------------------------------------------------- budget


def _opt(label: str, kind: str, price: str) -> LineOption:
    cover = min_cost_cover([Offer(label, 1, D(price))], 1)
    assert cover is not None
    return LineOption(label=label, kind=kind, cover=cover)  # type: ignore[arg-type]


def test_budget_none_or_already_within() -> None:
    lines = [BudgetLine("butter", [_opt("nat", "preferred", "5.00")])]
    assert apply_budget(lines, None).swaps == []
    r = apply_budget(lines, D("10.00"))
    assert r.within_budget and r.total == D("5.00") and r.swaps == []


def test_budget_swaps_largest_saving_tier_first() -> None:
    lines = [
        BudgetLine(
            "butter",
            [
                _opt("butter-nat", "preferred", "5.00"),
                _opt("butter-store", "cheaper_tier", "4.00"),
                _opt("olive-oil", "substitute", "1.00"),
            ],
        ),
        BudgetLine(
            "cheese",
            [_opt("cheese-nat", "preferred", "6.00"), _opt("cheese-store", "cheaper_tier", "3.00")],
        ),
        BudgetLine("empty", []),
    ]
    r = apply_budget(lines, D("7.50"))
    # 11.00 -> cheese tier swap (saves 3.00) = 8.00 -> butter tier swap (1.00) = 7.00 <= 7.50
    assert [(s.ingredient, s.to_label, s.saving) for s in r.swaps] == [
        ("cheese", "cheese-store", D("3.00")),
        ("butter", "butter-store", D("1.00")),
    ]
    assert r.total == D("7.00") and r.within_budget
    assert basket_total(r.choices) == r.total


def test_budget_uses_substitutes_after_tiers_and_can_fail() -> None:
    lines = [
        BudgetLine(
            "butter",
            [
                _opt("butter-nat", "preferred", "5.00"),
                _opt("butter-store", "cheaper_tier", "4.00"),
                _opt("olive-oil", "substitute", "1.00"),
            ],
        )
    ]
    r = apply_budget(lines, D("2.00"))
    assert [s.to_label for s in r.swaps] == ["butter-store", "olive-oil"]
    assert r.within_budget
    r = apply_budget(lines, D("0.50"))
    assert not r.within_budget and r.total == D("1.00")
