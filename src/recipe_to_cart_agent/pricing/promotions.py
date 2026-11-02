"""Promotion engine: exact line totals in Decimal (ADR 0002). Pure functions, no I/O."""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal

from recipe_to_cart_agent.schemas import Promotion

CENT = Decimal("0.01")
ZERO = Decimal("0.00")


def money(x: Decimal | int | str) -> Decimal:
    return Decimal(x).quantize(CENT, rounding=ROUND_HALF_UP)


def line_total(unit_price: Decimal, packs: int, promo: Promotion | None = None) -> Decimal:
    """Total for ``packs`` units of one SKU at ``unit_price`` with an optional promotion.

    * ``BOGO``: every second unit is free (pay for ceil(n / 2)).
    * ``PCT_OFF``: n × price × (1 − pct / 100), rounded once per line.
    * ``MULTI_BUY``: groups of ``bundle_qty`` cost ``bundle_price``; the remainder pays shelf price.
    * ``AMOUNT_OFF``: ``amount`` off each unit, never below zero.
    """
    if packs < 0:
        raise ValueError("packs must be non-negative")
    price = money(unit_price)
    if packs == 0:
        return ZERO
    if promo is None:
        return money(price * packs)
    if promo.type == "BOGO":
        return money(price * (packs - packs // 2))
    if promo.type == "PCT_OFF":
        pct = Decimal(promo.pct or 0)
        return money(price * packs * (Decimal(100) - pct) / Decimal(100))
    if promo.type == "MULTI_BUY":
        k = promo.bundle_qty or 1
        bundle = money(promo.bundle_price if promo.bundle_price is not None else price * k)
        groups, rest = divmod(packs, k)
        return money(bundle * groups + price * rest)
    # AMOUNT_OFF
    off = money(promo.amount or ZERO)
    return money(max(price - off, ZERO) * packs)


def savings(unit_price: Decimal, packs: int, promo: Promotion | None) -> Decimal:
    return money(money(unit_price) * packs - line_total(unit_price, packs, promo))
