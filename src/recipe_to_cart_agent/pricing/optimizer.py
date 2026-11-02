"""Minimum-cost pack cover with least-waste tie-breaking (ADR 0002). Pure functions.

Given priced offers for one ingredient (pack size in the item's base unit, shelf price,
promotion, stock) and a required quantity, choose pack counts — using one SKU or a mix of two
SKUs — that cover the requirement at minimum total cost. Ties are broken by least waste
(covered − required), then fewer packs, then SKU ids, so the result is deterministic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from decimal import Decimal
from itertools import combinations

from recipe_to_cart_agent.pricing.promotions import ZERO, line_total
from recipe_to_cart_agent.schemas import Promotion

DEFAULT_MAX_PACKS = 24
# Pack sizes are stored rounded (a "14.5 oz" can is 411 g; 14.5 oz is 411.07 g), so a cover may
# fall short of the requirement by up to 1 % - nobody buys a third can for 0.07 g.
COVER_TOLERANCE = 0.01


@dataclass(frozen=True)
class Offer:
    sku: str
    size: float  # pack size in the ingredient's base unit
    unit_price: Decimal
    promo: Promotion | None = None
    tier: str = "national"
    stock: int = 10**6


@dataclass(frozen=True)
class PackLine:
    sku: str
    packs: int
    unit_price: Decimal
    promo: Promotion | None
    total: Decimal


@dataclass(frozen=True)
class Cover:
    lines: tuple[PackLine, ...]
    required: float | None
    covered: float
    total: Decimal = field(default=ZERO)

    @property
    def waste(self) -> float:
        return 0.0 if self.required is None else max(self.covered - self.required, 0.0)

    @property
    def packs(self) -> int:
        return sum(ln.packs for ln in self.lines)

    def key(self) -> tuple[Decimal, float, int, tuple[str, ...]]:
        return (self.total, round(self.waste, 6), self.packs, tuple(ln.sku for ln in self.lines))


def _cover(parts: list[tuple[Offer, int]], required: float | None) -> Cover:
    lines = tuple(
        PackLine(o.sku, n, o.unit_price, o.promo, line_total(o.unit_price, n, o.promo))
        for o, n in sorted(parts, key=lambda p: p[0].sku)
        if n > 0
    )
    return Cover(
        lines=lines,
        required=required,
        covered=sum(o.size * n for o, n in parts),
        total=sum((ln.total for ln in lines), ZERO),
    )


def packs_needed(required: float, size: float) -> int:
    return max(1, math.ceil(required / size - COVER_TOLERANCE))


def min_cost_cover(
    offers: list[Offer],
    required: float | None,
    *,
    max_packs: int = DEFAULT_MAX_PACKS,
    allow_mix: bool = True,
) -> Cover | None:
    """Cheapest way to cover ``required`` (base units); ``None`` means "one pack of anything"."""
    usable = [o for o in offers if o.stock > 0 and o.size > 0]
    if not usable:
        return None
    candidates: list[Cover] = []
    if required is None or required <= 0:
        candidates = [_cover([(o, 1)], None) for o in usable]
        return min(candidates, key=Cover.key)

    for o in usable:
        n = packs_needed(required, o.size)
        if n <= min(o.stock, max_packs):
            candidates.append(_cover([(o, n)], required))

    if allow_mix:
        for a, b in combinations(sorted(usable, key=lambda o: o.sku), 2):
            for big, small in ((a, b), (b, a)):
                for n_big in range(1, packs_needed(required, big.size)):
                    remaining = required - n_big * big.size
                    n_small = packs_needed(remaining, small.size)
                    if (
                        n_big <= big.stock
                        and n_small <= small.stock
                        and n_big + n_small <= max_packs
                    ):
                        candidates.append(_cover([(big, n_big), (small, n_small)], required))
    if not candidates:
        return None
    return min(candidates, key=Cover.key)


def best_cover(
    offers: list[Offer],
    required: float | None,
    *,
    prefer_tier: str | None = None,
    max_packs: int = DEFAULT_MAX_PACKS,
) -> Cover | None:
    """Min-cost cover within the preferred brand tier, falling back to all tiers."""
    if prefer_tier is not None:
        tiered = [o for o in offers if o.tier == prefer_tier]
        cover = min_cost_cover(tiered, required, max_packs=max_packs)
        if cover is not None:
            return cover
    return min_cost_cover(offers, required, max_packs=max_packs)


def scale_offers(offers: list[Offer], factor: float) -> list[Offer]:
    """Express offers in another unit (e.g. a substitute with a conversion ratio)."""
    if factor <= 0:
        raise ValueError("factor must be positive")
    return [Offer(o.sku, o.size * factor, o.unit_price, o.promo, o.tier, o.stock) for o in offers]
