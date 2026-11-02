"""Automatic budget swaps (ADR 0002). Pure functions.

Each basket line has an ordered list of options; option 0 is the default pick (preferred tier).
While the basket is over budget, apply the single swap with the largest saving, trying cheaper
brand tiers of the same item before substitutes. Stops when within budget or out of swaps.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Literal

from recipe_to_cart_agent.pricing.optimizer import Cover
from recipe_to_cart_agent.pricing.promotions import ZERO

OptionKind = Literal["preferred", "cheaper_tier", "substitute"]
_KIND_RANK: dict[str, int] = {"cheaper_tier": 0, "substitute": 1}


@dataclass(frozen=True)
class LineOption:
    label: str
    kind: OptionKind
    cover: Cover
    substitute_name: str | None = None


@dataclass
class BudgetLine:
    ingredient: str
    options: list[LineOption]


@dataclass(frozen=True)
class Swap:
    ingredient: str
    from_label: str
    to_label: str
    saving: Decimal


@dataclass
class BudgetResult:
    choices: dict[str, LineOption]
    swaps: list[Swap] = field(default_factory=list)
    total: Decimal = ZERO
    budget: Decimal | None = None

    @property
    def within_budget(self) -> bool:
        return self.budget is None or self.total <= self.budget


def basket_total(choices: dict[str, LineOption]) -> Decimal:
    return sum((c.cover.total for c in choices.values()), ZERO)


def apply_budget(lines: list[BudgetLine], budget: Decimal | None) -> BudgetResult:
    choices = {ln.ingredient: ln.options[0] for ln in lines if ln.options}
    result = BudgetResult(choices=choices, total=basket_total(choices), budget=budget)
    if budget is None:
        return result
    by_name = {ln.ingredient: ln for ln in lines if ln.options}
    while result.total > budget:
        best: tuple[int, Decimal, str, LineOption] | None = None
        for name, line in sorted(by_name.items()):
            current = result.choices[name]
            for opt in line.options:
                if opt.kind == "preferred" or opt.cover.total >= current.cover.total:
                    continue
                saving = current.cover.total - opt.cover.total
                cand = (_KIND_RANK[opt.kind], -saving, name, opt)
                if best is None or cand[:3] < best[:3]:
                    best = cand
        if best is None:
            break
        _, neg_saving, name, opt = best
        result.swaps.append(Swap(name, result.choices[name].label, opt.label, -neg_saving))
        result.choices[name] = opt
        result.total = basket_total(result.choices)
    return result
