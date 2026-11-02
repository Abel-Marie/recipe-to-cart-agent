"""Naive rule baseline parser, for comparison with ``parser.py``.

What a first attempt usually looks like: every line that starts with a digit is an ingredient;
``<number> <unit?> <name>[, prep]``. No header/section awareness, no unicode fractions, no
ranges, no package hints, no "to taste" lines.
"""

from __future__ import annotations

import re
from fractions import Fraction

from recipe_to_cart_agent.schemas import Ingredient, ParsedRecipe

_UNITS = {
    "cup": "cup",
    "cups": "cup",
    "tbsp": "tbsp",
    "tablespoon": "tbsp",
    "tablespoons": "tbsp",
    "tsp": "tsp",
    "teaspoon": "tsp",
    "teaspoons": "tsp",
    "lb": "lb",
    "lbs": "lb",
    "pound": "lb",
    "pounds": "lb",
    "oz": "oz",
    "ounce": "oz",
    "ounces": "oz",
    "g": "g",
    "can": "can",
    "cans": "can",
    "clove": "clove",
    "cloves": "clove",
}
_LINE_RE = re.compile(r"^\s*[-*•]?\s*(\d+(?:\.\d+)?(?:/\d+)?)\s+(\S+)\s*(.*)$")


def parse_recipe_baseline(text: str) -> ParsedRecipe:
    out: list[Ingredient] = []
    for line in text.splitlines():
        m = _LINE_RE.match(line)
        if not m:
            continue
        qty_s, word, rest = m.groups()
        try:
            qty = float(Fraction(qty_s))
        except (ValueError, ZeroDivisionError):
            continue
        unit = _UNITS.get(word.lower().rstrip("."))
        name = rest if unit else f"{word} {rest}"
        name = name.split(",")[0].strip().lower()
        if not name:
            continue
        out.append(Ingredient(raw=line.strip(), name=name, quantity=qty, unit=unit))
    return ParsedRecipe(ingredients=out)
