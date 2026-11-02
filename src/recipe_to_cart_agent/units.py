"""Unit vocabulary and conversion to an item's selling unit (ADR 0002).

Standard mass/volume conversions use ``pint``; household measures (cup of flour, stick of
butter, clove of garlic) use the ingredient KB's portion table, expressed in the item's base
unit (g, ml or ct).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import pint

from recipe_to_cart_agent.catalog.kb import IngredientInfo

CUP_ML = 236.588
TBSP_ML = 14.787

# canonical unit -> pint unit name
MASS = {"g": "gram", "kg": "kilogram", "oz": "ounce", "lb": "pound"}
VOLUME = {
    "tsp": "teaspoon",
    "tbsp": "tablespoon",
    "cup": "cup",
    "fl_oz": "fluid_ounce",
    "ml": "milliliter",
    "l": "liter",
    "pint": "pint",
    "quart": "quart",
    "gallon": "gallon",
}
COUNT_WORDS = {"each", "whole", "large", "medium", "small"}

_ALIASES: dict[str, list[str]] = {
    "tsp": ["teaspoon", "teaspoons", "tsp", "tsps", "t", "tsp."],
    "tbsp": ["tablespoon", "tablespoons", "tbsp", "tbsps", "tbs", "tbl", "tbsp.", "T"],
    "cup": ["cup", "cups", "c", "c."],
    "fl_oz": ["fl oz", "fl. oz.", "fl. oz", "fluid ounce", "fluid ounces", "fl_oz", "floz"],
    "ml": ["ml", "milliliter", "milliliters", "millilitre", "millilitres", "mL"],
    "l": ["l", "liter", "liters", "litre", "litres", "L"],
    "pint": ["pint", "pints", "pt"],
    "quart": ["quart", "quarts", "qt", "qts"],
    "gallon": ["gallon", "gallons", "gal"],
    "g": ["g", "gram", "grams", "gr", "g."],
    "kg": ["kg", "kilogram", "kilograms", "kgs"],
    "oz": ["oz", "ounce", "ounces", "oz."],
    "lb": ["lb", "lbs", "pound", "pounds", "lb.", "lbs."],
    "each": ["each", "ea", "piece", "pieces", "pc", "pcs"],
    "whole": ["whole"],
    "large": ["large", "lg"],
    "medium": ["medium", "med"],
    "small": ["small", "sm"],
    "clove": ["clove", "cloves"],
    "stick": ["stick", "sticks"],
    "can": ["can", "cans", "tin", "tins"],
    "slice": ["slice", "slices"],
    "bunch": ["bunch", "bunches"],
    "head": ["head", "heads"],
    "sprig": ["sprig", "sprigs"],
    "pinch": ["pinch", "pinches"],
    "dash": ["dash", "dashes"],
    "package": ["package", "packages", "pkg", "pkgs", "pack", "packs"],
    "packet": ["packet", "packets", "envelope", "envelopes"],
    "jar": ["jar", "jars"],
    "bag": ["bag", "bags"],
    "box": ["box", "boxes"],
    "block": ["block", "blocks"],
    "stalk": ["stalk", "stalks"],
    "rib": ["rib", "ribs"],
    "leaf": ["leaf", "leaves"],
    "inch": ["inch", "inches", "in", "inch piece"],
    "link": ["link", "links"],
    "fillet": ["fillet", "fillets", "filet", "filets"],
    "handful": ["handful", "handfuls"],
    "carton": ["carton", "cartons"],
    "loaf": ["loaf", "loaves"],
    "sheet": ["sheet", "sheets"],
    "breast": ["breast", "breasts"],
    "thigh": ["thigh", "thighs"],
    "ear": ["ear", "ears"],
    "knob": ["knob", "knobs"],
    "bulb": ["bulb", "bulbs"],
    "dozen": ["dozen"],
    "strip": ["strip", "strips"],
    "bottle": ["bottle", "bottles"],
}
UNIT_ALIASES: dict[str, str] = {}
for canon, names in _ALIASES.items():
    for n in names:
        UNIT_ALIASES[n] = canon
        UNIT_ALIASES.setdefault(n.lower(), canon)
UNIT_ALIASES["T"] = "tbsp"  # capital T is tablespoon by convention
UNIT_ALIASES["t"] = "tsp"


def canonical_unit(unit: str | None) -> str | None:
    if unit is None:
        return None
    u = unit.strip()
    if not u:
        return None
    if u in UNIT_ALIASES:
        return UNIT_ALIASES[u]
    return UNIT_ALIASES.get(u.lower())


@lru_cache(maxsize=1)
def _ureg() -> pint.UnitRegistry:
    return pint.UnitRegistry()


def pint_convert(quantity: float, from_unit: str, to_unit: str) -> float:
    ureg = _ureg()
    src = MASS.get(from_unit) or VOLUME.get(from_unit) or from_unit
    dst = MASS.get(to_unit) or VOLUME.get(to_unit) or to_unit
    return float(ureg.Quantity(quantity, src).to(dst).magnitude)


class ConversionError(ValueError):
    pass


@dataclass(frozen=True)
class Conversion:
    quantity: float
    unit: str
    method: str


def _to_base(quantity: float, u: str, info: IngredientInfo) -> tuple[float, str]:
    base = info.unit
    if u in info.portions:
        return quantity * info.portions[u], f"portion:{u}"
    if u in MASS:
        grams = pint_convert(quantity, u, "g")
        if base == "g":
            return grams, "pint"
        if base == "ml":
            return grams / info.density, "pint+density"
        if "each_g" in info.portions:
            return grams / info.portions["each_g"], "pint+each_weight"
    if u in VOLUME:
        ml = pint_convert(quantity, u, "ml")
        if base == "ml":
            return ml, "pint"
        if "cup" in info.portions:
            return ml / CUP_ML * info.portions["cup"], "pint+portion:cup"
        if "tbsp" in info.portions:
            return ml / TBSP_ML * info.portions["tbsp"], "pint+portion:tbsp"
        if base == "g":
            return ml * info.density, "pint+density"
    if u in COUNT_WORDS:
        if base == "ct":
            return quantity, "count"
        if "each" in info.portions:
            return quantity * info.portions["each"], "portion:each"
    raise ConversionError(f"cannot convert '{u}' to {base} for {info.key}")


def convert(
    quantity: float,
    from_unit: str | None,
    info: IngredientInfo | None,
    to_unit: str | None = None,
) -> Conversion:
    """Convert ``quantity from_unit`` of an ingredient into ``to_unit`` (default: its base unit)."""
    if quantity < 0:
        raise ConversionError("quantity must be non-negative")
    u = canonical_unit(from_unit) if from_unit else "each"
    if u is None:
        raise ConversionError(f"unknown unit '{from_unit}'")
    target = canonical_unit(to_unit) if to_unit else None
    if to_unit and target is None and to_unit not in ("ct",):
        raise ConversionError(f"unknown unit '{to_unit}'")
    if to_unit == "ct":
        target = "ct"

    if info is None:
        if target is None:
            raise ConversionError("to_unit is required when the ingredient is unknown")
        same_dim = (u in MASS and target in MASS) or (u in VOLUME and target in VOLUME)
        if not same_dim:
            raise ConversionError(f"cannot convert '{u}' to '{target}' without an ingredient")
        return Conversion(round(pint_convert(quantity, u, target), 4), target, "pint")

    if quantity == 0:  # "salt to taste": nothing to convert, but report the base unit
        return Conversion(0.0, info.unit, "zero")
    base_qty, method = _to_base(quantity, u, info)
    if target is None or target == info.unit or (target == "each" and info.unit == "ct"):
        return Conversion(round(base_qty, 4), info.unit, method)
    if info.unit in ("g", "ml") and (target in MASS or target in VOLUME):
        src = info.unit
        qty = base_qty
        if src == "g" and target in VOLUME:
            qty, src = base_qty / info.density, "ml"
        elif src == "ml" and target in MASS:
            qty, src = base_qty * info.density, "g"
        return Conversion(round(pint_convert(qty, src, target), 4), target, method + "+pint")
    raise ConversionError(f"cannot express {info.key} ({info.unit}) in '{target}'")
