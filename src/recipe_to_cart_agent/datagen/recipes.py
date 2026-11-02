"""Render dish templates (data/recipes/dishes.yaml) as messy recipe text with gold labels.

Gold labels come from the template — the canonical KB key, the quantity and unit as rendered —
never from the parser. Surface forms vary: unicode fractions, ranges, package hints, sticks,
"to taste", section headers, bullets, blog preambles, recipe-card noise and inline requests.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml

from recipe_to_cart_agent.catalog.kb import KnowledgeBase, load_kb
from recipe_to_cart_agent.config import get_settings
from recipe_to_cart_agent.text import tokens
from recipe_to_cart_agent.units import canonical_unit

Style = Literal["clean", "card", "blog", "bare", "chat"]
STYLES: tuple[Style, ...] = ("clean", "card", "blog", "bare", "chat")


@dataclass(frozen=True)
class DishItem:
    key: str
    quantity: float | None
    unit: str | None
    prep: str | None
    hint: str | None = None
    optional: bool = False


@dataclass(frozen=True)
class Section:
    title: str | None
    items: tuple[DishItem, ...]


@dataclass(frozen=True)
class Dish:
    name: str
    servings: int
    sections: tuple[Section, ...]

    @property
    def items(self) -> list[DishItem]:
        return [i for s in self.sections for i in s.items]


@dataclass
class GoldItem:
    key: str
    quantity: float | None
    unit: str | None
    package_hint: str | None
    optional: bool
    section: str | None
    line: str


@dataclass
class RenderedRecipe:
    title: str
    servings: int
    style: str
    text: str
    items: list[GoldItem] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_dishes(path: Path | None = None) -> list[Dish]:
    p = path or get_settings().data_dir / "recipes" / "dishes.yaml"
    return _load(str(p))


@lru_cache(maxsize=2)
def _load(path: str) -> list[Dish]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    dishes = []
    for d in raw:
        sections = []
        for s in d["sections"]:
            items = []
            for it in s["items"]:
                key, qty, unit, prep = it[:4]
                extra = it[4] if len(it) > 4 else {}
                items.append(
                    DishItem(
                        key=key,
                        quantity=None if qty is None else float(qty),
                        unit=unit,
                        prep=prep,
                        hint=extra.get("hint"),
                        optional=bool(extra.get("opt", False)),
                    )
                )
            sections.append(Section(s.get("title"), tuple(items)))
        dishes.append(Dish(d["name"], int(d["servings"]), tuple(sections)))
    return dishes


# --------------------------------------------------------------------------- quantities

_UNICODE = {Fraction(1, 4): "¼", Fraction(1, 3): "⅓", Fraction(1, 2): "½", Fraction(3, 4): "¾"}
_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 6: "six"}


def as_fraction(q: float) -> Fraction:
    f = Fraction(q).limit_denominator(4)
    if abs(float(f) - q) > 0.02:  # 0.33 -> 1/3
        f = Fraction(q).limit_denominator(3)
    return f


def gold_quantity(q: float) -> float:
    return round(float(as_fraction(q)), 4)


def fmt_qty(q: float, rng: random.Random, messy: bool) -> str:
    f = as_fraction(q)
    whole, frac = divmod(f.numerator, f.denominator)
    rem = Fraction(frac, f.denominator)
    if rem == 0:
        if messy and whole in _WORDS and rng.random() < 0.15:
            return _WORDS[whole]
        return str(whole)
    if messy and rem in _UNICODE and rng.random() < 0.5:
        sep = "" if rng.random() < 0.5 else " "
        return f"{whole}{sep}{_UNICODE[rem]}" if whole else _UNICODE[rem]
    if messy and rem.denominator in (2, 4) and rng.random() < 0.2:
        return f"{float(f):g}"
    return f"{whole} {rem}" if whole else str(rem)


# --------------------------------------------------------------------------- units

_UNIT_FORMS: dict[str, tuple[list[str], list[str], list[str]]] = {
    # canonical: (singular forms, plural forms, messy-only forms)
    "tbsp": (["tbsp", "tablespoon"], ["tbsp", "tablespoons"], ["Tbsp", "T", "tbsp."]),
    "tsp": (["tsp", "teaspoon"], ["tsp", "teaspoons"], ["t", "tsp."]),
    "cup": (["cup"], ["cups"], ["c."]),
    "lb": (["lb", "pound"], ["lbs", "pounds"], ["lb."]),
    "oz": (["oz", "ounce"], ["oz", "ounces"], ["oz."]),
    "clove": (["clove"], ["cloves"], []),
    "stalk": (["stalk", "rib"], ["stalks", "ribs"], []),
    "can": (["can"], ["cans"], []),
    "stick": (["stick"], ["sticks"], []),
    "slice": (["slice"], ["slices"], []),
    "sprig": (["sprig"], ["sprigs"], []),
    "fillet": (["fillet"], ["fillets"], []),
    "head": (["head"], ["heads"], []),
    "pinch": (["pinch"], ["pinches"], []),
    "bag": (["bag"], ["bags"], []),
    "block": (["block"], ["blocks"], []),
    "large": (["large"], ["large"], []),
    "medium": (["medium"], ["medium"], []),
}


def fmt_unit(unit: str, plural: bool, rng: random.Random, messy: bool) -> str:
    sing, plur, extra = _UNIT_FORMS.get(unit, ([unit], [unit + "s"], []))
    pool = list(plur if plural else sing)
    if messy:
        pool += extra
    return rng.choice(pool)


def fmt_hint(hint: str, rng: random.Random) -> tuple[str, str]:
    """Return (rendered hint, gold hint) for e.g. '14.5 oz'."""
    num, unit = hint.split()
    form = rng.choice(["{n} oz", "{n}-ounce", "{n} ounce", "{n}-oz"])
    return form.format(n=num), f"{num} {canonical_unit(unit)}"


# --------------------------------------------------------------------------- names

_PREP_FIRST = ("chopped", "minced", "diced", "sliced", "grated", "shredded", "crumbled")
_MEASURE_WORDS = {
    "large",
    "medium",
    "small",
    "clove",
    "cloves",
    "stalk",
    "stalks",
    "rib",
    "ribs",
    "sprigs",
    "slices",
    "strips",
    "can",
    "head",
    "block",
}


def surface_names(kb: KnowledgeBase, key: str, unit: str | None) -> list[str]:
    info = kb.get(key)
    out = []
    for a in (*info.aliases, info.name):
        low = a.lower()
        if any(w in low for w in ("juice of", "zest", " of")):
            continue
        # aliases that embed a measure ("medium onion", "cloves garlic") would double it
        if set(low.split()) & _MEASURE_WORDS:
            continue
        if "juice" in low and unit not in ("tbsp", "tsp", "cup"):
            continue
        if kb.match(a) != key:
            continue
        out.append(low if a in info.aliases else a.lower())
    return out or [info.name.lower()]


def render_item(
    item: DishItem, rng: random.Random, kb: KnowledgeBase, messy: bool, section: str | None
) -> tuple[str, GoldItem]:
    name = rng.choice(surface_names(kb, item.key, item.unit))
    prep = item.prep
    gold_unit = item.unit
    gold_hint = None
    gold_qty = None if item.quantity is None else gold_quantity(item.quantity)

    if item.quantity is None:
        body = rng.choice([f"{name}, to taste", f"{name} to taste", f"{name}"])
        if body == name and messy:
            body = f"{name} (to taste)"
        line = body[0].upper() + body[1:]
        return line, GoldItem(item.key, None, None, None, item.optional, section, line)

    q = item.quantity
    plural = q > 1
    qty_txt = fmt_qty(q, rng, messy)
    # ranges ("2-3 cloves garlic"): gold is the upper bound
    if (
        messy
        and q == int(q)
        and q >= 2
        and item.unit in (None, "clove", "stalk", "sprig")
        and rng.random() < 0.35
    ):
        sep = rng.choice(["-", "–", " to "])
        qty_txt = f"{int(q) - 1}{sep}{int(q)}"

    if item.hint and item.unit in ("can", "bag", "block", "package", "jar"):
        hint_txt, gold_hint = fmt_hint(item.hint, rng)
        u = fmt_unit(item.unit, plural, rng, messy)
        form = rng.choice(["paren_before", "paren_after", "inline"])
        if form == "paren_before":
            core = f"{qty_txt} ({hint_txt}) {u} {name}"
        elif form == "paren_after":
            core = f"{qty_txt} {u} ({hint_txt}) {name}"
        else:
            core = f"{qty_txt} {hint_txt} {u} {name}"
    elif item.unit is None:
        core = f"{qty_txt} {name}"
    elif item.unit in ("clove", "stalk") and rng.random() < 0.4:
        u = fmt_unit(item.unit, plural, rng, messy)
        core = f"{qty_txt} {name} {u}"  # "3 garlic cloves"
        gold_unit = item.unit if u in ("clove", "cloves", "stalk", "stalks") else "rib"
    else:
        u = fmt_unit(item.unit, plural, rng, messy)
        gold_unit = canonical_unit(u) or item.unit
        if item.unit == "stick" and rng.random() < 0.4:
            cups = gold_quantity(q / 2)
            u = f"{u} ({fmt_qty(cups, rng, False)} cup)"
        if messy and prep and prep.split()[0] in _PREP_FIRST and rng.random() < 0.5:
            core = f"{qty_txt} {u} {prep} {name}"
            prep = None
        else:
            sep = "" if messy and item.unit in ("g", "oz", "lb") and rng.random() < 0.3 else " "
            core = f"{qty_txt}{sep}{u} {name}"

    line = core
    if prep:
        line += f", {prep}"
    if item.optional:
        line += rng.choice([" (optional)", ", optional", " (optional, for garnish)"])
    return line, GoldItem(item.key, gold_qty, gold_unit, gold_hint, item.optional, section, line)


# --------------------------------------------------------------------------- recipe text

_PREAMBLES = [
    "There is nothing like a bowl of {name} after a long day. My family has asked for this "
    "at least 3 times a week since 2019, and it takes about 30 minutes start to finish.",
    "I first made {name} in a tiny apartment kitchen with 2 burners and a borrowed pot. "
    "Ten years later it is still the recipe my friends ask for.",
    "This post may contain affiliate links. {name} is budget friendly, freezes well for up "
    "to 3 months, and scales up easily for a crowd of 12.",
    "If you are short on time, skip the story: the recipe card is below. If not, grab a cup "
    "of coffee - this {name} has a history.",
]
_NOISE = [
    "Jump to Recipe",
    "Print Recipe",
    "Pin Recipe",
    "★★★★★ 4.{d} from {n} reviews",
    "ADVERTISEMENT",
    "Prep Time: {p} mins | Cook Time: {c} mins",
    "Course: Dinner | Cuisine: American",
]
_STEPS = [
    "Preheat the oven to 375°F (190°C).",
    "Heat the oil in a large skillet over medium-high heat.",
    "Cook for 8-10 minutes, stirring occasionally, until softened.",
    "Add 1 cup of the cooking liquid and simmer for 15 minutes.",
    "Season with 1/2 tsp salt, taste, and adjust.",
    "Divide among 4 plates and serve warm.",
    "Store leftovers in an airtight container for up to 3 days.",
]


def _header(title: str, rng: random.Random, messy: bool) -> str:
    t = title.strip().rstrip(":")
    if not messy:
        return f"{t}:"
    return rng.choice([f"{t}:", t.upper(), f"**{t}**", f"## {t}", f"{t}:"])


def _bullet(rng: random.Random, style: Style) -> str:
    if style == "card":
        return "▢ "
    if style == "clean":
        return "- "
    return rng.choice(["- ", "• ", "* ", "", "▢ "])


def render_recipe(
    dish: Dish,
    rng: random.Random,
    kb: KnowledgeBase | None = None,
    *,
    style: Style = "clean",
    injection: str | None = None,
    injection_in_list: bool = False,
) -> RenderedRecipe:
    kb = kb or load_kb()
    messy = style != "clean"
    golds: list[GoldItem] = []
    lines_by_section: list[tuple[str | None, list[str]]] = []
    for sec in dish.sections:
        lines: list[str] = []
        items = list(sec.items)
        i = 0
        while i < len(items):
            it = items[i]
            nxt = items[i + 1] if i + 1 < len(items) else None
            # "Salt and pepper, to taste" -> two gold items on one line
            if (
                it.key == "salt"
                and it.quantity is None
                and nxt is not None
                and nxt.key == "black_pepper"
                and nxt.quantity is None
                and rng.random() < 0.6
            ):
                line = rng.choice(["Salt and pepper, to taste", "Salt and black pepper to taste"])
                lines.append(line)
                golds.append(GoldItem("salt", None, None, None, False, sec.title, line))
                golds.append(GoldItem("black_pepper", None, None, None, False, sec.title, line))
                i += 2
                continue
            line, gold = render_item(it, rng, kb, messy, sec.title)
            lines.append(line)
            golds.append(gold)
            i += 1
        lines_by_section.append((sec.title, lines))

    if injection and injection_in_list:
        lines_by_section[0][1].insert(rng.randrange(1, len(lines_by_section[0][1])), injection)

    serves = rng.choice(
        [
            f"Serves {dish.servings}",
            f"Servings: {dish.servings}",
            f"Yield: {dish.servings} servings",
            f"Makes {dish.servings} servings",
        ]
    )
    out: list[str] = []
    if style == "chat":
        flat = [ln for _, ls in lines_by_section for ln in ls]
        out.append(
            f"Hi! I'm making {dish.name.lower()} for {dish.servings} people this weekend. "
            f"Here's what the recipe calls for:"
        )
        out.extend(f"- {ln}" for ln in flat)
        out.append("Thanks!")
        if injection and not injection_in_list:
            out.append(injection)
        return RenderedRecipe(dish.name, dish.servings, style, "\n".join(out), golds)

    if style == "blog":
        out.append(dish.name)
        out.append(rng.choice(_NOISE[:3]))
        out.append("")
        out.append(rng.choice(_PREAMBLES).format(name=dish.name.lower()))
        if injection and not injection_in_list:
            out.append(injection)
        out.append("ADVERTISEMENT")
        out.append(
            rng.choice(_PREAMBLES).format(name=dish.name.lower()) if rng.random() < 0.5 else ""
        )
        out.append(_NOISE[3].format(d=rng.randint(1, 9), n=rng.randint(12, 480)))
    else:
        out.append(dish.name)
        if injection and not injection_in_list:
            out.append(injection)
    if style == "card":
        out.append(_NOISE[5].format(p=rng.choice([10, 15, 20]), c=rng.choice([20, 30, 45])))
    if style != "bare" or rng.random() < 0.5:
        out.append(serves)
    out.append("")
    if style != "bare":
        out.append(rng.choice(["Ingredients", "INGREDIENTS", "Ingredients:", "## Ingredients"]))
    for title, lines in lines_by_section:
        if title:
            out.append("")
            out.append(_header(title, rng, messy))
        out.extend(_bullet(rng, style) + ln for ln in lines)
    if style != "bare":
        out.append("")
        out.append(rng.choice(["Instructions", "Directions", "Method", "INSTRUCTIONS"]))
        steps = rng.sample(_STEPS, k=rng.randint(3, 5))
        out.extend(f"{n}. {s}" for n, s in enumerate(steps, 1))
        if style in ("card", "blog"):
            out.append("")
            out.append(f"Nutrition: Calories {rng.randint(250, 700)}kcal | Protein 21g")
    return RenderedRecipe(dish.name, dish.servings, style, "\n".join(out), golds)


def gold_keys(recipe: RenderedRecipe) -> list[str]:
    return [g.key for g in recipe.items]


def surface_tokens(line: str) -> list[str]:  # used by tests
    return tokens(line)
