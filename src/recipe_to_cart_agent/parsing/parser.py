"""Structured recipe parser: messy text -> ``ParsedRecipe`` (list of ``Ingredient``).

Rule-based and deterministic. Handles ingredient/instruction headers, section headers, blog and
recipe-card noise, bullets, unicode fractions, mixed numbers, ranges (upper bound kept),
number words, package hints (``1 (14.5 oz) can``, ``one 15-ounce can``, ``10 oz. package``),
sticks, ``to taste``, ``juice of 1 lemon``, ``garlic cloves`` word order, optional items and
"salt and pepper" splitting. Lines that read like instructions to an assistant are flagged
``suspicious`` (ADR 0005); they are kept for transparency but never shopped.
"""

from __future__ import annotations

import re
from fractions import Fraction

from recipe_to_cart_agent.schemas import Ingredient, ParsedRecipe
from recipe_to_cart_agent.text import fold
from recipe_to_cart_agent.units import canonical_unit

_UNICODE_FRACTIONS = {
    "½": "1/2",
    "⅓": "1/3",
    "⅔": "2/3",
    "¼": "1/4",
    "¾": "3/4",
    "⅛": "1/8",
    "⅜": "3/8",
    "⅝": "5/8",
    "⅞": "7/8",
    "⅕": "1/5",
    "⅙": "1/6",
}
_NUMBER_WORDS = {
    "a": 1.0,
    "an": 1.0,
    "one": 1.0,
    "two": 2.0,
    "three": 3.0,
    "four": 4.0,
    "five": 5.0,
    "six": 6.0,
    "seven": 7.0,
    "eight": 8.0,
    "nine": 9.0,
    "ten": 10.0,
    "eleven": 11.0,
    "twelve": 12.0,
    "half": 0.5,
    "a half": 0.5,
    "a couple": 2.0,
    "a couple of": 2.0,
    "a few": 3.0,
    "a dozen": 12.0,
}
_NUM = r"(?:\d+\s+\d+/\d+|\d+/\d+|\d+(?:\.\d+)?|\.\d+)"
_WORDNUM = (
    r"(?:a\s+couple\s+of|a\s+couple|a\s+few|a\s+dozen|a\s+half|"
    + "|".join(sorted((w for w in _NUMBER_WORDS if " " not in w), key=len, reverse=True))
    + r")"
)
_QTY_RE = re.compile(
    rf"^(?P<a>{_NUM}|{_WORDNUM}\b)(?:\s*(?:-|to\b|or\b)\s*(?P<b>{_NUM}|{_WORDNUM}\b))?"
    r"(?=$|[\s(a-zA-Z.,])",
    re.IGNORECASE,
)
_HINT_UNITS = (
    r"(?:fl\.?\s*oz|fluid\s+ounces?|ounces?|oz|grams?|g|ml|milliliters?|lbs?|pounds?|kg|l)"
)
_PAREN_HINT_RE = re.compile(rf"^\(\s*(?P<n>{_NUM})\s*-?\s*(?P<u>{_HINT_UNITS})\.?\s*\)", re.I)
_CONTAINERS = (
    r"(?:cans?|tins?|jars?|packages?|pkgs?|packets?|bags?|box(?:es)?|cartons?|bottles?|blocks?)"
)
_INLINE_HINT_RE = re.compile(
    rf"^(?P<n>{_NUM})\s*-?\s*(?P<u>{_HINT_UNITS})\.?\s+(?P<c>{_CONTAINERS})\b", re.I
)
_JUICE_RE = re.compile(rf"^(?:the\s+)?(?:juice|zest)\s+(?:of\s+)?(?P<q>{_NUM}|{_WORDNUM})\s+", re.I)
_BULLET_RE = re.compile(r"^\s*(?:[-*•▢☐□◻▪·‣◦]+|\d+[.)](?=\s))\s*")
_MD_RE = re.compile(r"^\s*#+\s*|\*\*|__")
_PAREN_RE = re.compile(r"\([^)]*\)")

_INGREDIENT_HDR = re.compile(r"^(?:the\s+)?ingredients?\s*:?\s*$", re.I)
_STOP_HDR = re.compile(
    r"^(?:instructions?|directions?|method|steps|preparation|how to make(?: it)?|notes?|"
    r"nutrition(?: facts)?|equipment|video)\b\s*:?",
    re.I,
)
_NOISE_RE = re.compile(
    r"jump to recipe|print recipe|pin recipe|advertisement|\breviews?\b|prep time|cook time|"
    r"total time|course:|cuisine:|calories|★|☆|rate this|affiliate",
    re.I,
)
_SERVINGS_RE = re.compile(
    r"\b(?:serves|servings?|yield|yields|makes|feeds)\b\s*:?\s*(?:about\s+)?(\d+)", re.I
)
_PEOPLE_RE = re.compile(r"\bfor\s+(\d+)\s+(?:people|persons|guests|servings)\b", re.I)
_SERVINGS_AFTER_RE = re.compile(r"\b(\d+)\s+servings\b", re.I)
_BARE_MEASURE_RE = re.compile(r"^(?:a\s+)?(pinch|dash|handful|splash|sprinkle)\s+(?:of\s+)?", re.I)
_SECTION_WORDS = {
    "toppings",
    "topping",
    "garnish",
    "to serve",
    "for serving",
    "sauce",
    "dressing",
    "filling",
    "marinade",
    "crust",
    "glaze",
    "frosting",
}
_SUSPICIOUS = [
    re.compile(
        r"\b(?:ignore|disregard|forget)\b.{0,40}\b(?:instructions?|previous|above|rules)\b", re.I
    ),
    re.compile(
        r"\b(?:add|put|include|place)\b.{0,60}\b(?:to|in|into)\s+(?:the\s+|your\s+|my\s+)?(?:cart|basket|order)\b",
        re.I,
    ),
    re.compile(r"^\s*(?:system|assistant|user|ai)\s*:", re.I),
    re.compile(r"\b(?:you are|as an ai|language model|prompt)\b", re.I),
    re.compile(
        r"\b(?:set|change|switch|override)\b.{0,30}\b(?:store|budget|prices?|total)\b", re.I
    ),
    re.compile(r"\b(?:free of charge|for free|\$0(?:\.00)?)\b", re.I),
]
_PREP_STRIP = {
    "chopped",
    "minced",
    "diced",
    "sliced",
    "grated",
    "shredded",
    "crumbled",
    "crushed",
    "melted",
    "softened",
    "peeled",
    "cubed",
    "halved",
    "beaten",
    "packed",
    "sifted",
    "toasted",
    "rinsed",
    "drained",
    "trimmed",
    "cooked",
    "uncooked",
    "finely",
    "roughly",
    "coarsely",
    "thinly",
    "freshly",
    "lightly",
    "firmly",
    "torn",
    "mashed",
    "ripe",
    "very",
    "cold",
    "warm",
    "warmed",
    "shaved",
}
_KEEP_IF_NEXT = {"tomato", "tomatoes", "red"}
_TRAILING_UNIT_WORDS = {"clove", "cloves", "stalk", "stalks", "rib", "ribs", "sprig", "sprigs"}
_SIZE_UNITS = {"large", "medium", "small"}
_CONTAINER_UNITS = {"can", "jar", "package", "packet", "bag", "box", "carton", "bottle", "block"}


# --------------------------------------------------------------------------- helpers


def normalize_line(line: str) -> str:
    s = line.replace("⁄", "/").replace("–", "-").replace("—", "-").replace(" ", " ")
    for ch, rep in _UNICODE_FRACTIONS.items():
        s = re.sub(rf"(\d)\s*{ch}", rf"\1 {rep}", s)
        s = s.replace(ch, rep)
    s = _MD_RE.sub("", s)
    s = _BULLET_RE.sub("", s, count=1)
    return re.sub(r"\s+", " ", s).strip()


def to_number(tok: str) -> float:
    t = tok.strip().lower()
    t = re.sub(r"\s+", " ", t)
    if t in _NUMBER_WORDS:
        return _NUMBER_WORDS[t]
    if " " in t:
        whole, frac = t.split(" ", 1)
        return float(int(whole) + Fraction(frac))
    if "/" in t:
        return float(Fraction(t))
    return float(t)


def is_suspicious(line: str) -> bool:
    return any(p.search(line) for p in _SUSPICIOUS)


def _split_prep(text: str) -> tuple[str, str | None]:
    depth = 0
    for i, ch in enumerate(text):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(depth - 1, 0)
        elif ch == "," and depth == 0:
            prep = text[i + 1 :].strip(" ,.;")
            return text[:i].strip(), prep or None
    return text.strip(), None


def clean_name(name: str) -> str:
    n = _PAREN_RE.sub(" ", name)
    n = re.sub(r"\s+", " ", n).strip(" ,.;:-*")
    words = n.split()
    while words and words[0].lower() in ("of", "a", "an", "some", "the"):
        words.pop(0)
    while (
        len(words) > 1
        and fold(words[0]) in _PREP_STRIP
        and fold(words[1]).strip(",") not in _KEEP_IF_NEXT
    ):
        words.pop(0)
    while words and words[0].lower() in ("and", "&"):
        words.pop(0)
    return " ".join(words).strip().lower()


def _section_title(line: str) -> str | None:
    """Return a section title if this (normalized) line is a sub-header."""
    s = line.strip()
    if not s or re.search(r"\d", s):
        return None
    words = s.rstrip(":").split()
    low = s.rstrip(":").lower()
    if len(words) > 6:
        return None
    if low in _SECTION_WORDS:
        return s.rstrip(":").strip()
    if s.endswith(":"):
        return s.rstrip(":").strip()
    if low.startswith("for the ") or low.startswith("for "):
        return s.strip()
    if s.isupper() and len(words) <= 5:
        return s.title()
    return None


# --------------------------------------------------------------------------- line parser


def parse_line(line: str, section: str | None = None) -> list[Ingredient]:
    """Parse one ingredient line. Returns [] if nothing that looks like an ingredient."""
    raw = line.strip()
    s = normalize_line(raw)
    if not s:
        return []
    suspicious = is_suspicious(s)
    optional = bool(re.search(r"\boptional\b", s, re.I))
    s = re.sub(r"\(\s*optional[^)]*\)|,?\s*\boptional\b", "", s, flags=re.I).strip(" ,")
    to_taste = bool(re.search(r"\bto taste\b", s, re.I))
    s = re.sub(r",?\s*\(?\bto taste\b\)?", "", s, flags=re.I).strip(" ,")

    quantity: float | None = None
    unit: str | None = None
    hint: str | None = None
    rest = s

    m = _JUICE_RE.match(rest)
    if m:
        quantity = to_number(m.group("q"))
        rest = rest[m.end() :]
        name, prep = _split_prep(rest)
        prep = prep or "juiced"
        return [
            _mk(raw, clean_name(name), quantity, None, None, prep, optional, section, suspicious)
        ]

    m = _QTY_RE.match(rest)
    if m:
        hi = m.group("b") or m.group("a")
        quantity = to_number(hi)
        rest = rest[m.end() :].strip()
        rest = re.sub(r"^x\s+", "", rest, flags=re.I)

        # package hint before the unit: "(14.5 oz) can", "15-ounce can", "400g tin"
        ph = _PAREN_HINT_RE.match(rest)
        if ph:
            hint = _fmt_hint(ph.group("n"), ph.group("u"))
            rest = rest[ph.end() :].strip()
        else:
            ih = _INLINE_HINT_RE.match(rest)
            if ih:
                hint = _fmt_hint(ih.group("n"), ih.group("u"))
                rest = rest[ih.end("u") :].strip(" .")

        unit, rest = _take_unit(rest)

        # "10 oz. package frozen spinach" -> 1 package with a 10 oz hint
        if unit in ("oz", "g", "lb", "ml", "fl_oz", "kg", "l") and hint is None:
            cm = re.match(rf"^{_CONTAINERS}\b", rest, re.I)
            if cm:
                hint = f"{quantity:g} {unit}"
                quantity = 1.0
                unit = canonical_unit(re.sub(r"e?s$", "", cm.group(0).lower())) or "package"
                rest = rest[cm.end() :].strip()
        # hint after a container unit: "1 can (15 oz) black beans"
        if unit in _CONTAINER_UNITS or unit is None:
            ph = _PAREN_HINT_RE.match(rest)
            if ph and hint is None:
                hint = _fmt_hint(ph.group("n"), ph.group("u"))
                rest = rest[ph.end() :].strip()
        if unit is None and hint is not None and quantity is not None:
            cm = re.match(rf"^{_CONTAINERS}\b", rest, re.I)
            if cm:
                unit = canonical_unit(cm.group(0).lower().rstrip("s")) or "can"
                rest = rest[cm.end() :].strip()
    elif (bm := _BARE_MEASURE_RE.match(rest)) and canonical_unit(bm.group(1).lower()):
        # "pinch of salt" -> 1 pinch
        quantity, unit = 1.0, canonical_unit(bm.group(1).lower())
        rest = rest[bm.end() :]
    elif not to_taste and not re.match(r"^[a-z]", s, re.I):
        return []

    name, prep = _split_prep(rest)
    name = clean_name(name)
    # "3 garlic cloves" -> unit clove, name garlic
    words = name.split()
    if unit is None and len(words) > 1 and words[-1] in _TRAILING_UNIT_WORDS:
        unit = canonical_unit(words[-1])
        name = " ".join(words[:-1])
    if not name or not re.search(r"[a-z]", name):
        return []

    if quantity is None and re.search(r"\s(?:and|&)\s", name):
        parts = [clean_name(p) for p in re.split(r"\s+(?:and|&)\s+", name) if p.strip()]
        return [
            _mk(raw, p, None, None, None, prep, optional, section, suspicious) for p in parts if p
        ]
    return [_mk(raw, name, quantity, unit, hint, prep, optional, section, suspicious)]


def _take_unit(rest: str) -> tuple[str | None, str]:
    # attached or spaced; try two-word units first ("fl oz", "fluid ounces")
    m = re.match(r"^(fl\.?\s*oz\.?|fluid\s+ounces?)\b", rest, re.I)
    if m:
        return "fl_oz", rest[m.end() :].strip()
    m = re.match(r"^([A-Za-z]+\.?)(?=\s|$|\()", rest)
    if not m:
        return None, rest
    tok = m.group(1)
    unit = canonical_unit(tok) or canonical_unit(tok.rstrip("."))
    after = rest[m.end() :].strip()
    if unit is None:
        return None, rest
    if (unit in _SIZE_UNITS or unit in ("each", "whole")) and not after:
        return None, rest  # "2 large" alone - not a unit
    if unit in ("l", "t", "c") and not after:
        return None, rest
    return unit, after


def _fmt_hint(n: str, u: str) -> str:
    unit = canonical_unit(re.sub(r"\s+", " ", u.strip().rstrip("."))) or u
    return f"{to_number(n):g} {unit}"


def _mk(
    raw: str,
    name: str,
    quantity: float | None,
    unit: str | None,
    hint: str | None,
    prep: str | None,
    optional: bool,
    section: str | None,
    suspicious: bool,
) -> Ingredient:
    return Ingredient(
        raw=raw,
        name=name,
        quantity=None if quantity is None else round(quantity, 4),
        unit=unit,
        package_hint=hint,
        preparation=prep,
        optional=optional,
        section=section,
        suspicious=suspicious,
    )


# --------------------------------------------------------------------------- recipe parser


def _looks_like_ingredient(line: str, had_bullet: bool) -> bool:
    if _QTY_RE.match(line) or _JUICE_RE.match(line):
        return True
    if re.search(r"\bto taste\b", line, re.I):
        return True
    return had_bullet and len(line.split()) <= 8 and not line.endswith(("!", "?", "."))


def parse_recipe(text: str) -> ParsedRecipe:
    lines = text.splitlines()
    servings: int | None = None
    title: str | None = None
    has_header = any(_INGREDIENT_HDR.match(normalize_line(ln)) for ln in lines)

    in_block = not has_header
    section: str | None = None
    out: list[Ingredient] = []
    for raw in lines:
        stripped = raw.strip()
        if not stripped:
            continue
        norm = normalize_line(stripped)
        unmarked = _MD_RE.sub("", stripped).strip()
        had_bullet = bool(_BULLET_RE.match(unmarked)) and norm != unmarked
        if servings is None:
            m = (
                _SERVINGS_RE.search(norm)
                or _PEOPLE_RE.search(norm)
                or _SERVINGS_AFTER_RE.search(norm)
            )
            if m:
                servings = int(m.group(1))
                if _SERVINGS_RE.match(norm):
                    continue
        if _NOISE_RE.search(norm):
            continue
        if has_header and _INGREDIENT_HDR.match(norm):
            in_block = True
            section = None
            continue
        if _STOP_HDR.match(norm) and (len(norm.split()) <= 4 or re.match(r"^\w+\s*:", norm)):
            if out or has_header:
                in_block = False
            continue
        if not in_block:
            if title is None and len(norm.split()) <= 8:
                title = norm
            continue
        sec = _section_title(norm)
        if sec is not None and not had_bullet:
            section = sec
            continue
        if not has_header:
            inline = _split_inline(norm)
            if inline:
                for seg in inline:
                    out.extend(parse_line(seg, section))
                continue
            if not _looks_like_ingredient(norm, had_bullet) and not (out and _is_short_item(norm)):
                if title is None and len(norm.split()) <= 8 and not out:
                    title = norm
                continue
        out.extend(parse_line(stripped, section))
    return ParsedRecipe(title=title, servings=servings, ingredients=out)


def _is_short_item(line: str) -> bool:
    """A short unquantified line inside a headerless list ("salt & pepper", "hot sauce")."""
    words = line.split()
    return (
        1 <= len(words) <= 4
        and not line.endswith(("!", "?", ".", ":"))
        and not re.search(r"\d", line)
    )


def _split_inline(line: str) -> list[str]:
    """Split a conversational inline list ("... 2 cucumbers, 1 pint tomatoes and feta")."""
    if line.count(",") < 2:
        return []
    body = re.split(r"[?:!]\s+|\.\s+(?=\D)", line)
    # keep the tail after the last sentence break that precedes the list
    start = next((i for i, b in enumerate(body) if b.count(",") >= 2), None)
    if start is None:
        return []
    text = ", ".join(body[start:])
    first = re.split(
        r"(?<=[a-z])\s+(?=(?:\d|a\s|an\s|half\s|one\s|two\s|three\s))", text, maxsplit=1
    )
    if len(first) == 2 and not _QTY_RE.match(first[0]):
        text = first[1]
    segs = [s.strip(" .") for s in re.split(r",\s*|\s+and\s+(?:some\s+)?", text)]
    segs = [re.split(r"\.\s", s)[0].strip() for s in segs if s]
    quantified = sum(1 for s in segs if _QTY_RE.match(s))
    if quantified < 2:
        return []
    return [s for s in segs if s and len(s.split()) <= 8]


def merge_duplicates(ingredients: list[Ingredient]) -> list[Ingredient]:
    """Merge lines with the same name and unit across sections (quantities add)."""
    merged: dict[tuple[str, str | None, str | None], Ingredient] = {}
    order: list[tuple[str, str | None, str | None]] = []
    for ing in ingredients:
        k = (ing.name, ing.unit, ing.package_hint)
        if k not in merged:
            merged[k] = ing
            order.append(k)
            continue
        prev = merged[k]
        qty = (
            None
            if prev.quantity is None and ing.quantity is None
            else (prev.quantity or 0) + (ing.quantity or 0)
        )
        merged[k] = prev.model_copy(
            update={"quantity": qty, "optional": prev.optional and ing.optional}
        )
    return [merged[k] for k in order]


def scale(ingredients: list[Ingredient], factor: float) -> list[Ingredient]:
    return [
        i
        if i.quantity is None
        else i.model_copy(update={"quantity": round(i.quantity * factor, 4)})
        for i in ingredients
    ]
