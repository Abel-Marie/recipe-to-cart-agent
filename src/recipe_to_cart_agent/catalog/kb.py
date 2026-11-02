"""Ingredient knowledge base: items, aliases, household portions (data/ingredients.yaml)."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

from recipe_to_cart_agent.config import get_settings
from recipe_to_cart_agent.text import jaccard, token_set, tokens

_TAG_CODES = {
    "vg": ("vegan", "vegetarian"),
    "v": ("vegetarian",),
    "gf": ("gluten_free",),
    "df": ("dairy_free",),
}


@dataclass(frozen=True)
class IngredientInfo:
    key: str
    name: str
    category: str
    unit: str  # g | ml | ct
    packs: tuple[float, ...]
    price: float
    tags: tuple[str, ...]
    aliases: tuple[str, ...]
    synonyms: tuple[str, ...] = ()
    portions: dict[str, float] = field(default_factory=dict)
    density: float = 1.0
    gf_variant: bool = False
    is_food: bool = True


def expand_tags(codes: list[str]) -> tuple[str, ...]:
    out: list[str] = []
    for c in codes:
        for t in _TAG_CODES[c]:
            if t not in out:
                out.append(t)
    return tuple(out)


class KnowledgeBase:
    def __init__(self, items: list[IngredientInfo]):
        self.items = {i.key: i for i in items}
        self._alias_exact: dict[str, str] = {}
        self._alias_sets: list[tuple[frozenset[str], str]] = []
        for item in items:
            for alias in (item.name, *item.aliases):
                norm = " ".join(tokens(alias))
                self._alias_exact.setdefault(norm, item.key)
                self._alias_sets.append((token_set(alias), item.key))

    @classmethod
    def from_yaml(cls, path: Path) -> KnowledgeBase:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        items: list[IngredientInfo] = []
        for section, is_food in (("food", True), ("nonfood", False)):
            for r in raw.get(section, []):
                items.append(
                    IngredientInfo(
                        key=r["key"],
                        name=r["name"],
                        category=r["cat"],
                        unit=r["unit"],
                        packs=tuple(float(p) for p in r["packs"]),
                        price=float(r["price"]),
                        tags=expand_tags(r.get("tags", [])),
                        aliases=tuple(r.get("aliases", [])),
                        synonyms=tuple(r.get("syn", [])),
                        portions={k: float(v) for k, v in (r.get("portions") or {}).items()},
                        density=float(r.get("density", 1.0)),
                        gf_variant=bool(r.get("gf_variant", False)),
                        is_food=is_food,
                    )
                )
        return cls(items)

    def get(self, key: str) -> IngredientInfo:
        return self.items[key]

    @property
    def food_keys(self) -> list[str]:
        return [k for k, v in self.items.items() if v.is_food]

    def match(self, name: str, *, threshold: float = 0.5) -> str | None:
        """Map a free-text ingredient name to a KB key (exact alias, then token overlap)."""
        norm = " ".join(tokens(name))
        if not norm:
            return None
        if norm in self._alias_exact:
            return self._alias_exact[norm]
        q = token_set(name)
        best: tuple[float, int, str] | None = None
        for alias_set, key in self._alias_sets:
            score = jaccard(q, alias_set)
            # An alias fully contained in the query ("unsalted butter, softened") is strong.
            if alias_set and alias_set <= q:
                score = max(score, 0.5 + 0.1 * len(alias_set))
            cand = (score, len(alias_set), key)
            if best is None or cand[:2] > best[:2]:
                best = cand
        if best is None or best[0] < threshold:
            return None
        return best[2]


@lru_cache(maxsize=4)
def load_kb(path: str | None = None) -> KnowledgeBase:
    p = Path(path) if path else get_settings().data_dir / "ingredients.yaml"
    return KnowledgeBase.from_yaml(p)
