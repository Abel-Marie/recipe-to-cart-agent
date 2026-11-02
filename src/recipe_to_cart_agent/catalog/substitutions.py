"""Curated substitution pairs (data/substitutions.yaml)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

from recipe_to_cart_agent.catalog.kb import KnowledgeBase, load_kb
from recipe_to_cart_agent.config import get_settings


@dataclass(frozen=True)
class SubstitutionPair:
    original: str
    substitute: str
    ratio: float
    note: str


class SubstitutionTable:
    def __init__(self, pairs: list[SubstitutionPair], kb: KnowledgeBase):
        self.kb = kb
        self.by_original: dict[str, list[SubstitutionPair]] = {}
        for p in pairs:
            for k in (p.original, p.substitute):
                if k not in kb.items:
                    raise ValueError(f"substitution references unknown KB key '{k}'")
            self.by_original.setdefault(p.original, []).append(p)

    @classmethod
    def from_yaml(cls, path: Path, kb: KnowledgeBase) -> SubstitutionTable:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        pairs = [
            SubstitutionPair(orig, e["sub"], float(e["ratio"]), e.get("note", ""))
            for orig, entries in raw.items()
            for e in entries
        ]
        return cls(pairs, kb)

    def __len__(self) -> int:
        return sum(len(v) for v in self.by_original.values())

    def for_key(self, key: str, dietary: list[str] | None = None) -> list[SubstitutionPair]:
        need = set(dietary or [])
        return [
            p
            for p in self.by_original.get(key, [])
            if need.issubset(self.kb.get(p.substitute).tags)
        ]


@lru_cache(maxsize=2)
def load_substitutions(path: str | None = None) -> SubstitutionTable:
    p = Path(path) if path else get_settings().data_dir / "substitutions.yaml"
    return SubstitutionTable.from_yaml(p, load_kb())
