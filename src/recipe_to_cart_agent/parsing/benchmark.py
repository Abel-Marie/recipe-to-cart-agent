"""50-recipe parser benchmark: structured parser vs naive rule baseline.

* 40 recipes rendered from the dish templates (seed 2026, 8 per style: clean, card, blog, bare,
  chat). Gold comes from the template.
* 10 hand-written recipes with hand-assigned gold (``data/recipes/handwritten.yaml``).

Ingredient F1 compares the multiset of KB keys per recipe (a predicted ingredient's key is the KB
match of its parsed name; unknown items pair with gold ``null`` entries). Field accuracies are
over matched pairs.

    uv run python -m recipe_to_cart_agent.parsing.benchmark          # evaluate
    uv run python -m recipe_to_cart_agent.parsing.benchmark --build  # regenerate the JSONL
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

from recipe_to_cart_agent.catalog.kb import KnowledgeBase, load_kb
from recipe_to_cart_agent.config import REPO_ROOT, get_settings
from recipe_to_cart_agent.datagen.recipes import STYLES, load_dishes, render_recipe
from recipe_to_cart_agent.parsing.baseline import parse_recipe_baseline
from recipe_to_cart_agent.parsing.parser import parse_recipe
from recipe_to_cart_agent.schemas import ParsedRecipe

BENCH_SEED = 2026
N_PER_STYLE = 8


def bench_path() -> Path:
    return get_settings().data_dir / "recipes" / "parser_benchmark.jsonl"


def build_benchmark(seed: int = BENCH_SEED) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    kb = load_kb()
    dishes = load_dishes()
    order = rng.sample(range(len(dishes)), k=len(STYLES) * N_PER_STYLE)
    rows: list[dict[str, Any]] = []
    for n, idx in enumerate(order):
        style = STYLES[n // N_PER_STYLE]
        r = render_recipe(dishes[idx], rng, kb, style=style)
        rows.append(
            {
                "id": f"gen{n + 1:02d}",
                "source": "generated",
                "style": style,
                "text": r.text,
                "gold": [
                    {"key": g.key, "quantity": g.quantity, "unit": g.unit, "hint": g.package_hint}
                    for g in r.items
                ],
            }
        )
    rows.extend(_yaml_rows("handwritten.yaml", "handwritten"))
    return rows


def load_benchmark(path: Path | None = None) -> list[dict[str, Any]]:
    p = path or bench_path()
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _qty_ok(pred: float | None, gold: float | None) -> bool:
    if pred is None or gold is None:
        return pred is None and gold is None
    return abs(pred - gold) <= 0.01 * max(1.0, abs(gold))


def score(
    rows: list[dict[str, Any]], parse_fn: Callable[[str], ParsedRecipe], kb: KnowledgeBase
) -> dict[str, Any]:
    tp = fp = fn = 0
    matched = qty_ok = unit_ok = hint_ok = 0
    by_group: dict[str, Counter[str]] = {}
    for row in rows:
        parsed = parse_fn(row["text"])
        preds = [(kb.match(i.name), i) for i in parsed.ingredients if not i.suspicious and i.name]
        golds = list(row["gold"])
        remaining = list(golds)
        r_tp = 0
        for key, ing in preds:
            same = [g for g in remaining if g["key"] == key]
            # duplicated keys (butter in two sections): align on quantity first
            hit = next((g for g in same if _qty_ok(ing.quantity, g["quantity"])), None) or (
                same[0] if same else None
            )
            if hit is None:
                continue
            remaining.remove(hit)
            r_tp += 1
            if key is not None:
                matched += 1
                qty_ok += _qty_ok(ing.quantity, hit["quantity"])
                unit_ok += (ing.unit or None) == (hit["unit"] or None)
                hint_ok += (ing.package_hint or None) == (hit["hint"] or None)
        r_fp, r_fn = len(preds) - r_tp, len(golds) - r_tp
        tp, fp, fn = tp + r_tp, fp + r_fp, fn + r_fn
        g = by_group.setdefault(row["style"], Counter())
        g.update({"tp": r_tp, "fp": r_fp, "fn": r_fn})

    def f1(t: int, p: int, n: int) -> float:
        return 0.0 if t == 0 else 2 * t / (2 * t + p + n)

    return {
        "precision": round(tp / max(tp + fp, 1), 4),
        "recall": round(tp / max(tp + fn, 1), 4),
        "f1": round(f1(tp, fp, fn), 4),
        "quantity_acc": round(qty_ok / max(matched, 1), 4),
        "unit_acc": round(unit_ok / max(matched, 1), 4),
        "package_hint_acc": round(hint_ok / max(matched, 1), 4),
        "f1_by_style": {k: round(f1(v["tp"], v["fp"], v["fn"]), 4) for k, v in by_group.items()},
        "counts": {"tp": tp, "fp": fp, "fn": fn},
    }


def _yaml_rows(name: str, source: str) -> list[dict[str, Any]]:
    raw = yaml.safe_load((get_settings().data_dir / "recipes" / name).read_text(encoding="utf-8"))
    return [
        {
            "id": h["id"],
            "source": source,
            "style": source,
            "text": h["text"],
            "gold": [
                {"key": k, "quantity": None if q is None else float(q), "unit": u, "hint": hint}
                for k, q, u, hint in h["gold"]
            ],
        }
        for h in raw
    ]


def load_heldout() -> list[dict[str, Any]]:
    return _yaml_rows("heldout.yaml", "heldout")


def run(rows: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    rows = rows or load_benchmark()
    heldout = load_heldout()
    kb = load_kb()
    return {
        "n_recipes": len(rows),
        "n_gold_ingredients": sum(len(r["gold"]) for r in rows),
        "structured": score(rows, parse_recipe, kb),
        "baseline": score(rows, parse_recipe_baseline, kb),
        "heldout": {
            "n_recipes": len(heldout),
            "n_gold_ingredients": sum(len(r["gold"]) for r in heldout),
            "structured": score(heldout, parse_recipe, kb),
            "baseline": score(heldout, parse_recipe_baseline, kb),
        },
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", action="store_true", help="regenerate the benchmark JSONL")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "evals/results/parser_benchmark.json")
    args = ap.parse_args(argv)
    if args.build:
        rows = build_benchmark()
        bench_path().write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
        )
    result = run()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
