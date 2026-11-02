"""Recall@10 of dense vs sparse vs hybrid retrieval on 100 ingredient → SKU queries.

Queries are recipe-style names drawn (seeded) from the KB aliases, preferring aliases that differ
from the product title ("scallions" for Green Onions). Relevant set = every SKU of that item that
the store carries. ``python -m recipe_to_cart_agent.catalog.retrieval_eval`` writes
``evals/results/retrieval_ablation.json``.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from recipe_to_cart_agent.catalog.kb import KnowledgeBase, load_kb
from recipe_to_cart_agent.catalog.search import HybridIndex, Mode
from recipe_to_cart_agent.catalog.store import CatalogStore, load_catalog
from recipe_to_cart_agent.config import REPO_ROOT
from recipe_to_cart_agent.text import tokens

STORE = "S02"


def build_queries(kb: KnowledgeBase, n: int = 100, seed: int = 7) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    keys = sorted(kb.food_keys)
    rng.shuffle(keys)
    queries: list[tuple[str, str]] = []
    for key in keys[:n]:
        item = kb.get(key)
        title = " ".join(tokens(item.name))
        different = [a for a in item.aliases if " ".join(tokens(a)) != title]
        pool = different or list(item.aliases) or [item.name]
        queries.append((rng.choice(sorted(pool)), key))
    return queries


def evaluate(
    index: HybridIndex,
    catalog: CatalogStore,
    queries: list[tuple[str, str]],
    *,
    store_id: str = STORE,
    k: int = 10,
) -> dict[str, dict[str, float]]:
    allowed = catalog.skus_in_store(store_id)
    out: dict[str, dict[str, float]] = {}
    modes: tuple[Mode, ...] = ("dense", "sparse", "hybrid")
    for mode in modes:
        recalls, hits1, rr = [], [], []
        for q, key in queries:
            relevant = {s for s in catalog.skus_for_key(key) if s in allowed}
            ranked = [h.sku for h in index.search(q, k=k, mode=mode, allowed_skus=allowed)]
            found = relevant.intersection(ranked)
            recalls.append(len(found) / min(len(relevant), k))
            hits1.append(1.0 if ranked and ranked[0] in relevant else 0.0)
            first = next((i for i, s in enumerate(ranked) if s in relevant), None)
            rr.append(0.0 if first is None else 1.0 / (first + 1))
        n = len(queries)
        out[mode] = {
            f"recall@{k}": round(sum(recalls) / n, 4),
            "hit@1": round(sum(hits1) / n, 4),
            "mrr": round(sum(rr) / n, 4),
        }
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "evals/results/retrieval_ablation.json")
    args = ap.parse_args(argv)
    kb, catalog = load_kb(), load_catalog()
    index = HybridIndex(catalog.products.values())
    queries = build_queries(kb)
    metrics = evaluate(index, catalog, queries)
    result = {"n_queries": len(queries), "store_id": STORE, "metrics": metrics}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
