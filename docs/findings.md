# Findings — lab notebook

Every number below was produced by running the code in this repository on the **synthetic**
seeded catalog (`R2C_SEED=42`); the JSON artifacts they were copied from are in
`evals/results/`. Nothing here describes a real store.

## 2026-11-02 — Hybrid retrieval baseline (Recall@10, 100 queries)

Setup: 100 ingredient → SKU queries (`catalog/retrieval_eval.py`), one per KB item, using a
recipe-style alias that differs from the product title where one exists ("scallions",
"garbanzo beans", "minced beef"). Relevant set = every SKU of the item carried by store `S02`.
Artifact: `evals/results/retrieval_ablation.json`.

| Retriever | Recall@10 | Hit@1 | MRR |
|---|---|---|---|
| Dense (LSA, 160 dims, word + char 3-5-gram TF-IDF) | 0.927 | 0.82 | 0.859 |
| Sparse (BM25, k1 = 1.2, b = 0.75) | 0.888 | 0.81 | 0.840 |
| **Hybrid (RRF, k = 60)** | **0.934** | **0.83** | **0.866** |

Observations

- BM25 misses morphology and spelling variants that do not share a whole token with the
  product title; character n-grams on the dense side recover most of them.
- RRF gives a small gain over dense alone. Both lists are truncated at depth 50 before
  fusion; BM25 contributes nothing for queries with zero term overlap.
- The dense side is LSA, not a neural encoder. Pure synonyms with no shared characters
  (e.g. "garbanzo" → "Chickpeas") are only found when a product description carries the
  synonym, which ~50 % of listings do. A neural embedder is the obvious upgrade.
- Dimension sweep on the same queries (so treat as indicative, not tuned on held-out data):
  64 dims → hybrid R@10 0.891, 128 → 0.928, 160 → 0.934, 256 → 0.927. 160 was the default
  before the sweep and is kept.
- Implementation note: a full LAPACK SVD of the 685 × 6,374 TF-IDF matrix took ~24 s on the
  development machine; the equivalent eigendecomposition of the 685 × 685 Gram matrix gives
  identical results in ~1 s.
