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

## 2026-11-02 — Recipe parser: structured vs naive rule baseline (50 recipes)

Setup (`parsing/benchmark.py`, artifact `evals/results/parser_benchmark.json`):

- **50-recipe benchmark** (494 gold ingredient lines): 40 recipes rendered from the dish
  templates with seed 2026 (8 each in `clean`, `card`, `blog`, `bare` and `chat` style) plus
  10 hand-written recipes with hand-assigned labels (`data/recipes/handwritten.yaml`).
- **10 held-out hand-written recipes** (90 gold lines, `data/recipes/heldout.yaml`), written and
  labelled after the parser was frozen and scored exactly once.
- Ingredient F1 = micro F1 over the multiset of KB keys per recipe (a parsed line's key is the
  KB match of its name). Field accuracies are over matched lines; quantity uses the upper
  bound of ranges, tolerance 1 %.
- Baseline (`parsing/baseline.py`): "every line starting with a digit is
  `<number> <unit?> <name>`". The spec also mentions a CRF baseline; it was not built (no
  labelled training corpus, and it would add a dependency for a comparison the rule baseline
  already makes clear).

| Parser | Set | Precision | Recall | **F1** | Qty acc | Unit acc | Package-hint acc |
|---|---|---|---|---|---|---|---|
| Naive rule baseline | 50-recipe benchmark | 1.000 | 0.557 | **0.715** | 0.960 | 0.678 | 0.949 |
| Structured parser v0 | 50-recipe benchmark | 0.994 | 0.984 | **0.989** | — | — | — |
| Structured parser (final) | 50-recipe benchmark | 0.998 | 1.000 | **0.999** | 0.998 | 0.998 | 1.000 |
| Naive rule baseline | held-out (10) | 0.957 | 0.733 | **0.830** | 0.939 | 0.754 | 0.954 |
| Structured parser (final) | held-out (10) | 0.955 | 0.944 | **0.950** | 0.988 | 0.976 | 1.000 |

v0 field accuracies are omitted: they were computed before a scorer fix (duplicated keys such as
butter in two sections are now aligned on quantity first) and are not comparable.

Baseline F1 by style: clean 0.986, card 0.000 (every line starts with a `▢` checkbox), blog
0.744, bare 0.696, chat 0.806, hand-written 0.821.

Observations

- **Read the 0.999 with suspicion.** The generated recipes come from a renderer written
  alongside the parser, and the v0 → final fixes (markdown `**Header**` being treated as a bullet,
  inline comma-separated requests, `pinch of salt` without a number, a `NOTES:` line parsed as
  an ingredient, `4 servings` word order) were found by inspecting failures on the 10
  hand-written benchmark recipes. The **held-out F1 of 0.950** is the honest estimate.
- Held-out failures (all 10 recipes inspected):
  - *Parser*: `4 boneless, skinless chicken breasts` (the comma splits the name, so the item is
    lost); `glaze: 1/2 cup ketchup + 2 tbsp brown sugar` (two items on one line, both missed);
    `Garnish: sliced scallions, chopped peanuts, lime wedges` (lime missed);
    `2 packed cups fresh basil` and `2 skin-on salmon fillets (6 oz each)` (unit missed);
    `a few grinds of black pepper` (read as quantity 3).
  - *KB matcher* (parse was fine, the name → item match was wrong): `water` → canned tuna (alias
    "tuna in water"), `rice vinegar` → white rice, `sun-dried tomatoes in oil` → roma tomatoes.
    Token-containment matching is too generous for out-of-catalog items; these become wrong
    cart lines downstream.
- The baseline's precision is high because the KB matcher is forgiving (a name such as
  `(14.5 oz) cans diced tomatoes` still contains the alias `diced tomatoes`); its weakness is
  recall (unicode fractions, checkbox bullets, unquantified lines) and units (0.68).
