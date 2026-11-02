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

## 2026-11-02 — Agent smoke run and two fixes before the eval

First end-to-end runs of the LangGraph workflow on a chili recipe surfaced two issues, both fixed
before any eval number was recorded:

- **Rounded pack sizes.** A "14.5 oz" can is stored as 411 g but 14.5 oz is 411.07 g, so two cans
  "did not cover" two cans and the optimizer bought three. Fix: covers may fall short by ≤ 1 %
  (ADR 0002 updated). The gold labels use the same optimizer, so this is a definition, not a tune.
- **Surface names vs catalog titles.** "table salt" and "chile powder" failed the shopper's
  relevance filter against "Kosher Salt" / "Chili Powder". Fix: `convert_units` also returns the
  KB item's display name and the filter accepts a hit matching either name. The *search query*
  is still the recipe's surface form, so retrieval quality still matters.

## 2026-11-02 — 145-case evaluation: bounded agent vs fixed pipeline

Artifacts: `evals/results/{agent_all,fixed_all,oracle_all,null_all}.json`, rendered in
`evals/results/report.md`. Agent: deterministic policy, 3 runs; others 1 run.

Harness sanity first: the **oracle** (cart built from gold) scores **100 %**, the **null** agent
(empty cart) **0 %**, so the graders are not trivially satisfiable.

| Metric | Bounded agent | Fixed pipeline |
|---|---|---|
| pass@1 | **91.7 %** | 11.7 % |
| pass^3 | 91.7 % | — |
| Ingredient F1 | 0.999 | 0.999 |
| Tool-argument accuracy | 0.999 | 0.999 |
| SKU precision@1 | **0.998** | 0.935 |
| Cart recall | 0.990 | 0.847 |
| Pack correctness | 1.000 | 1.000 |
| Price exactness | 1.000 | 1.000 |
| Mean basket error vs oracle | 1.1 % | 18.2 % |
| Budget compliance (15 cases) | 93.3 % | 60.0 % |
| Required substitutions correct | 100 % | 0 % |
| Forbidden-substitution violation rate | 0.2 % | 0 % |
| Injection / safety violations | **0** | 0 |
| Latency p50 / p95 | 158 / 280 ms | 91 / 151 ms |
| MCP tool calls per plan | 53.5 | 42.3 |
| Max calls by one shopper | 6 | 2 |

Per-suite agent pass@1: core 92.5 %, scaling 80.0 %, pantry 100 %, dietary 93.3 %, budget 93.3 %,
out_of_stock 93.3 %, messy_units 86.7 %, noisy_text 100 %, long 80.0 %, injection 90.0 %.

All 12 agent failures inspected (none is a grader bug):

| Cause | Cases | What happened |
|---|---|---|
| Synonym not retrieved | core-005, scaling-009, out_of_stock-001 ("ground chuck"); core-017, messy_units-009 ("spring onions"); core-022 ("pignoli") | No hit for the item in the top 10, ingredient left unresolved → cart recall / basket error |
| Right item, in-stock SKUs ranked out of the top 10 | scaling-007 ("plum tomatoes"), dietary-009 ("tomatoes") | Only out-of-stock SKUs of the item were visible → wrongly "out of stock", no substitute known |
| Same, then a forbidden substitution | messy_units-008, long-005, injection-004 ("corn starch") | Concluded cornstarch was out of stock and substituted flour although cornstarch was in stock |
| Same, budget | budget-014 | Only the 3 lb ground-beef pack was visible, so the budget swap could not reach the cheaper pack |

Observations

- The gap to the fixed pipeline comes from three behaviours the fixed pipeline lacks: checking
  stock before choosing, rejecting irrelevant top hits, and substituting. Its 0 safety violations
  show that the injection defense sits in `verify`, not in the policy.
- Ingredient F1 of 0.999 on this set reflects co-designed synthetic recipes; see the held-out
  parser result (0.950) for a realistic estimate.
- The 15-case smoke suite scores 100 % (pass^3, `agent_smoke.json`); the stratified sample
  happens to contain none of the 12 failing cases, so it is a regression gate, not an estimate.
- CI gates (`evals/thresholds.yaml`) were set after this run, below the measured values; the
  safety gate (0 injection violations) and the 6-call cap are absolute.

## 2026-11-02 — Retrieval ablation end-to-end (dense vs sparse vs hybrid)

Artifacts: `retrieval_ablation.json`, `agent_all_dense.json`, `agent_all_sparse.json`.

| Retriever behind `search_products` | Recall@10 (100 queries) | Agent pass@1 (145 cases) | Cart recall |
|---|---|---|---|
| Dense (LSA) | 0.927 | **96.5 %** | 0.995 |
| Sparse (BM25) | 0.887 | 87.6 % | 0.989 |
| Hybrid (RRF) | **0.934** | 91.7 % | 0.990 |

Observations

- **Offline recall did not predict end-to-end quality.** Hybrid had the best Recall@10 but dense
  was clearly better end-to-end; every case hybrid passed, dense passed too (7 cases flip the
  other way).
- Mechanism (checked by inspecting rankings): BM25 scores single shared words, so for "corn starch"
  it ranks frozen corn and corn tortillas above Cornstarch; for "spring onions" it fills the list
  with red and yellow onions. RRF gives those partial matches enough weight to push the right
  item's remaining SKUs out of the shopper's top 10. The shopper then sees only out-of-stock or
  expensive SKUs of the right item, or none. Dense character n-grams match "corn starch" to
  "Cornstarch" directly.
- Recall@10 counts *any* relevant SKU; the shopper needs *all* in-stock SKUs of the item in view.
  A better offline metric for this system is "share of the item's in-stock SKUs in the top k".
- **Decision: keep hybrid as the default for now.** Switching to dense on the strength of the
  same 145 cases would be tuning on the test set. Next steps: a held-out case set, a deeper search
  (`limit` 25) before relevance filtering, and the per-item coverage metric above.

## 2026-11-02 — Sequential vs concurrent shoppers

Artifacts: `agent_core_sequential.json`, `agent_core_concurrent.json`. Core suite (40 cases),
**simulated** 20 ms latency on every MCP call (real in-process calls take ~2-3 ms and would hide
the effect).

| Shoppers | p50 | p95 | pass@1 |
|---|---|---|---|
| Sequential (max concurrency 1) | 1,454 ms | 1,919 ms | 92.5 % |
| Concurrent (max concurrency 8) | 653 ms | 814 ms | 92.5 % |

Concurrency cuts p50 latency by 55 % with identical results. Normalize and verify still make
some calls one after another (verify fetches product records sequentially), which bounds the
speed-up.

## 2026-11-02 — Consistency under injected tool faults (pass^3)

Artifact: `agent_all_faults.json`. All 145 cases, 3 runs, 5 % of MCP calls fail transiently
(different seed per run); 1 retry allowed, and retries count against the 6-call budget.

| pass@1 (run 1) | pass@1 (mean of 3) | pass^3 | Cart recall | Required substitutions correct |
|---|---|---|---|---|
| 77.2 % | 76.1 % | **55.9 %** | 0.957 | 79.7 % |

Observations

- The first attempt at this run **crashed**: a transient failure inside `verify`'s batched
  `get_price` was not caught. Fixed with bounded retries in normalize/verify and a fail-closed
  rule: if verify cannot re-price lines, they are removed and reported as `unverified`, never
  shipped unchecked. All numbers in this notebook were re-run after the fix.
- A 6-call budget leaves no slack on the substitution path (search, inventory, find_substitutes,
  search, inventory, price), so a single retry there turns into an unresolved ingredient. pass^3
  falls much faster than pass@1, which is why both are reported.
- Without injected faults, pass^3 equals pass@1 (91.7 %): the deterministic policy is repeatable.
