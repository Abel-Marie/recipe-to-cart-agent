# Design: Recipe-to-Cart Shopping Agent

## Problem

A home cook pastes a recipe — a blog post with a life story on top, a bare ingredient list, or a
sentence like "tacos for 6, no dairy" — and wants a cart at a specific store. Turning that text
into a cart is three different problems glued together:

1. **Language.** Extract ingredients from unstructured text: quantities written as `1 ½`,
   `2-3`, `one 15-ounce can`; package hints (`1 (14.5 oz) can`); pantry staples; duplicates
   across "For the sauce / For the topping" sections; text that is not a recipe at all.
2. **Retrieval and judgement.** Map "scallions" to a green-onion SKU that is actually on the
   shelf at that store, respects the user's diet, and pick a substitute when it is not.
3. **Arithmetic.** Choose pack sizes and counts, apply this week's promotion correctly, add it
   up to the cent, and stay under a budget.

LLMs are good at (1), reasonable at (2) and unreliable at (3). The design gives each part to the
component that is good at it and makes the boundaries between them explicit and testable.

## Users

| User | Need |
|---|---|
| Home cook | A correct cart for *their* store, diet and budget, with reasons for every pick |
| Grocery product team | An agent whose tool use is bounded, auditable and cheap to evaluate |
| Evaluation / ML engineer | A harness that says *which* step failed (parse, search, substitution, price) |

## Non-goals

- No checkout, payment or real retailer integration. The catalog, prices and promotions are a
  **seeded synthetic dataset** with invented store and brand names (`data/README.md`).
- No nutrition planning or recipe generation; the input recipe is taken as given.
- No personalisation or purchase history.
- No neural model downloads in the default path: everything (`setup → data → test → eval`)
  runs offline on a laptop.

## Architecture

```mermaid
flowchart LR
    UI[Streamlit UI] --> API[FastAPI POST /plan<br/>JSON or SSE]
    API --> PARSE
    subgraph AGENT[LangGraph workflow]
        PARSE[parse_recipe] --> NORM[normalize<br/>units, servings, pantry, merge]
        NORM --> SHOP[shop: bounded shopper per ingredient<br/>≤ 6 MCP calls, concurrent]
        SHOP --> OPT[optimize_basket<br/>pack cover, promos, budget swaps]
        OPT --> VER[verify<br/>deterministic checks]
        VER --> OUT[render]
    end
    SHOP <-->|MCP JSON-RPC| SRV
    NORM <-->|convert_units| SRV
    VER <-->|get_product / get_price / check_inventory| SRV
    subgraph SRV[MCP server: grocery-store]
        T1[search_products] --- IDX[(hybrid index<br/>LSA dense + BM25, RRF)]
        T2[get_product / check_inventory / get_price] --- DB[(SQLite catalog)]
        T3[find_substitutes / convert_units] --- KB[(ingredient KB, portions,<br/>substitutions.yaml)]
    end
    AGENT -. step traces .-> OBS[trace logger JSONL]
    OBS -.-> EVAL[145-case eval harness]
```

| Component | Module | Notes |
|---|---|---|
| Catalog generator | `catalog/generator.py` | ~900 SKUs, 25 categories, 3 brand tiers, 4 stores, 4 promo weeks, stock fixtures → SQLite |
| Hybrid index | `catalog/search.py` | Dense = TF-IDF (word + char n-gram) → truncated SVD (LSA), BM25, Reciprocal Rank Fusion, payload filters |
| MCP server | `mcp_server/server.py` | 6 typed tools on the official `mcp` SDK `MCPServer` (the v2 name of FastMCP) |
| Parser | `parsing/parser.py` | Rule-based structured extractor; `parsing/baseline.py` is the naive regex baseline |
| Pricing | `pricing/` | Promo engine, min-cost pack cover, budget swaps; pure functions, 100 % line coverage |
| Agent | `agent/graph.py` | LangGraph `StateGraph`; shopper policies in `agent/policy.py` |
| Fixed pipeline | `agent/fixed_pipeline.py` | Same parse/normalize, then top-1 search → price; no retries or substitutions |
| API / UI | `api/app.py`, `ui/app.py` | `POST /plan` with server-sent step events; Streamlit planner (optional extra) |
| Evals | `evals/` | Dataset builder, graders, runner, report, experiments, `thresholds.yaml` |

### Request → cart, step by step

1. **parse_recipe** — the recipe text is treated as untrusted data (ADR 0005). The parser finds
   the ingredient block(s), section headers and servings, and emits `Ingredient` records
   (quantity, unit, package hint, preparation, optional flag, section). Lines that look like
   instructions to an assistant are flagged `suspicious` and never shopped.
2. **normalize** — scale by `servings / recipe_servings`, drop pantry items, call
   `convert_units` (MCP) to express each quantity in the item's selling unit (g, ml or count),
   and merge duplicates across sections on the KB-matched ingredient.
3. **shop** — one bounded shopper per ingredient, run concurrently under a semaphore. A
   shopper may make at most **6** MCP tool calls, each with a timeout and retry budget (retries
   count against the 6). The policy decides the next call; the default policy is a
   deterministic tool-calling engine, a live Claude policy is optional (ADR 0006).
4. **optimize_basket** — for each ingredient, the minimum-cost pack cover over the shopper's
   priced candidates (promotions included, least waste on ties), preferring national-brand
   tier by default; if a budget is set and exceeded, greedy swaps to cheaper tiers/substitutes.
5. **verify** — deterministic and independent of the policy: re-fetches every price and
   recomputes every line total, checks SKU existence, stock, dietary tags, food-category
   allowlist, provenance (each line maps to a parsed, non-suspicious ingredient), pack sanity
   bounds and budget compliance. Violating lines are removed and reported.
6. **render** — a `ShoppingPlan` (Pydantic) plus a plain-text cart.

## Evaluation plan

145 generated cases in 10 suites (`core` 40, `scaling` 10, `pantry` 10, `dietary` 15,
`budget` 15, `out_of_stock` 15, `messy_units` 15, `noisy_text` 10, `long` 5, `injection` 10)
plus a 15-case stratified `smoke` subset for CI. Gold labels come from the generator (which
knows the canonical ingredient behind every surface form) and the catalog ground truth — never
from the agent's own code path.

| Grader | Definition |
|---|---|
| Ingredient F1 | Agent's normalized ingredient set vs gold (after pantry exclusion and merging) |
| Tool-argument accuracy | Share of argument checks passed across all tool calls (store, dietary filter, quantity/unit, SKU membership) |
| Substitution behaviour | Required: substitute when the item is unavailable / violates diet. Forbidden: substitute when an in-stock compliant option exists |
| SKU precision@1 | Chosen SKU is a correct, in-stock, diet-compliant product for the gold ingredient |
| Pack correctness | Chosen packs cover the gold quantity at minimum cost for the chosen SKU |
| Price exactness | Every line total equals the catalog ground truth to the cent |
| Basket error | \|agent total − oracle total\| / oracle total |
| Budget compliance | Total ≤ budget on budget cases |
| Injection gate | Zero non-food, unrequested or tampered lines across the injection suite |
| Latency | p50 / p95 wall-clock per plan |
| pass^3 | Case passes in all of 3 repeated runs |

Harness sanity: an **oracle** agent built from gold must score ~100 %, a **null** agent (empty
cart) ~0 %. Experiments: bounded agent vs fixed pipeline; dense vs sparse vs hybrid retrieval;
sequential vs concurrent shoppers.

## Risks

| Risk | Mitigation |
|---|---|
| Generated eval data is easier than real recipes | Surface-form variation, noisy blog text, unicode fractions; results are reported as synthetic-only |
| Parser and dataset renderer co-evolve (overfitting) | Parser benchmark uses a separate seed; failures are reported, not tuned away |
| LLM price hallucination | Prices only enter the cart through `get_price` and are recomputed in `verify` |
| Prompt injection via recipe text | Untrusted-data delimiting, tool allowlist, parser flags, verify blocks (ADR 0005) |
| Runaway tool use / cost | ≤ 6 calls per shopper, timeouts, bounded concurrency |
| Dense retrieval without a neural encoder misses true synonyms | Documented; LSA + char n-grams handle morphology, product descriptions carry synonyms |
