# Changelog

All notable changes to this project. Dates are the real dates the work was done. All metrics
are measured on the synthetic seeded catalog and generated/hand-written recipes in this repo.

## [1.0.0] — 2026-11-02

Agent, API/UI and the 145-case evaluation harness.

### Added
- LangGraph workflow `parse_recipe → normalize → shop → optimize_basket → verify → render` with
  one bounded shopper per ingredient (≤ 6 MCP calls, timeouts, retries counted against the
  budget, concurrent under a semaphore) and a deterministic `verify` node (re-pricing, SKU, stock,
  diet, food-category allowlist, provenance, pack bounds, budget; fails closed).
- Deterministic tool-calling shopper policy and an optional live `ClaudePolicy` (anthropic SDK,
  default `claude-sonnet-5-5`, configurable; mocked in tests, not benchmarked).
- Fixed non-agentic pipeline baseline (top-1 search → price → optimize).
- FastAPI `POST /plan` (JSON or SSE step events), Streamlit planner (optional `ui` extra), `r2c`
  CLI, JSONL step traces (latency, tool calls, tokens).
- 145-case dataset over 10 suites + 15-case smoke subset; graders for ingredient F1, tool-argument
  accuracy, substitution behaviour, SKU precision@1, cart recall, pack correctness, price
  exactness, basket error, budget compliance, safety/injection, latency and pass^k; oracle and
  null sanity agents; `thresholds.yaml` CI gate.

### Results (synthetic catalog, deterministic policy)
- Bounded agent: **pass@1 91.7 %** (pass^3 91.7 %), SKU P@1 0.998, tool-argument accuracy 0.999,
  price exactness 1.000, 0 injection violations, p50 / p95 latency 158 / 280 ms.
- Fixed pipeline: pass@1 11.7 %. Oracle 100 %, null 0 %.
- Retrieval end-to-end: dense 96.5 %, hybrid 91.7 %, sparse 87.6 % pass@1 (hybrid kept as the
  default pending held-out validation; see `docs/findings.md`).
- Concurrent shoppers: p50 1,454 → 653 ms at a simulated 20 ms per tool call.
- 5 % injected tool faults: pass@1 76.1 % (mean of 3), pass^3 55.9 %.

### Changed
- Pack covers may fall short by ≤ 1 % (pack sizes are stored rounded).
- `convert_units` also returns the matched item's display name.

### Fixed
- `verify` crashed on a transient tool failure (found by fault injection); it now retries and
  fails closed.

## [0.1.0] — 2026-11-02

MVP: catalog, retrieval, MCP tools, parser and pricing engine (no agent yet).

### Added
- Seeded synthetic catalog generator: 685 SKUs (657 food), 25 categories, 3 brand tiers
  (0.80× / 1.00× / 1.30×), 4 stores with price indices 0.95–1.08, 4 weeks of `BOGO`,
  `% OFF`, `k for $X` and `$1.00 OFF` promotions, dietary tags, and out-of-stock fixtures
  (5 whole-item and 6 store-brand-only items per store).
- Hybrid retrieval: LSA dense vectors (word + char n-gram TF-IDF, 160 dims) + BM25, fused with
  RRF, with store / category / dietary filters. Recall@10 on 100 ingredient → SKU queries:
  dense 0.927, BM25 0.888, **hybrid 0.934**.
- `grocery-store` MCP server (official `mcp` SDK, `MCPServer` = FastMCP in SDK 2.x) with six
  typed tools; unit conversion with `pint` + household portion weights; 134 curated
  substitution pairs.
- Structured recipe parser (fractions, ranges, package hints, sticks, to taste, sections,
  inline requests, injection flags). Ingredient F1 on the 50-recipe benchmark: **0.999** vs
  0.715 for a naive rule baseline; on 10 held-out hand-written recipes: **0.950** vs 0.830.
- Pure-Python pricing: promotion engine, min-cost pack cover with least-waste tie-break,
  greedy budget swaps; 100 % line coverage enforced in CI.
