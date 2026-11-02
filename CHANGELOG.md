# Changelog

All notable changes to this project. Dates are the real dates the work was done. All metrics
are measured on the synthetic seeded catalog and generated/hand-written recipes in this repo.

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
