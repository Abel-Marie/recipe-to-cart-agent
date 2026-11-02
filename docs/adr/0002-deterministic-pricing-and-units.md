# ADR 0002: The LLM handles language; pure Python handles math

- Status: accepted
- Date: 2026-11-02

## Context

A cart is only useful if its numbers are right. Language models make arithmetic and unit
mistakes, and a promotion such as "2 for $5" interacts non-linearly with pack counts.

## Decision

- **Units.** `convert_units` uses `pint` for standard mass/volume conversions and an ingredient
  knowledge base (`data/ingredients.yaml`) of household portions (cup, tbsp, stick, clove, can,
  slice, bunch, …) expressed in the item's selling unit. The portion values are rounded
  approximations in the style of USDA FoodData Central household measures, not an official
  extract. Volume → mass uses the item's `cup` portion; mass → volume uses its density.
- **Money** is `Decimal`, quantised to cents with `ROUND_HALF_UP`, per line.
- **Promotion engine** (`pricing/promotions.py`): `BOGO` (every second unit free),
  `PCT_OFF` (e.g. 15 % off), `MULTI_BUY` (`k for $X`, remainder at shelf price),
  `AMOUNT_OFF` (`$1.00` off each, floored at zero).
- **Pack optimiser** (`pricing/optimizer.py`): minimum-cost cover of the required quantity using
  up to two distinct SKUs of the same item, bounded pack counts and stock; ties broken by least
  waste, then fewer packs, then SKU id. A cover may fall short by up to 1 % because pack sizes
  are stored rounded (a "14.5 oz" can is 411 g; 14.5 oz is 411.07 g). Items with no quantity ("salt to taste") get the
  cheapest single pack.
- **Budget swaps** (`pricing/budget.py`): if the basket exceeds the budget, repeatedly apply the
  alternative with the largest saving (cheaper tier or substitute) until within budget or no
  alternatives remain.
- These modules import nothing from the agent, the MCP SDK or any model provider, and are held
  to 100 % line coverage in CI.
- Every price in the final cart is recomputed in `verify` from fresh `get_price` results.

## Consequences

- Pricing bugs are unit-test bugs, not prompt bugs.
- A model (when used) only chooses *which* products are candidates; it can never set a price.
