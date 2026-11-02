# ADR 0003: Bounded concurrent shoppers inside a deterministic LangGraph workflow

- Status: accepted
- Date: 2026-11-02

## Context

A fully autonomous agent loop over a whole recipe is hard to bound, hard to evaluate step by
step, and slow when it serialises 15 ingredients. A fixed pipeline (search → take top-1 → price)
is fast but cannot react to out-of-stock items, diet conflicts or poor search results.

## Decision

- The outer workflow is a fixed LangGraph `StateGraph`:
  `parse_recipe → normalize → shop → optimize_basket → verify → render`. Control flow between
  steps is deterministic; agency is confined to the `shop` step.
- Inside `shop`, one **shopper** per ingredient runs a policy-driven tool loop with a hard
  budget of **6 MCP tool calls**. Each call has a timeout (`R2C_TOOL_TIMEOUT_S`) and a retry
  budget (`R2C_TOOL_RETRIES`); retries count against the 6. A shopper that runs out of budget
  returns what it has with an `unresolved` reason instead of raising.
- Shoppers run concurrently with `asyncio` under a semaphore (`R2C_MAX_CONCURRENCY`, default
  8). Setting it to 1 gives sequential shoppers for the latency experiment.
- The shopper policy (deterministic): `search_products` (store filter, *no* dietary filter, so a
  diet conflict is visible) → keep hits that are the same item as the ingredient (title tokens
  vs the recipe name or the KB-normalized name) → if the item violates the diet, search again
  with the dietary filter for a compliant variant of the same item (gluten-free spaghetti) →
  `check_inventory` → `get_price`. If the item violates the diet or is out of stock:
  `find_substitutes` → search → inventory → price for the first substitute (its ratio converts
  the quantity). The policy chooses candidates; the optimiser chooses packs.
- `agent/fixed_pipeline.py` is the non-agentic baseline: the same parse/normalize, then
  `search_products` top-1 → `get_price` → optimise, with no inventory check, no candidate
  filtering and no substitution.

## Consequences

- Worst-case tool cost is `6 × ingredients` per plan, known in advance.
- The bounded agent vs fixed pipeline comparison isolates the value of tool-use agency.
- A second substitute cannot be explored within 6 calls; that failure mode is visible in evals.
