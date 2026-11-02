# ADR 0004: Structured outputs everywhere

- Status: accepted
- Date: 2026-11-02

## Context

Every boundary in this system — parser output, tool input/output, model output, API response —
is a place where a malformed value can silently propagate (a price as a float, a quantity as a
string, a missing SKU).

## Decision

- Core schemas live in `schemas.py`: `Ingredient`, `NormalizedIngredient`, `ToolCall`,
  `ShopperResult`, `CartLine`, `ShoppingPlan`, `PlanRequest`, plus catalog records
  (`Product`, `Promotion`).
- Models use `extra="forbid"`; money fields are `Decimal`; dietary tags and promo types are
  `Literal` types; quantities are non-negative.
- MCP tool outputs are Pydantic models, so the SDK publishes an output schema and validates
  structured content; tool inputs are validated by the SDK from function signatures.
- A live model's tool calls are validated against the tool input schema before dispatch and its
  final selection must parse as a `ProductSelection`; parse failures count as a tool call and
  are retried within the shopper budget.

## Consequences

- Bad data fails loudly at the boundary where it was produced.
- The API's OpenAPI schema and the MCP tool schemas are generated from the same models.
