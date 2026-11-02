# ADR 0006: Provider abstraction — live Claude + deterministic policy fallback

- Status: accepted
- Date: 2026-11-02

## Context

An evaluation harness that requires paid API calls for every run will not run in CI, cannot be
reproduced by a reviewer without credentials, and makes pass^k measurements expensive. But the
system must still work with a real model.

## Decision

- The shopper's decision-maker is a `ShopperPolicy` protocol: given the ingredient, request
  constraints and the observations so far, return the next tool call or a final selection.
- `DeterministicPolicy` (default, `R2C_POLICY=deterministic`) is a rule-based tool-calling
  engine. It uses the same tools, the same 6-call budget and the same output schema as a model
  would. It does **not** read gold labels; it solves cases through tool outputs and fails some.
- `ClaudePolicy` (`R2C_POLICY=claude`) drives the same loop with the `anthropic` SDK's tool use.
  The model id is configurable (`R2C_CLAUDE_MODEL`); defaults: `claude-sonnet-5-5`, with
  `claude-opus-5-5` and `claude-haiku-5-5` as alternatives. It needs `ANTHROPIC_API_KEY`.
  Unit tests mock the client.
- The evaluation harness (`evals/`) runs any agent (`agent`, `fixed`, `oracle`, `null`) over
  the 145 cases, writes per-case results and an aggregate JSON artifact, and gates CI on the
  15-case smoke suite against `evals/thresholds.yaml`.

## Consequences

- All published numbers in this repository are for the deterministic policy and the fixed
  pipeline, because no API key was available when they were produced. Live-model tiers are
  supported but **not benchmarked here**; running `python -m evals.run --agent agent` with
  `R2C_POLICY=claude` produces comparable artifacts.
- For a deterministic policy pass^3 equals pass@1 unless faults are injected; the harness
  supports `R2C_TOOL_FAILURE_RATE` to measure consistency under transient tool failures.
