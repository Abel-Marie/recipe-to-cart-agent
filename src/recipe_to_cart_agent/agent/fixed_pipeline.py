"""Fixed, non-agentic pipeline baseline (ADR 0003 ablation).

Same parser, normalize, optimizer and verify steps as the agent, run as a straight sequence
(no LangGraph). Per ingredient: ``search_products`` top-1 (store + dietary filter) →
``get_price`` → optimise. No inventory check, no relevance check, no substitution, no retries.
"""

from __future__ import annotations

import time

from recipe_to_cart_agent.agent import steps
from recipe_to_cart_agent.agent.budget import BudgetedCaller, BudgetExceeded
from recipe_to_cart_agent.agent.graph import AgentDeps, PlanState, assemble_plan
from recipe_to_cart_agent.agent.policy import make_candidates
from recipe_to_cart_agent.mcp_server.client import ToolError, TransientToolError
from recipe_to_cart_agent.parsing.parser import parse_recipe
from recipe_to_cart_agent.schemas import (
    NormalizedIngredient,
    PlanRequest,
    ShopperResult,
    ShoppingPlan,
    StepTrace,
)

UNKNOWN_STOCK = 10**6


class FixedPolicy:
    name = "fixed"

    async def shop(
        self, ing: NormalizedIngredient, req: PlanRequest, call: BudgetedCaller
    ) -> ShopperResult:
        out = ShopperResult(ingredient=ing.name, canonical=ing.canonical, required=ing.quantity)
        try:
            found = await call(
                "search_products",
                {
                    "query": ing.name,
                    "store_id": req.store_id,
                    "dietary": list(req.dietary),
                    "limit": 1,
                },
            )
            if not found["results"]:
                out.status, out.reason = "unresolved", "no search results"
            else:
                top = found["results"][0]
                prices = await call("get_price", {"store_id": req.store_id, "skus": [top["sku"]]})
                out.candidates = make_candidates([top], prices, {top["sku"]: UNKNOWN_STOCK})
                if top["size_unit"] != ing.unit:
                    out.required = None
                out.reason = f"top search result for '{ing.name}'"
                if not out.candidates:
                    out.status = "unresolved"
        except (BudgetExceeded, ToolError, TransientToolError) as exc:
            out.status, out.reason, out.candidates = "unresolved", str(exc), []
        out.tool_calls = call.used
        return out


async def run_fixed_pipeline(req: PlanRequest, deps: AgentDeps) -> ShoppingPlan:
    settings = deps.settings.model_copy(update={"tool_retries": 0})
    state: PlanState = {"request": req, "steps": [], "unresolved": [], "violations": []}

    def trace(name: str, t0: float, n0: int) -> None:
        state["steps"].append(
            StepTrace(
                step=name,
                ms=round((time.perf_counter() - t0) * 1000, 3),
                tool_calls=len(deps.client.records) - n0,
            )
        )

    t0, n0 = time.perf_counter(), len(deps.client.records)
    state["parsed"] = parse_recipe(req.recipe_text)
    trace("parse_recipe", t0, n0)

    t0, n0 = time.perf_counter(), len(deps.client.records)
    normalized, excluded, violations = await steps.normalize(state["parsed"], req, deps.client)
    state["normalized"], state["excluded"] = normalized, excluded
    state["violations"] += violations
    trace("normalize", t0, n0)

    t0, n0 = time.perf_counter(), len(deps.client.records)
    state["shopped"] = await steps.shop_all(normalized, req, deps.client, FixedPolicy(), settings)
    trace("shop", t0, n0)

    t0, n0 = time.perf_counter(), len(deps.client.records)
    lines, swaps, unresolved = steps.optimize(state["shopped"], req)
    state["lines"], state["swaps"] = lines, swaps
    state["unresolved"] += unresolved
    trace("optimize_basket", t0, n0)

    t0, n0 = time.perf_counter(), len(deps.client.records)
    kept, v2, removed = await steps.verify(lines, normalized, req, deps.client)
    state["lines"] = kept
    state["violations"] += v2
    state["unresolved"] += removed
    trace("verify", t0, n0)

    return assemble_plan(state, deps)
