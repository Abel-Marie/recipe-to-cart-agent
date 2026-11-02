"""LangGraph workflow: parse_recipe → normalize → shop → optimize_basket → verify → render.

Control flow between steps is fixed; agency lives only inside ``shop`` (bounded shoppers,
ADR 0003). Runtime dependencies (MCP client, policy, settings) are bound by closure, so the graph
state holds only serialisable data.
"""

from __future__ import annotations

import operator
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from itertools import pairwise
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from recipe_to_cart_agent.agent import steps
from recipe_to_cart_agent.agent.policy import DeterministicPolicy, ShopperPolicy
from recipe_to_cart_agent.config import Settings, get_settings
from recipe_to_cart_agent.mcp_server.client import ToolClient, open_tool_client
from recipe_to_cart_agent.mcp_server.tools import GroceryTools
from recipe_to_cart_agent.parsing.parser import parse_recipe
from recipe_to_cart_agent.schemas import (
    CartLine,
    ExcludedIngredient,
    NormalizedIngredient,
    ParsedRecipe,
    PlanRequest,
    ShopperResult,
    ShoppingPlan,
    StepTrace,
    Violation,
)

STEP_NAMES = ("parse_recipe", "normalize", "shop", "optimize_basket", "verify", "render")


class PlanState(TypedDict, total=False):
    request: PlanRequest
    parsed: ParsedRecipe
    normalized: list[NormalizedIngredient]
    excluded: list[ExcludedIngredient]
    shopped: list[ShopperResult]
    lines: list[CartLine]
    swaps: list[str]
    unresolved: Annotated[list[str], operator.add]
    violations: Annotated[list[Violation], operator.add]
    steps: Annotated[list[StepTrace], operator.add]
    plan: ShoppingPlan


@dataclass
class AgentDeps:
    client: ToolClient
    policy: ShopperPolicy
    settings: Settings


def make_policy(settings: Settings) -> ShopperPolicy:
    if settings.policy == "claude":
        from recipe_to_cart_agent.agent.llm import ClaudePolicy

        return ClaudePolicy(settings)
    return DeterministicPolicy()


@asynccontextmanager
async def open_agent(
    settings: Settings | None = None,
    policy: ShopperPolicy | None = None,
    tools: GroceryTools | None = None,
    *,
    seed: int = 0,
) -> AsyncIterator[AgentDeps]:
    s = settings or get_settings()
    async with open_tool_client(s, tools, seed=seed) as client:
        yield AgentDeps(client=client, policy=policy or make_policy(s), settings=s)


Node = Callable[[PlanState], Awaitable[dict[str, Any]]]


def _timed(name: str, deps: AgentDeps, fn: Node) -> Node:
    async def node(state: PlanState) -> dict[str, Any]:
        n0 = len(deps.client.records)
        t0 = time.perf_counter()
        update = await fn(state)
        trace = StepTrace(
            step=name,
            ms=round((time.perf_counter() - t0) * 1000, 3),
            tool_calls=len(deps.client.records) - n0,
            tokens_in=sum(r.tokens_in for r in update.get("shopped", [])),
            tokens_out=sum(r.tokens_out for r in update.get("shopped", [])),
        )
        return {**update, "steps": [trace]}

    return node


def build_graph(deps: AgentDeps) -> Any:
    async def parse_node(state: PlanState) -> dict[str, Any]:
        return {"parsed": parse_recipe(state["request"].recipe_text)}

    async def normalize_node(state: PlanState) -> dict[str, Any]:
        items, excluded, violations = await steps.normalize(
            state["parsed"], state["request"], deps.client
        )
        return {"normalized": items, "excluded": excluded, "violations": violations}

    async def shop_node(state: PlanState) -> dict[str, Any]:
        shopped = await steps.shop_all(
            state["normalized"], state["request"], deps.client, deps.policy, deps.settings
        )
        return {"shopped": shopped}

    async def optimize_node(state: PlanState) -> dict[str, Any]:
        lines, swaps, unresolved = steps.optimize(state["shopped"], state["request"])
        return {"lines": lines, "swaps": swaps, "unresolved": unresolved}

    async def verify_node(state: PlanState) -> dict[str, Any]:
        lines, violations, removed = await steps.verify(
            state["lines"], state["normalized"], state["request"], deps.client
        )
        return {"lines": lines, "violations": violations, "unresolved": removed}

    async def render_node(state: PlanState) -> dict[str, Any]:
        return {"plan": assemble_plan(state, deps)}

    g = StateGraph(PlanState)
    for name, fn in zip(
        STEP_NAMES,
        (parse_node, normalize_node, shop_node, optimize_node, verify_node, render_node),
        strict=True,
    ):
        g.add_node(name, _timed(name, deps, fn))  # type: ignore[call-overload]
    g.add_edge(START, STEP_NAMES[0])
    for a, b in pairwise(STEP_NAMES):
        g.add_edge(a, b)
    g.add_edge(STEP_NAMES[-1], END)
    return g.compile()


def assemble_plan(state: PlanState, deps: AgentDeps | None) -> ShoppingPlan:
    req = state["request"]
    lines = state.get("lines", [])
    total = steps.basket_total(lines)
    violations = list(state.get("violations", []))
    within = req.budget is None or total <= req.budget
    if not within:
        violations.append(
            Violation(kind="over_budget", detail=f"total {total} exceeds budget {req.budget}")
        )
    plan = ShoppingPlan(
        store_id=req.store_id,
        servings=req.servings or state["parsed"].servings,
        recipe_servings=state["parsed"].servings,
        lines=lines,
        total=total,
        budget=req.budget,
        within_budget=within,
        swaps=state.get("swaps", []),
        ingredients=state.get("normalized", []),
        excluded=state.get("excluded", []),
        unresolved=list(state.get("unresolved", [])),
        violations=violations,
        steps=list(state.get("steps", [])),
        tool_calls=len(deps.client.records) if deps else 0,
    )
    plan.text = steps.render_text(plan)
    return plan


async def run_plan(req: PlanRequest, deps: AgentDeps) -> ShoppingPlan:
    final = await build_graph(deps).ainvoke({"request": req})
    plan: ShoppingPlan = final["plan"]
    # the render step's own trace is appended after the plan object was assembled
    plan.steps = list(final["steps"])
    return plan


async def stream_plan(req: PlanRequest, deps: AgentDeps) -> AsyncIterator[tuple[str, Any]]:
    """Yield (step_name, update) after every node; the final update carries the plan."""
    graph = build_graph(deps)
    async for chunk in graph.astream({"request": req}, stream_mode="updates"):
        for name, update in chunk.items():
            yield name, update


async def plan_recipe(
    req: PlanRequest, settings: Settings | None = None, policy: ShopperPolicy | None = None
) -> ShoppingPlan:
    """Convenience: open an in-process MCP connection, run the workflow, close it."""
    async with open_agent(settings, policy) as deps:
        return await run_plan(req, deps)
