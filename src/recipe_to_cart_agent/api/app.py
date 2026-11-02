"""FastAPI service: ``POST /plan`` returns a ShoppingPlan, or streams step events over SSE.

    uv run uvicorn recipe_to_cart_agent.api.app:app --port 8000

Streaming: send ``Accept: text/event-stream`` (or ``?stream=true``). One ``step`` event per
workflow node (with a small summary), then a final ``plan`` event with the full plan.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

from recipe_to_cart_agent import __version__
from recipe_to_cart_agent.agent.graph import open_agent, run_plan, stream_plan
from recipe_to_cart_agent.catalog.store import load_catalog
from recipe_to_cart_agent.config import get_settings
from recipe_to_cart_agent.schemas import PlanRequest, ShoppingPlan
from recipe_to_cart_agent.telemetry import trace_record, write_trace

app = FastAPI(title="recipe-to-cart-agent", version=__version__)


def summarize(step: str, update: dict[str, Any]) -> dict[str, Any]:
    if step == "parse_recipe":
        parsed = update["parsed"]
        return {"ingredients": len(parsed.ingredients), "servings": parsed.servings}
    if step == "normalize":
        return {"items": len(update["normalized"]), "excluded": len(update["excluded"])}
    if step == "shop":
        shopped = update["shopped"]
        return {
            "resolved": sum(r.status == "ok" for r in shopped),
            "substituted": sum(r.status == "substituted" for r in shopped),
            "unresolved": sum(r.status == "unresolved" for r in shopped),
            "tool_calls": sum(r.tool_calls for r in shopped),
        }
    if step == "optimize_basket":
        return {"lines": len(update["lines"]), "swaps": len(update["swaps"])}
    if step == "verify":
        return {"lines": len(update["lines"]), "violations": len(update["violations"])}
    plan: ShoppingPlan = update["plan"]
    return {"lines": len(plan.lines), "total": str(plan.total)}


def sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


@app.get("/stores")
async def stores() -> list[dict[str, Any]]:
    return [s.model_dump() for s in load_catalog().stores.values()]


@app.post("/plan", response_model=ShoppingPlan)
async def plan(req: PlanRequest, request: Request, stream: bool = False) -> Any:
    settings = get_settings()
    wants_sse = stream or "text/event-stream" in request.headers.get("accept", "")
    if not wants_sse:
        async with open_agent(settings) as deps:
            result = await run_plan(req, deps)
            write_trace(
                trace_record(result, req, deps.client.records, policy=deps.policy.name), settings
            )
        return result

    async def events() -> AsyncIterator[str]:
        async with open_agent(settings) as deps:
            final: ShoppingPlan | None = None
            steps = []
            async for step, update in stream_plan(req, deps):
                steps.extend(update.get("steps", []))
                yield sse("step", {"step": step, "summary": summarize(step, update)})
                if step == "render":
                    final = update["plan"]
            if final is not None:
                final.steps = steps
                write_trace(
                    trace_record(final, req, deps.client.records, policy=deps.policy.name),
                    settings,
                )
                yield sse("plan", final.model_dump(mode="json"))

    return StreamingResponse(events(), media_type="text/event-stream")
