"""Step-level trace logging: one JSON line per plan with step latencies, tokens and tool calls."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from recipe_to_cart_agent.config import Settings, get_settings
from recipe_to_cart_agent.mcp_server.client import ToolCallRecord
from recipe_to_cart_agent.schemas import PlanRequest, ShoppingPlan


def trace_record(
    plan: ShoppingPlan,
    request: PlanRequest,
    records: list[ToolCallRecord],
    *,
    policy: str,
    run_id: str | None = None,
) -> dict[str, Any]:
    return {
        "run_id": run_id or uuid.uuid4().hex[:12],
        "ts": datetime.now(UTC).isoformat(timespec="seconds"),
        "policy": policy,
        "request": {
            "store_id": request.store_id,
            "servings": request.servings,
            "budget": str(request.budget) if request.budget is not None else None,
            "dietary": list(request.dietary),
            "pantry": list(request.pantry),
            "recipe_chars": len(request.recipe_text),
        },
        "steps": [s.model_dump() for s in plan.steps],
        "latency_ms": round(sum(s.ms for s in plan.steps), 3),
        "tokens_in": sum(s.tokens_in for s in plan.steps),
        "tokens_out": sum(s.tokens_out for s in plan.steps),
        "tool_calls": [
            {
                "tool": r.tool,
                "caller": r.caller,
                "ok": r.ok,
                "latency_ms": r.latency_ms,
                "error": r.error,
                "args": r.args,
            }
            for r in records
        ],
        "result": {
            "lines": len(plan.lines),
            "total": str(plan.total),
            "within_budget": plan.within_budget,
            "unresolved": len(plan.unresolved),
            "violations": [v.kind for v in plan.violations],
        },
    }


def write_trace(record: dict[str, Any], settings: Settings | None = None) -> Path:
    s = settings or get_settings()
    s.trace_dir.mkdir(parents=True, exist_ok=True)
    path = s.trace_dir / f"traces-{record['ts'][:10]}.jsonl"
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(record, default=str) + "\n")
    return path
