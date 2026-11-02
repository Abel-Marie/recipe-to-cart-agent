"""Evaluation runner and CI gate.

    uv run python -m evals.run --suite all --agent agent --runs 3
    uv run python -m evals.run --suite smoke --agent agent --runs 3 --gate

Agents: ``agent`` (LangGraph workflow, policy from R2C_POLICY), ``fixed`` (non-agentic
pipeline), ``oracle`` (gold), ``null`` (empty cart). Each case runs against a fresh in-process MCP
connection; cases run one after another so latency is per plan. ``--runs k`` repeats every case
k times (different fault-injection seeds) and reports pass^k = share of cases passing all k runs.
Writes ``evals/results/<name>.json``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from evals.agents import null_plan, oracle_plan
from evals.build_dataset import SUITE_SIZES, load_suite
from evals.graders import CaseScore, aggregate, grade_case
from recipe_to_cart_agent.agent.fixed_pipeline import run_fixed_pipeline
from recipe_to_cart_agent.agent.graph import open_agent, run_plan
from recipe_to_cart_agent.catalog.search import Mode
from recipe_to_cart_agent.catalog.store import load_catalog
from recipe_to_cart_agent.config import Settings, get_settings
from recipe_to_cart_agent.mcp_server.client import ToolCallRecord
from recipe_to_cart_agent.mcp_server.tools import GroceryTools
from recipe_to_cart_agent.schemas import PlanRequest, ShoppingPlan

RESULTS_DIR = Path(__file__).parent / "results"
THRESHOLDS = Path(__file__).parent / "thresholds.yaml"


def load_thresholds() -> dict[str, Any]:
    return yaml.safe_load(THRESHOLDS.read_text(encoding="utf-8"))


async def run_case(
    case: dict[str, Any],
    agent: str,
    settings: Settings,
    *,
    seed: int,
    retrieval: Mode,
) -> tuple[ShoppingPlan, list[ToolCallRecord], float]:
    catalog = load_catalog()
    t0 = time.perf_counter()
    if agent == "oracle":
        return oracle_plan(case, catalog, settings.promo_week), [], 0.0
    if agent == "null":
        return null_plan(case), [], 0.0
    req = PlanRequest.model_validate(case["request"])
    tools = GroceryTools(week=settings.promo_week, retrieval_mode=retrieval)
    async with open_agent(settings, tools=tools, seed=seed) as deps:
        t0 = time.perf_counter()
        plan = await (run_fixed_pipeline(req, deps) if agent == "fixed" else run_plan(req, deps))
        latency = (time.perf_counter() - t0) * 1000
        return plan, list(deps.client.records), latency


async def evaluate(
    cases: list[dict[str, Any]],
    agent: str,
    settings: Settings,
    *,
    runs: int = 1,
    retrieval: Mode = "hybrid",
) -> dict[str, Any]:
    case_th = load_thresholds()["case"]
    catalog = load_catalog()
    all_runs: list[list[CaseScore]] = []
    for r in range(runs):
        scores = []
        for i, case in enumerate(cases):
            plan, records, latency = await run_case(
                case, agent, settings, seed=r * 10_000 + i, retrieval=retrieval
            )
            scores.append(
                grade_case(
                    case,
                    plan,
                    records,
                    catalog,
                    latency_ms=latency,
                    week=settings.promo_week,
                    case_thresholds=case_th,
                )
            )
        all_runs.append(scores)

    first = all_runs[0]
    overall = aggregate(first)
    overall["pass_at_1_mean"] = round(
        sum(aggregate(s)["pass_rate"] for s in all_runs) / len(all_runs), 4
    )
    overall[f"pass^{runs}"] = round(
        sum(all(run[i].passed for run in all_runs) for i in range(len(cases))) / len(cases), 4
    )
    by_suite = {}
    for suite in [*SUITE_SIZES, "smoke"]:
        idx = [i for i, c in enumerate(cases) if c["suite"] == suite]
        if not idx:
            continue
        agg = aggregate([first[i] for i in idx])
        agg[f"pass^{runs}"] = round(
            sum(all(run[i].passed for run in all_runs) for i in idx) / len(idx), 4
        )
        by_suite[suite] = agg
    return {
        "overall": overall,
        "by_suite": by_suite,
        "cases": [s.to_dict() for s in first],
    }


def check_gate(result: dict[str, Any], gate: dict[str, Any]) -> list[str]:
    failures = []
    overall = result["overall"]
    for metric, bound in gate.get("min", {}).items():
        if (overall.get(metric) or 0) < bound:
            failures.append(f"{metric}={overall.get(metric)} < {bound}")
    for metric, bound in gate.get("max", {}).items():
        if (overall.get(metric) or 0) > bound:
            failures.append(f"{metric}={overall.get(metric)} > {bound}")
    return failures


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--suite", default="all")
    ap.add_argument("--agent", default="agent", choices=["agent", "fixed", "oracle", "null"])
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--retrieval", default="hybrid", choices=["hybrid", "dense", "sparse"])
    ap.add_argument("--concurrency", type=int, help="max concurrent shoppers")
    ap.add_argument("--tool-latency-ms", type=float, help="simulated per-call latency")
    ap.add_argument("--failure-rate", type=float, help="injected transient tool failure rate")
    ap.add_argument("--name", help="artifact name (default <agent>_<suite>)")
    ap.add_argument("--gate", action="store_true", help="fail if thresholds.yaml is not met")
    args = ap.parse_args(argv)

    overrides: dict[str, Any] = {}
    if args.concurrency:
        overrides["max_concurrency"] = args.concurrency
    if args.tool_latency_ms is not None:
        overrides["tool_latency_ms"] = args.tool_latency_ms
    if args.failure_rate is not None:
        overrides["tool_failure_rate"] = args.failure_rate
    settings = get_settings().model_copy(update=overrides)
    cases = load_suite(args.suite)

    t0 = time.perf_counter()
    result = asyncio.run(
        evaluate(cases, args.agent, settings, runs=args.runs, retrieval=args.retrieval)
    )
    model = settings.claude_model if settings.policy == "claude" else None
    result["config"] = {
        "suite": args.suite,
        "agent": args.agent,
        "policy": settings.policy if args.agent == "agent" else args.agent,
        "model": model if args.agent == "agent" else None,
        "runs": args.runs,
        "retrieval": args.retrieval,
        "max_concurrency": settings.max_concurrency,
        "max_tool_calls": settings.max_tool_calls,
        "tool_latency_ms": settings.tool_latency_ms,
        "tool_failure_rate": settings.tool_failure_rate,
        "wall_clock_s": round(time.perf_counter() - t0, 1),
    }
    name = args.name or f"{args.agent}_{args.suite}"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"{name}.json"
    out.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8", newline="\n")

    o = result["overall"]
    print(
        f"{name}: {o['cases']} cases, pass@1 {o['pass_rate']:.3f}, pass^{args.runs} "
        f"{o[f'pass^{args.runs}']:.3f} -> {out}"
    )
    print(json.dumps({k: v for k, v in o.items() if k != "failure_counts"}, indent=1))
    if args.gate:
        gate = load_thresholds()["gates"].get(args.suite, {})
        failures = check_gate(result, gate)
        if failures:
            print("GATE FAILED:\n  " + "\n  ".join(failures))
            return 1
        print("gate passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
