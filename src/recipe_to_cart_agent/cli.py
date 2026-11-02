"""Command line: ``r2c plan --file recipe.txt --store S02 --servings 6``."""

from __future__ import annotations

import argparse
import asyncio
import sys
from decimal import Decimal
from pathlib import Path

from recipe_to_cart_agent.agent.graph import open_agent, run_plan
from recipe_to_cart_agent.config import DIETARY_TAGS, STORE_IDS, get_settings
from recipe_to_cart_agent.schemas import PlanRequest, ShoppingPlan
from recipe_to_cart_agent.telemetry import trace_record, write_trace


async def _plan(req: PlanRequest, trace: bool) -> ShoppingPlan:
    settings = get_settings()
    async with open_agent(settings) as deps:
        plan = await run_plan(req, deps)
        if trace:
            write_trace(trace_record(plan, req, deps.client.records, policy=deps.policy.name))
    return plan


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="r2c", description="Recipe to shopping cart")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="build a cart for a recipe")
    p.add_argument("--file", type=Path, help="recipe text file (default: stdin)")
    p.add_argument("--store", default=get_settings().default_store, choices=STORE_IDS)
    p.add_argument("--servings", type=int)
    p.add_argument("--budget", type=Decimal)
    p.add_argument("--diet", action="append", default=[], choices=DIETARY_TAGS)
    p.add_argument("--pantry", action="append", default=[])
    p.add_argument("--json", action="store_true", help="print the full plan as JSON")
    p.add_argument("--no-trace", action="store_true")
    args = ap.parse_args(argv)

    text = args.file.read_text(encoding="utf-8") if args.file else sys.stdin.read()
    req = PlanRequest(
        recipe_text=text,
        store_id=args.store,
        servings=args.servings,
        budget=args.budget,
        dietary=args.diet,
        pantry=args.pantry,
    )
    plan = asyncio.run(_plan(req, trace=not args.no_trace))
    print(plan.model_dump_json(indent=2) if args.json else plan.text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
