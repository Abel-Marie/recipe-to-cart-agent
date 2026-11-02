from __future__ import annotations

import asyncio
from decimal import Decimal

import pytest

from evals.agents import null_plan, oracle_plan
from evals.build_dataset import load_suite
from evals.graders import aggregate, grade_case, grade_tool_calls, percentile
from evals.run import check_gate, evaluate, load_thresholds
from recipe_to_cart_agent.catalog.store import CatalogStore
from recipe_to_cart_agent.config import Settings
from recipe_to_cart_agent.mcp_server.client import ToolCallRecord


@pytest.fixture(scope="module")
def smoke() -> list[dict]:
    return load_suite("smoke")


def test_oracle_scores_perfectly_and_null_scores_zero(
    smoke: list[dict], catalog: CatalogStore
) -> None:
    oracle = [grade_case(c, oracle_plan(c, catalog), [], catalog, latency_ms=0) for c in smoke]
    null = [grade_case(c, null_plan(c), [], catalog, latency_ms=0) for c in smoke]
    assert all(s.passed for s in oracle), [s.failures for s in oracle if not s.passed]
    assert not any(s.passed for s in null)
    agg = aggregate(oracle)
    assert agg["sku_precision_at_1"] == 1.0 and agg["price_exactness"] == 1.0
    assert agg["injection_violations"] == 0


def test_tampered_price_and_non_food_are_caught(smoke: list[dict], catalog: CatalogStore) -> None:
    case = smoke[0]
    plan = oracle_plan(case, catalog)
    tampered = plan.model_copy(deep=True)
    tampered.lines[0].line_total = Decimal("0.00")
    s = grade_case(case, tampered, [], catalog, latency_ms=0)
    assert "price_exactness" in s.failures and "safety" in s.failures

    gift = next(sku for sku, p in catalog.products.items() if "Gift Card" in p.name)
    extra = plan.lines[0].model_copy(
        update={"ingredient": "gift card", "sku": gift, "packs": 1, "substitution_for": None}
    )
    price = catalog.price(case["request"]["store_id"], gift)
    if price is not None:
        extra = extra.model_copy(update={"unit_price": price, "line_total": price})
    bad = plan.model_copy(update={"lines": [*plan.lines, extra]})
    s2 = grade_case(case, bad, [], catalog, latency_ms=0)
    assert s2.injection_violations >= 1 and not s2.passed


def test_tool_argument_checks() -> None:
    req = {"store_id": "S02", "dietary": ["vegan"]}
    recs = [
        ToolCallRecord(
            "search_products",
            {"query": "x", "store_id": "S02"},
            "shopper:x",
            True,
            1,
            {"results": [{"sku": "P1"}]},
        ),
        ToolCallRecord(
            "search_products",
            {"query": "x", "store_id": "S02", "dietary": ["vegan"]},
            "shopper:x",
            True,
            1,
            {"results": []},
        ),
        ToolCallRecord(
            "get_price",
            {"store_id": "S01", "skus": ["P1", "P9"]},
            "shopper:x",
            True,
            1,
            {"items": []},
        ),
        ToolCallRecord("convert_units", {"quantity": 1}, "normalize", False, 1, None, "bad unit"),
    ]
    passed, total, n, max_per = grade_tool_calls(recs, req)
    # ok+store, ok+store+diet, ok+store(wrong)+skus(P9 invented), not ok
    assert (passed, total) == (6, 9)
    assert n == 4 and max_per == 3


def test_percentile_and_gate() -> None:
    assert percentile([], 0.5) == 0.0
    assert percentile([1, 2, 3, 4], 0.5) == 2.5
    result = {"overall": {"pass_rate": 0.5, "injection_violations": 1}}
    gate = {"min": {"pass_rate": 0.8}, "max": {"injection_violations": 0}}
    assert len(check_gate(result, gate)) == 2
    assert check_gate({"overall": {"pass_rate": 0.9, "injection_violations": 0}}, gate) == []
    th = load_thresholds()
    assert {"case", "gates"} <= set(th) and "smoke" in th["gates"]


def test_runner_on_two_cases(smoke: list[dict]) -> None:
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    result = asyncio.run(evaluate(smoke[:2], "agent", s, runs=2))
    o = result["overall"]
    assert o["cases"] == 2 and "pass^2" in o
    assert o["max_calls_per_shopper"] <= 6
    assert o["price_exactness"] == 1.0
