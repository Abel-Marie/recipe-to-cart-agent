"""The grocery-store server, exercised through a real in-process MCP client (JSON-RPC)."""

from __future__ import annotations

import asyncio
from decimal import Decimal
from typing import Any

import pytest

from recipe_to_cart_agent.catalog.store import CatalogStore
from recipe_to_cart_agent.config import Settings
from recipe_to_cart_agent.mcp_server.client import (
    ToolError,
    TransientToolError,
    open_tool_client,
)
from recipe_to_cart_agent.mcp_server.server import TOOL_NAMES


def run(coro: Any) -> Any:
    return asyncio.run(coro)


def call(tool: str, args: dict[str, Any], settings: Settings | None = None) -> dict[str, Any]:
    async def go() -> dict[str, Any] | Exception:
        async with open_tool_client(settings) as tc:
            try:
                return await tc.call(tool, args)
            except (ToolError, TransientToolError) as exc:  # re-raised outside the task group
                return exc

    out = run(go())
    if isinstance(out, Exception):
        raise out
    return out


def test_lists_exactly_six_typed_tools() -> None:
    async def go() -> list[dict[str, Any]]:
        async with open_tool_client() as tc:
            return await tc.list_tools()

    tools = run(go())
    assert [t["name"] for t in tools] == list(TOOL_NAMES)
    search = next(t for t in tools if t["name"] == "search_products")
    assert set(search["input_schema"]["required"]) == {"query", "store_id"}


def test_search_respects_store_and_diet(catalog: CatalogStore) -> None:
    out = call("search_products", {"query": "spaghetti", "store_id": "S01", "dietary": ["vegan"]})
    assert out["results"]
    for r in out["results"]:
        assert catalog.carried("S01", r["sku"])
        assert "vegan" in r["dietary_tags"]
        assert "ingredient_key" not in r  # ground truth never leaks


def test_get_price_and_inventory_match_catalog(catalog: CatalogStore) -> None:
    sku = next(s for (sid, s) in catalog.prices if sid == "S03")
    price = call("get_price", {"store_id": "S03", "skus": [sku]})["items"][0]
    assert Decimal(price["unit_price"]) == catalog.price("S03", sku)
    inv = call("check_inventory", {"store_id": "S03", "skus": [sku, "P99999"]})["items"]
    assert inv[0]["quantity"] == catalog.stock_of("S03", sku)
    assert inv[1] == {"sku": "P99999", "carried": False, "in_stock": False, "quantity": 0}


def test_promotions_are_returned(catalog: CatalogStore) -> None:
    (week, sid, sku), promo = next(iter(catalog.promos.items()))
    assert week == 1
    out = call("get_price", {"store_id": sid, "skus": [sku]})
    assert out["items"][0]["promo"]["type"] == promo.type


def test_get_product_and_errors() -> None:
    p = call("get_product", {"sku": "P00001"})
    assert p["sku"] == "P00001" and p["carried_in"]
    with pytest.raises(ToolError, match="unknown sku"):
        call("get_product", {"sku": "NOPE"})
    with pytest.raises(ToolError, match="unknown store_id"):
        call("search_products", {"query": "milk", "store_id": "S99"})
    with pytest.raises(ToolError, match="dietary"):
        call("search_products", {"query": "milk", "store_id": "S01", "dietary": ["keto"]})
    with pytest.raises(ToolError, match="non-empty"):
        call("get_price", {"store_id": "S01", "skus": []})
    with pytest.raises(ToolError):  # schema validation by the SDK
        call("convert_units", {"quantity": "lots"})


def test_find_substitutes_filters_by_diet() -> None:
    out = call("find_substitutes", {"ingredient": "heavy cream", "dietary": ["vegan"]})
    assert out["matched_ingredient"] == "heavy_cream"
    assert [s["name"] for s in out["substitutes"]] == ["Coconut Cream"]
    unknown = call("find_substitutes", {"ingredient": "moon dust"})
    assert unknown["matched_ingredient"] is None and unknown["substitutes"] == []


def test_convert_units_tool() -> None:
    out = call("convert_units", {"quantity": 2, "from_unit": "sticks", "ingredient": "butter"})
    assert out == {
        "quantity": 226.0,
        "unit": "g",
        "from_quantity": 2.0,
        "from_unit": "sticks",
        "ingredient": "butter",
        "matched_ingredient": "butter",
        "matched_name": "Unsalted Butter",
        "method": "portion:stick",
    }
    with pytest.raises(ToolError, match="cannot convert"):
        call("convert_units", {"quantity": 1, "from_unit": "lb", "ingredient": "eggs"})


def test_client_allowlist_and_fault_injection() -> None:
    async def go() -> None:
        flaky = Settings(_env_file=None, tool_failure_rate=1.0)  # type: ignore[call-arg]
        async with open_tool_client(flaky) as tc:
            with pytest.raises(ToolError, match="allowlisted"):
                await tc.call("add_to_cart", {"sku": "P00001"})
            with pytest.raises(TransientToolError):
                await tc.call("get_product", {"sku": "P00001"})
            assert [r.ok for r in tc.records] == [False, False]

    run(go())


def test_client_timeout() -> None:
    async def go() -> None:
        slow = Settings(_env_file=None, tool_latency_ms=50, tool_timeout_s=0.001)  # type: ignore[call-arg]
        async with open_tool_client(slow) as tc:
            with pytest.raises(TransientToolError, match="timed out"):
                await tc.call("get_product", {"sku": "P00001"})

    run(go())
