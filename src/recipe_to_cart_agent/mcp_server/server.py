"""The ``grocery-store`` MCP server: six typed tools (ADR 0001).

Built on the official ``mcp`` SDK. In SDK 2.x the high-level server formerly called ``FastMCP``
is ``mcp.server.mcpserver.MCPServer`` with the same decorator API.

Run over stdio for external MCP clients::

    uv run python -m recipe_to_cart_agent.mcp_server.server
"""

from __future__ import annotations

import logging
from typing import Literal

from mcp.server.mcpserver import MCPServer

from recipe_to_cart_agent.mcp_server.tools import (
    ConversionResult,
    GroceryTools,
    InventoryResult,
    PriceResult,
    ProductDetail,
    SearchResult,
    SubstitutesResult,
)

SERVER_NAME = "grocery-store"
TOOL_NAMES = (
    "search_products",
    "get_product",
    "check_inventory",
    "get_price",
    "find_substitutes",
    "convert_units",
)

INSTRUCTIONS = (
    "Grocery catalog for stores S01-S04. Prices are per pack in USD for the current promo week; "
    "line totals must be computed by the caller's pricing engine. Dietary tags: vegan, "
    "vegetarian, gluten_free, dairy_free."
)


def build_server(tools: GroceryTools | None = None) -> MCPServer:
    t = tools or GroceryTools()
    server = MCPServer(SERVER_NAME, instructions=INSTRUCTIONS, log_level="ERROR")

    @server.tool()
    async def search_products(
        query: str,
        store_id: str,
        dietary: list[str] | None = None,
        category: str | None = None,
        limit: int = 10,
    ) -> SearchResult:
        """Hybrid (dense + BM25, RRF) product search restricted to one store's assortment.

        `dietary` keeps only products carrying every listed tag; `category` filters by catalog
        category (e.g. "dairy", "pasta_grains").
        """
        return t.search_products(query, store_id, dietary, category, limit)

    @server.tool()
    async def get_product(sku: str) -> ProductDetail:
        """Full catalog record for one SKU, including which stores carry it."""
        return t.get_product(sku)

    @server.tool()
    async def check_inventory(store_id: str, skus: list[str]) -> InventoryResult:
        """Stock on hand for up to 25 SKUs at one store."""
        return t.check_inventory(store_id, skus)

    @server.tool()
    async def get_price(store_id: str, skus: list[str]) -> PriceResult:
        """Shelf price per pack and this week's promotion (if any) for up to 25 SKUs."""
        return t.get_price(store_id, skus)

    @server.tool()
    async def find_substitutes(
        ingredient: str,
        reason: Literal["out_of_stock", "dietary", "budget"] = "out_of_stock",
        dietary: list[str] | None = None,
    ) -> SubstitutesResult:
        """Curated substitutes for an ingredient, in preference order, filtered by diet.

        `ratio` converts the original's base quantity into the substitute's base unit.
        """
        return t.find_substitutes(ingredient, reason, dietary)

    @server.tool()
    async def convert_units(
        quantity: float,
        from_unit: str | None = None,
        ingredient: str | None = None,
        to_unit: str | None = None,
    ) -> ConversionResult:
        """Convert a recipe quantity to the item's selling unit (g, ml or ct) or to `to_unit`.

        Uses pint for standard units and household portion weights (cup, tbsp, stick, clove,
        can, ...) for the named ingredient.
        """
        return t.convert_units(quantity, from_unit, ingredient, to_unit)

    return server


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    build_server().run("stdio")


if __name__ == "__main__":
    main()
