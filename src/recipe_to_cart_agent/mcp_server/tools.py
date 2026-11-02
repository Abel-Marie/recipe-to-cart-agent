"""Implementations of the six grocery-store tools, independent of the MCP transport.

Outputs are Pydantic models so the MCP SDK publishes output schemas and returns structured
content. The hidden ``ingredient_key`` ground truth never appears in any output.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Literal

from mcp.server.mcpserver.exceptions import ToolError as MCPToolError
from pydantic import Field

from recipe_to_cart_agent.catalog.kb import KnowledgeBase, load_kb
from recipe_to_cart_agent.catalog.search import HybridIndex, Mode
from recipe_to_cart_agent.catalog.store import CatalogStore, load_catalog
from recipe_to_cart_agent.catalog.substitutions import SubstitutionTable, load_substitutions
from recipe_to_cart_agent.config import DIETARY_TAGS, get_settings
from recipe_to_cart_agent.schemas import DietaryTag, Product, Promotion, Strict
from recipe_to_cart_agent.units import ConversionError, convert

MAX_SEARCH_LIMIT = 25
MAX_BATCH = 25
SubReason = Literal["out_of_stock", "dietary", "budget"]


class ToolInputError(MCPToolError, ValueError):
    """An anticipated tool failure (bad argument, unknown SKU): the MCP client receives
    ``is_error=True`` with this message, and the server does not log it as a crash."""


# --------------------------------------------------------------------------- output models


class ProductSummary(Strict):
    sku: str
    name: str
    brand: str
    tier: str
    category: str
    size: float
    size_unit: str
    dietary_tags: list[DietaryTag]
    score: float


class SearchResult(Strict):
    query: str
    store_id: str
    dietary: list[DietaryTag]
    results: list[ProductSummary]


class ProductDetail(Product):
    carried_in: list[str]


class InventoryItem(Strict):
    sku: str
    carried: bool
    in_stock: bool
    quantity: int


class InventoryResult(Strict):
    store_id: str
    items: list[InventoryItem]


class PriceItem(Strict):
    sku: str
    carried: bool
    unit_price: Decimal | None
    promo: Promotion | None


class PriceResult(Strict):
    store_id: str
    week: int
    items: list[PriceItem]


class Substitute(Strict):
    name: str
    ratio: float = Field(description="substitute base qty per 1 base unit of the original")
    unit: str
    dietary_tags: list[DietaryTag]
    note: str


class SubstitutesResult(Strict):
    ingredient: str
    matched_ingredient: str | None
    original_unit: str | None
    reason: SubReason
    substitutes: list[Substitute]


class ConversionResult(Strict):
    quantity: float
    unit: str
    from_quantity: float
    from_unit: str | None
    ingredient: str | None
    matched_ingredient: str | None
    matched_name: str | None = None
    method: str


# --------------------------------------------------------------------------- tools


_INDEXES: dict[int, HybridIndex] = {}


def cached_index(catalog: CatalogStore) -> HybridIndex:
    """One index per loaded catalog per process (building it takes ~1 s)."""
    if id(catalog) not in _INDEXES:
        _INDEXES[id(catalog)] = HybridIndex(catalog.products.values())
    return _INDEXES[id(catalog)]


class GroceryTools:
    def __init__(
        self,
        catalog: CatalogStore | None = None,
        kb: KnowledgeBase | None = None,
        substitutions: SubstitutionTable | None = None,
        index: HybridIndex | None = None,
        *,
        week: int | None = None,
        retrieval_mode: Mode = "hybrid",
    ):
        self.catalog = catalog or load_catalog()
        self.kb = kb or load_kb()
        self.subs = substitutions or load_substitutions()
        self.index = index or cached_index(self.catalog)
        self.week = week or get_settings().promo_week
        self.retrieval_mode: Mode = retrieval_mode
        self._store_skus: dict[str, set[str]] = {}

    def _store(self, store_id: str) -> str:
        if store_id not in self.catalog.stores:
            raise ToolInputError(
                f"unknown store_id '{store_id}'; valid: {sorted(self.catalog.stores)}"
            )
        return store_id

    @staticmethod
    def _dietary(dietary: list[str] | None) -> list[DietaryTag]:
        out: list[DietaryTag] = []
        for t in dietary or []:
            if t not in DIETARY_TAGS:
                raise ToolInputError(f"unknown dietary tag '{t}'; valid: {list(DIETARY_TAGS)}")
            out.append(t)  # type: ignore[arg-type]
        return out

    @staticmethod
    def _skus(skus: list[str]) -> list[str]:
        if not skus:
            raise ToolInputError("skus must be a non-empty list")
        if len(skus) > MAX_BATCH:
            raise ToolInputError(f"at most {MAX_BATCH} skus per call")
        return list(dict.fromkeys(skus))

    def search_products(
        self,
        query: str,
        store_id: str,
        dietary: list[str] | None = None,
        category: str | None = None,
        limit: int = 10,
    ) -> SearchResult:
        store_id = self._store(store_id)
        tags = self._dietary(dietary)
        if not query.strip():
            raise ToolInputError("query must not be empty")
        limit = max(1, min(limit, MAX_SEARCH_LIMIT))
        allowed = self._store_skus.setdefault(store_id, self.catalog.skus_in_store(store_id))
        hits = self.index.search(
            query,
            k=limit,
            mode=self.retrieval_mode,
            allowed_skus=allowed,
            category=category,
            dietary=tags,
        )
        results = []
        for h in hits:
            p = self.catalog.products[h.sku]
            results.append(
                ProductSummary(
                    sku=p.sku,
                    name=p.name,
                    brand=p.brand,
                    tier=p.tier,
                    category=p.category,
                    size=p.size,
                    size_unit=p.size_unit,
                    dietary_tags=p.dietary_tags,
                    score=round(h.score, 6),
                )
            )
        return SearchResult(query=query, store_id=store_id, dietary=tags, results=results)

    def get_product(self, sku: str) -> ProductDetail:
        p = self.catalog.products.get(sku)
        if p is None:
            raise ToolInputError(f"unknown sku '{sku}'")
        carried = [s for s in sorted(self.catalog.stores) if self.catalog.carried(s, sku)]
        return ProductDetail(**p.model_dump(), carried_in=carried)

    def check_inventory(self, store_id: str, skus: list[str]) -> InventoryResult:
        store_id = self._store(store_id)
        items = []
        for sku in self._skus(skus):
            carried = self.catalog.carried(store_id, sku)
            qty = self.catalog.stock_of(store_id, sku) if carried else 0
            items.append(InventoryItem(sku=sku, carried=carried, in_stock=qty > 0, quantity=qty))
        return InventoryResult(store_id=store_id, items=items)

    def get_price(self, store_id: str, skus: list[str]) -> PriceResult:
        store_id = self._store(store_id)
        items = []
        for sku in self._skus(skus):
            price = self.catalog.price(store_id, sku)
            promo = self.catalog.promo(self.week, store_id, sku) if price is not None else None
            items.append(
                PriceItem(sku=sku, carried=price is not None, unit_price=price, promo=promo)
            )
        return PriceResult(store_id=store_id, week=self.week, items=items)

    def find_substitutes(
        self,
        ingredient: str,
        reason: SubReason = "out_of_stock",
        dietary: list[str] | None = None,
    ) -> SubstitutesResult:
        tags = self._dietary(dietary)
        key = self.kb.match(ingredient)
        subs: list[Substitute] = []
        if key is not None:
            for pair in self.subs.for_key(key, list(tags)):
                info = self.kb.get(pair.substitute)
                subs.append(
                    Substitute(
                        name=info.name,
                        ratio=pair.ratio,
                        unit=info.unit,
                        dietary_tags=list(info.tags),  # type: ignore[arg-type]
                        note=pair.note,
                    )
                )
        return SubstitutesResult(
            ingredient=ingredient,
            matched_ingredient=key,
            original_unit=self.kb.get(key).unit if key else None,
            reason=reason,
            substitutes=subs,
        )

    def convert_units(
        self,
        quantity: float,
        from_unit: str | None = None,
        ingredient: str | None = None,
        to_unit: str | None = None,
    ) -> ConversionResult:
        key = self.kb.match(ingredient) if ingredient else None
        info = self.kb.get(key) if key else None
        try:
            conv = convert(quantity, from_unit, info, to_unit)
        except ConversionError as exc:
            raise ToolInputError(str(exc)) from exc
        return ConversionResult(
            quantity=conv.quantity,
            unit=conv.unit,
            from_quantity=quantity,
            from_unit=from_unit,
            ingredient=ingredient,
            matched_ingredient=key,
            matched_name=info.name if info else None,
            method=conv.method,
        )
