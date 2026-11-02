"""Read-only, in-memory view of the SQLite catalog.

Loaded once and shared; all lookups are dict hits so the MCP tools never block the event loop.
``ingredient_key`` is hidden ground truth: tools never expose it, graders use it.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

from recipe_to_cart_agent.config import get_settings
from recipe_to_cart_agent.schemas import Product, Promotion, Store


@dataclass
class CatalogStore:
    products: dict[str, Product]
    ingredient_key: dict[str, str]
    stores: dict[str, Store]
    prices: dict[tuple[str, str], Decimal]
    stock: dict[tuple[str, str], int]
    promos: dict[tuple[int, str, str], Promotion]
    fixtures: list[tuple[str, str, str]]
    by_key: dict[str, list[str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for sku, key in self.ingredient_key.items():
            self.by_key.setdefault(key, []).append(sku)

    @classmethod
    def load(cls, path: Path) -> CatalogStore:
        if not path.exists():
            raise FileNotFoundError(f"{path} not found - run `make data` first")
        con = sqlite3.connect(path)
        try:
            products: dict[str, Product] = {}
            keys: dict[str, str] = {}
            for row in con.execute(
                "SELECT sku, ingredient_key, name, brand, tier, category, size, size_unit, "
                "dietary_tags, description, is_food FROM products ORDER BY sku"
            ):
                sku, key, name, brand, tier, cat, size, unit, tags, desc, is_food = row
                products[sku] = Product(
                    sku=sku,
                    name=name,
                    brand=brand,
                    tier=tier,
                    category=cat,
                    size=size,
                    size_unit=unit,
                    dietary_tags=json.loads(tags),
                    description=desc,
                    is_food=bool(is_food),
                )
                keys[sku] = key
            stores = {
                sid: Store(store_id=sid, name=n, price_index=i)
                for sid, n, i in con.execute("SELECT store_id, name, price_index FROM stores")
            }
            prices: dict[tuple[str, str], Decimal] = {}
            stock: dict[tuple[str, str], int] = {}
            for sid, sku, price, qty in con.execute(
                "SELECT store_id, sku, price, stock FROM store_products"
            ):
                prices[(sid, sku)] = Decimal(price)
                stock[(sid, sku)] = int(qty)
            promos = {
                (int(w), sid, sku): Promotion.model_validate(json.loads(p))
                for w, sid, sku, p in con.execute(
                    "SELECT week, store_id, sku, promo FROM promotions"
                )
            }
            fixtures = list(
                con.execute("SELECT store_id, ingredient_key, kind FROM stock_fixtures")
            )
        finally:
            con.close()
        return cls(products, keys, stores, prices, stock, promos, fixtures)

    # -- lookups used by the MCP tools -------------------------------------------------
    def carried(self, store_id: str, sku: str) -> bool:
        return (store_id, sku) in self.prices

    def skus_in_store(self, store_id: str) -> set[str]:
        return {sku for (sid, sku) in self.prices if sid == store_id}

    def price(self, store_id: str, sku: str) -> Decimal | None:
        return self.prices.get((store_id, sku))

    def stock_of(self, store_id: str, sku: str) -> int:
        return self.stock.get((store_id, sku), 0)

    def promo(self, week: int, store_id: str, sku: str) -> Promotion | None:
        return self.promos.get((week, store_id, sku))

    # -- ground truth (graders / dataset builder only) -----------------------------------
    def skus_for_key(self, key: str) -> list[str]:
        return list(self.by_key.get(key, []))

    def fixture_keys(self, store_id: str, kind: str) -> list[str]:
        return [k for s, k, kd in self.fixtures if s == store_id and kd == kind]


@lru_cache(maxsize=4)
def load_catalog(path: str | None = None) -> CatalogStore:
    return CatalogStore.load(Path(path) if path else get_settings().catalog_db)
