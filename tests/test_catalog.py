from __future__ import annotations

import sqlite3
from collections import Counter
from decimal import Decimal
from pathlib import Path

from recipe_to_cart_agent.catalog.generator import STORES, charm_price, generate, size_label
from recipe_to_cart_agent.catalog.kb import KnowledgeBase
from recipe_to_cart_agent.catalog.store import CatalogStore


def test_catalog_shape(catalog: CatalogStore) -> None:
    assert 500 <= len(catalog.products) <= 1000
    assert len({p.category for p in catalog.products.values()}) == 25
    assert set(catalog.stores) == set(STORES)
    tiers = Counter(p.tier for p in catalog.products.values())
    assert set(tiers) == {"store", "national", "premium"}
    promo_types = {p.type for p in catalog.promos.values()}
    assert promo_types == {"BOGO", "PCT_OFF", "MULTI_BUY", "AMOUNT_OFF"}
    tags = {t for p in catalog.products.values() for t in p.dietary_tags}
    assert tags == {"vegan", "vegetarian", "gluten_free", "dairy_free"}


def test_generator_is_deterministic(tmp_path: Path) -> None:
    a, b = tmp_path / "a.sqlite", tmp_path / "b.sqlite"
    generate(a, seed=42)
    generate(b, seed=42)
    q = "SELECT * FROM store_products ORDER BY store_id, sku"
    with sqlite3.connect(a) as ca, sqlite3.connect(b) as cb:
        assert ca.execute(q).fetchall() == cb.execute(q).fetchall()


def test_store_price_index_and_tiers(catalog: CatalogStore) -> None:
    # The same store-brand SKU must be cheaper at the low-index store than the high one.
    sku = next(s for s, p in catalog.products.items() if p.tier == "store")
    p1, p4 = catalog.price("S01", sku), catalog.price("S04", sku)
    assert p1 is not None and p4 is not None and p1 <= p4
    # Store brand carried everywhere.
    for s, p in catalog.products.items():
        if p.tier == "store":
            assert all(catalog.carried(sid, s) for sid in STORES)


def test_out_of_stock_fixtures(catalog: CatalogStore) -> None:
    for sid in STORES:
        full = catalog.fixture_keys(sid, "full")
        assert len(full) == 5
        for key in full:
            assert all(catalog.stock_of(sid, s) == 0 for s in catalog.skus_for_key(key))
        for key in catalog.fixture_keys(sid, "partial"):
            skus = catalog.skus_for_key(key)
            in_stock = [s for s in skus if catalog.stock_of(sid, s) > 0]
            assert in_stock, key
            for s in skus:
                if catalog.products[s].tier == "store":
                    assert catalog.stock_of(sid, s) == 0


def test_gluten_free_variants(catalog: CatalogStore) -> None:
    gf = [
        p
        for s, p in catalog.products.items()
        if catalog.ingredient_key[s] == "spaghetti" and "gluten_free" in p.dietary_tags
    ]
    assert gf and all(p.tier == "premium" for p in gf)


def test_helpers(kb: KnowledgeBase) -> None:
    assert charm_price(2.53) == Decimal("2.49")
    assert charm_price(0.05) == Decimal("0.29")
    assert size_label(454, "g", kb.get("ground_beef")) == "1 lb"
    assert size_label(411, "g", kb.get("diced_tomatoes")) == "14.5 oz"
    assert size_label(1893, "ml", kb.get("whole_milk")) == "half gallon"
    assert size_label(1, "ct", kb.get("cilantro")) == "1 bunch"
    assert size_label(12, "ct", kb.get("eggs")) == "12 ct"


def test_kb_matching(kb: KnowledgeBase) -> None:
    assert kb.match("scallions") == "green_onion"
    assert kb.match("unsalted butter, softened") == "butter"
    assert kb.match("peanut butter") == "peanut_butter"
    assert kb.match("Jalapeño peppers") == "jalapeno"
    assert kb.match("garbanzo beans") == "chickpeas"
    assert kb.match("unicorn tears") is None
