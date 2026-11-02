from __future__ import annotations

import pytest

from recipe_to_cart_agent.catalog.kb import KnowledgeBase
from recipe_to_cart_agent.catalog.retrieval_eval import build_queries, evaluate
from recipe_to_cart_agent.catalog.search import BM25, HybridIndex
from recipe_to_cart_agent.catalog.store import CatalogStore


@pytest.fixture(scope="module")
def index(catalog: CatalogStore) -> HybridIndex:
    return HybridIndex(catalog.products.values())


def test_bm25_prefers_exact_terms() -> None:
    bm = BM25([["diced", "tomato"], ["tomato", "paste"], ["butter"]])
    s = bm.scores(["tomato", "paste"])
    assert s.argmax() == 1 and s[2] == 0


@pytest.mark.parametrize("mode", ["dense", "sparse", "hybrid"])
def test_modes_find_obvious_item(index: HybridIndex, catalog: CatalogStore, mode: str) -> None:
    hits = index.search("diced tomatoes", k=5, mode=mode)  # type: ignore[arg-type]
    assert hits
    assert catalog.ingredient_key[hits[0].sku] == "diced_tomatoes"


def test_filters(index: HybridIndex, catalog: CatalogStore) -> None:
    allowed = catalog.skus_in_store("S03")
    hits = index.search("spaghetti", allowed_skus=allowed, dietary=["gluten_free"])
    assert hits
    for h in hits:
        assert h.sku in allowed
        assert "gluten_free" in catalog.products[h.sku].dietary_tags
    dairy = index.search("cheese", category="cheese")
    assert dairy and all(catalog.products[h.sku].category == "cheese" for h in dairy)
    assert index.search("anything", category="no-such-category") == []


def test_dense_handles_morphology(index: HybridIndex, catalog: CatalogStore) -> None:
    hits = index.search("jalapenos", k=3, mode="dense")
    assert catalog.ingredient_key[hits[0].sku] == "jalapeno"


def test_retrieval_benchmark_floor(
    index: HybridIndex, catalog: CatalogStore, kb: KnowledgeBase
) -> None:
    queries = build_queries(kb)
    assert len(queries) == 100
    m = evaluate(index, catalog, queries)
    assert m["hybrid"]["recall@10"] >= 0.9
    assert m["hybrid"]["recall@10"] >= m["sparse"]["recall@10"]
