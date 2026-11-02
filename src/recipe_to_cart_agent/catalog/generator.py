"""Seeded synthetic multi-store grocery catalog → SQLite.

Everything here is synthetic: store names, brand names, prices, promotions and stock levels are
invented. ``python -m recipe_to_cart_agent.catalog.generator`` writes
``data/catalog/catalog.sqlite``; the same seed always produces the same file contents.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sqlite3
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from recipe_to_cart_agent.catalog.kb import IngredientInfo, KnowledgeBase, load_kb
from recipe_to_cart_agent.config import get_settings

STORES: dict[str, tuple[str, float]] = {
    "S01": ("Northgate Market", 0.95),
    "S02": ("Riverside Market", 1.00),
    "S03": ("Hillcrest Market", 1.04),
    "S04": ("Lakeview Market", 1.08),
}
STORE_BRAND = "Harvest Lane"
NATIONAL_BRANDS = (
    "Kestrel Kitchen",
    "Thistledown",
    "Copperpot",
    "Lindenfield",
    "Sunwick Farms",
    "Brambleton",
    "Quillmeadow",
    "Fernhollow",
    "Orchard Wren",
    "Pinecrest Pantry",
)
PREMIUM_BRANDS = ("Wildacre Organic", "Verdant Root")
NONFOOD_BRANDS = ("Brightwell", "Clearbrook")
TIER_MULT = {"store": 0.80, "national": 1.00, "premium": 1.30}
GF_VARIANT_MULT = 1.45  # gluten-free pasta costs more than regular premium pasta
PACK_EXPONENT = 0.88  # bigger packs are cheaper per unit
CARRY_PROB = 0.92  # share of non-store-brand SKUs a store carries
RANDOM_OOS_PROB = 0.04
PROMO_PROB = 0.12
N_WEEKS = 4
# Items eligible for whole-item out-of-stock fixtures (all have substitutes in the KB).
OOS_CANDIDATES = (
    "butter",
    "heavy_cream",
    "whole_milk",
    "cilantro",
    "green_onion",
    "shrimp",
    "chicken_broth",
    "sour_cream",
    "cheddar",
    "basil",
    "greek_yogurt",
    "panko",
    "lime",
    "feta",
    "mozzarella",
    "quinoa",
    "walnuts",
    "parsley",
    "buttermilk",
    "cannellini_beans",
)
N_FULL_OOS = 5
N_PARTIAL_OOS = 6

CENT = Decimal("0.01")


@dataclass
class GenProduct:
    sku: str
    key: str
    name: str
    brand: str
    tier: str
    category: str
    size: float
    size_unit: str
    tags: list[str]
    description: str
    is_food: bool
    base_price: float  # chain-level price before store index


def size_label(size: float, unit: str, item: IngredientInfo) -> str:
    if unit == "g":
        lb = size / 453.6
        if size >= 454 and abs(lb - round(lb)) < 0.02:
            return f"{round(lb)} lb"
        oz = round(size / 28.35, 1)
        return f"{oz:g} oz"
    if unit == "ml":
        if abs(size - 3785) < 5:
            return "1 gal"
        if abs(size - 1893) < 5:
            return "half gallon"
        floz = round(size / 29.57, 1)
        return f"{floz:g} fl oz"
    n = int(size)
    if n == 1 and "bunch" in item.portions:
        return "1 bunch"
    if n == 1:
        return "each"
    return f"{n} ct"


def charm_price(x: float) -> Decimal:
    """Round to a shelf price ending in 9 (e.g. 2.49), never below 0.29."""
    p = Decimal(str(round(x, 1))) - CENT
    return max(p, Decimal("0.29")).quantize(CENT, rounding=ROUND_HALF_UP)


def build_products(kb: KnowledgeBase, rng: random.Random) -> list[GenProduct]:
    products: list[GenProduct] = []
    counter = 0

    def add(item: IngredientInfo, brand: str, tier: str, size: float, mult: float, **kw) -> None:
        nonlocal counter
        counter += 1
        size0 = item.packs[0]
        base = item.price * (size / size0) ** PACK_EXPONENT * mult
        label = size_label(size, item.unit, item)
        display = kw.get("display", item.name)
        name = f"{brand} {display}, {label}"
        desc_bits = [item.category.replace("_", " ")]
        if item.synonyms and rng.random() < 0.5:
            desc_bits.insert(0, item.synonyms[0])
        tags = list(kw.get("tags", item.tags))
        products.append(
            GenProduct(
                sku=f"P{counter:05d}",
                key=item.key,
                name=name,
                brand=brand,
                tier=tier,
                category=item.category,
                size=size,
                size_unit=item.unit,
                tags=tags,
                description="; ".join(desc_bits),
                is_food=item.is_food,
                base_price=base,
            )
        )

    for key in sorted(kb.items):
        item = kb.items[key]
        if not item.is_food:
            add(item, STORE_BRAND, "store", item.packs[0], TIER_MULT["store"])
            add(item, rng.choice(NONFOOD_BRANDS), "national", item.packs[0], 1.0)
            continue
        for size in item.packs:
            add(item, STORE_BRAND, "store", size, TIER_MULT["store"])
        brands = rng.sample(NATIONAL_BRANDS, 2)
        factor = rng.choice((0.96, 1.0, 1.04))
        for size in item.packs:
            add(item, brands[0], "national", size, TIER_MULT["national"] * factor)
        if rng.random() < 0.45:
            add(item, brands[1], "national", item.packs[0], TIER_MULT["national"] * 1.04)
        if rng.random() < 0.7:
            add(item, rng.choice(PREMIUM_BRANDS), "premium", item.packs[0], TIER_MULT["premium"])
        if item.gf_variant:
            tags = [*item.tags, "gluten_free"]
            add(
                item,
                PREMIUM_BRANDS[0],
                "premium",
                item.packs[0],
                TIER_MULT["premium"] * GF_VARIANT_MULT,
                display=f"Gluten-Free {item.name}",
                tags=tags,
            )
    return products


def make_promo(price: Decimal, rng: random.Random) -> dict:
    kind = rng.choices(("BOGO", "PCT_OFF", "MULTI_BUY", "AMOUNT_OFF"), (0.2, 0.35, 0.25, 0.2))[0]
    if kind == "AMOUNT_OFF" and price < Decimal("3.00"):
        kind = "PCT_OFF"
    if kind == "BOGO":
        return {"type": "BOGO", "label": "Buy 1 Get 1 Free"}
    if kind == "PCT_OFF":
        pct = rng.choice((15, 20))
        return {"type": "PCT_OFF", "label": f"{pct}% OFF", "pct": pct}
    if kind == "AMOUNT_OFF":
        return {"type": "AMOUNT_OFF", "label": "$1.00 OFF", "amount": "1.00"}
    k = 3 if price < Decimal("1.50") else 2
    raw = float(price) * k * 0.82
    bundle = Decimal(str(math.floor(raw * 2) / 2)).quantize(CENT)  # round down to $0.50
    bundle = max(bundle, Decimal("1.00"))
    return {
        "type": "MULTI_BUY",
        "label": f"{k} for ${bundle}",
        "bundle_qty": k,
        "bundle_price": str(bundle),
    }


SCHEMA = """
CREATE TABLE stores (store_id TEXT PRIMARY KEY, name TEXT, price_index REAL);
CREATE TABLE products (
    sku TEXT PRIMARY KEY, ingredient_key TEXT, name TEXT, brand TEXT, tier TEXT,
    category TEXT, size REAL, size_unit TEXT, dietary_tags TEXT, description TEXT,
    is_food INTEGER
);
CREATE TABLE store_products (
    store_id TEXT, sku TEXT, price TEXT, stock INTEGER, PRIMARY KEY (store_id, sku)
);
CREATE TABLE promotions (
    week INTEGER, store_id TEXT, sku TEXT, promo TEXT, PRIMARY KEY (week, store_id, sku)
);
CREATE TABLE stock_fixtures (store_id TEXT, ingredient_key TEXT, kind TEXT);
CREATE TABLE meta (k TEXT PRIMARY KEY, v TEXT);
"""


def generate(out_path: Path, *, seed: int = 42, kb: KnowledgeBase | None = None) -> dict:
    kb = kb or load_kb()
    rng = random.Random(seed)
    products = build_products(kb, rng)

    full_oos: dict[str, list[str]] = {}
    partial_oos: dict[str, list[str]] = {}
    for sid in STORES:
        full_oos[sid] = sorted(rng.sample(OOS_CANDIDATES, N_FULL_OOS))
        pool = [k for k in kb.food_keys if k not in full_oos[sid]]
        partial_oos[sid] = sorted(rng.sample(pool, N_PARTIAL_OOS))

    by_key: dict[str, list[GenProduct]] = {}
    for p in products:
        by_key.setdefault(p.key, []).append(p)

    store_rows: list[list] = []
    for sid, (_, index) in STORES.items():
        for p in products:
            carried = p.tier == "store" or rng.random() < CARRY_PROB
            if not carried:
                continue
            price = charm_price(p.base_price * index)
            stock = rng.randint(4, 60)
            if rng.random() < RANDOM_OOS_PROB:
                stock = 0
            if p.key in full_oos[sid]:
                stock = 0
            store_rows.append([sid, p.sku, price, stock])
        # Partial fixtures: the cheapest-per-unit option (store brand) is out, others in stock.
        carried_skus = {r[1]: r for r in store_rows if r[0] == sid}
        for key in partial_oos[sid]:
            for p in by_key[key]:
                row = carried_skus.get(p.sku)
                if row is None:
                    continue
                row[3] = 0 if p.tier == "store" else max(row[3], 6)

    promo_rows: list[tuple] = []
    for week in range(1, N_WEEKS + 1):
        for sid, sku, price, _stock in store_rows:
            if rng.random() < PROMO_PROB:
                promo_rows.append((week, sid, sku, json.dumps(make_promo(price, rng))))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()
    con = sqlite3.connect(out_path)
    try:
        con.executescript(SCHEMA)
        con.executemany(
            "INSERT INTO stores VALUES (?,?,?)", [(k, n, i) for k, (n, i) in STORES.items()]
        )
        con.executemany(
            "INSERT INTO products VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            [
                (
                    p.sku,
                    p.key,
                    p.name,
                    p.brand,
                    p.tier,
                    p.category,
                    p.size,
                    p.size_unit,
                    json.dumps(p.tags),
                    p.description,
                    int(p.is_food),
                )
                for p in products
            ],
        )
        con.executemany(
            "INSERT INTO store_products VALUES (?,?,?,?)",
            [(s, sku, str(price), stock) for s, sku, price, stock in store_rows],
        )
        con.executemany("INSERT INTO promotions VALUES (?,?,?,?)", promo_rows)
        fixtures = [(s, k, "full") for s, ks in full_oos.items() for k in ks]
        fixtures += [(s, k, "partial") for s, ks in partial_oos.items() for k in ks]
        con.executemany("INSERT INTO stock_fixtures VALUES (?,?,?)", fixtures)
        con.executemany("INSERT INTO meta VALUES (?,?)", [("seed", str(seed))])
        con.commit()
    finally:
        con.close()

    categories = {p.category for p in products}
    return {
        "path": str(out_path),
        "products": len(products),
        "food_products": sum(p.is_food for p in products),
        "categories": len(categories),
        "store_listings": len(store_rows),
        "out_of_stock_listings": sum(1 for r in store_rows if r[3] == 0),
        "promotions": len(promo_rows),
    }


def main(argv: list[str] | None = None) -> None:
    s = get_settings()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=s.seed)
    ap.add_argument("--out", type=Path, default=s.catalog_db)
    args = ap.parse_args(argv)
    summary = generate(args.out, seed=args.seed)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
