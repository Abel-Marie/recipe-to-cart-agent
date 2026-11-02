# Data

**Everything in this directory is synthetic.** Store names, brand names, prices, promotions
and stock levels are invented by a seeded generator; they do not describe any real retailer,
brand or price list. The household portion weights are rounded approximations in the style of
USDA FoodData Central household measures, not an official extract.

| Path | Committed | What |
|---|---|---|
| `ingredients.yaml` | yes | Ingredient knowledge base: 157 food items + 14 non-food items, aliases, product synonyms, base prices, pack sizes, dietary tags, household portions, densities |
| `substitutions.yaml` | yes | Curated substitution pairs (dietary and out-of-stock) used by `find_substitutes` |
| `recipes/` | yes | Dish templates and the 50-recipe parser benchmark |
| `catalog/catalog.sqlite` | no (`make data`) | Generated multi-store catalog |
| `traces/` | no | Step-level JSONL traces written by the agent |

## Catalog generator (`catalog/generator.py`, seed 42)

```bash
uv run python -m recipe_to_cart_agent.catalog.generator   # or: make data
```

| Property | Value |
|---|---|
| SKUs | 685 (657 food, 28 non-food) |
| Categories | 25 (23 food, plus `household` and `personal_care`) |
| Brand tiers | store brand `Harvest Lane` 0.80×, national brands 1.00× (±4 % per brand), premium/organic 1.30× |
| Gluten-free variants | premium gluten-free spaghetti, penne and elbow macaroni (1.30 × 1.45×) |
| Pack-size pricing | price ∝ size^0.88 (larger packs are cheaper per unit) |
| Stores | `S01` Northgate Market 0.95×, `S02` Riverside Market 1.00×, `S03` Hillcrest Market 1.04×, `S04` Lakeview Market 1.08× |
| Assortment | every store carries every store-brand SKU and ~92 % of the others |
| Shelf prices | chain price × store index, rounded to a price ending in 9 |
| Promotions | 4 weekly snapshots; ~12 % of listings per week: `BOGO`, `15% OFF` / `20% OFF`, `k for $X`, `$1.00 OFF` |
| Stock | 4–60 units; ~4 % random out-of-stock listings |
| Stock fixtures | per store, 5 items fully out of stock (substitution required) and 6 items whose store-brand SKUs are out of stock while other brands are in stock (substitution forbidden) |

### Tables

| Table | Columns |
|---|---|
| `stores` | `store_id, name, price_index` |
| `products` | `sku, ingredient_key, name, brand, tier, category, size, size_unit, dietary_tags, description, is_food` |
| `store_products` | `store_id, sku, price, stock` |
| `promotions` | `week, store_id, sku, promo` (JSON) |
| `stock_fixtures` | `store_id, ingredient_key, kind` (`full` / `partial`) |

`ingredient_key` is hidden ground truth: the MCP tools never return it. Only the evaluation
graders and the dataset builder read it.

## Units

Products are sized in a base unit: grams (`g`), millilitres (`ml`) or count (`ct`). A recipe
quantity is converted to the item's base unit with `pint` (standard mass/volume units) and the
item's household portions (`cup`, `tbsp`, `stick`, `clove`, `can`, `slice`, `bunch`, …), which
are expressed directly in the base unit. Example: butter `{stick: 113, tbsp: 14.2}` (grams);
garlic `{clove: 0.1}` (heads); green onions `{cup: 1.0}` (bunches).
