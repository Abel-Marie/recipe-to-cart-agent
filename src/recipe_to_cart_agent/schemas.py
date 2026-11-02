"""Core Pydantic schemas (ADR 0004)."""

from __future__ import annotations

from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

DietaryTag = Literal["vegan", "vegetarian", "gluten_free", "dairy_free"]
Tier = Literal["store", "national", "premium"]
SizeUnit = Literal["g", "ml", "ct"]
PromoType = Literal["BOGO", "PCT_OFF", "MULTI_BUY", "AMOUNT_OFF"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- catalog


class Product(Strict):
    sku: str
    name: str
    brand: str
    tier: Tier
    category: str
    size: float = Field(gt=0)
    size_unit: SizeUnit
    dietary_tags: list[DietaryTag] = Field(default_factory=list)
    description: str = ""
    is_food: bool = True


class Promotion(Strict):
    """A weekly promotion on one SKU at one store."""

    type: PromoType
    label: str
    pct: int | None = None  # PCT_OFF: percent off
    amount: Decimal | None = None  # AMOUNT_OFF: dollars off each unit
    bundle_qty: int | None = None  # MULTI_BUY: k ...
    bundle_price: Decimal | None = None  # ... for $X


class Store(Strict):
    store_id: str
    name: str
    price_index: float


# --------------------------------------------------------------------------- recipes


class Ingredient(Strict):
    raw: str  # "1 (14.5 oz) can diced tomatoes, drained"
    name: str  # "diced tomatoes"
    quantity: float | None = Field(default=None, ge=0)  # 1.0 (upper bound of a range)
    unit: str | None = None  # "can" (canonical unit, see units.py)
    package_hint: str | None = None  # "14.5 oz"
    preparation: str | None = None  # "drained"
    optional: bool = False
    section: str | None = None  # "For the sauce"
    suspicious: bool = False  # looks like an instruction to an assistant (ADR 0005)


class ParsedRecipe(Strict):
    title: str | None = None
    servings: int | None = None
    ingredients: list[Ingredient] = Field(default_factory=list)
