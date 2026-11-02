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
