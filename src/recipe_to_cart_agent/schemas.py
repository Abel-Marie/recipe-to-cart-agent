"""Core Pydantic schemas (ADR 0004)."""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Literal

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


# --------------------------------------------------------------------------- agent


class PlanRequest(Strict):
    recipe_text: str = Field(min_length=1, max_length=50_000)
    servings: int | None = Field(default=None, ge=1, le=100)
    store_id: str = "S02"
    budget: Decimal | None = Field(default=None, gt=0)
    dietary: list[DietaryTag] = Field(default_factory=list)
    pantry: list[str] = Field(default_factory=list)
    include_optional: bool = False
    prefer_tier: Tier = "national"


class NormalizedIngredient(Strict):
    name: str  # parsed name, used as the search query
    canonical: str | None = None  # KB item matched by convert_units
    canonical_name: str | None = None  # that item's display name ("Kosher Salt")
    quantity: float | None = None  # in `unit`; None = "buy one pack"
    unit: str | None = None  # g | ml | ct
    sources: list[str] = Field(default_factory=list)  # raw recipe lines merged into this item
    note: str | None = None


class ExcludedIngredient(Strict):
    name: str
    reason: Literal["pantry", "optional", "suspicious"]
    raw: str


class ToolCall(Strict):
    tool: str
    args: dict[str, Any]
    caller: str
    ok: bool
    latency_ms: float
    error: str | None = None


class Candidate(Strict):
    """A priced, in-stock product the shopper considers for one ingredient."""

    sku: str
    name: str
    tier: Tier
    category: str
    size: float
    size_unit: SizeUnit
    dietary_tags: list[DietaryTag]
    unit_price: Decimal
    promo: Promotion | None = None
    stock: int


class ShopperResult(Strict):
    ingredient: str
    canonical: str | None = None
    required: float | None = None  # in the candidates' base unit
    candidates: list[Candidate] = Field(default_factory=list)
    status: Literal["ok", "substituted", "unresolved"] = "ok"
    substitution_for: str | None = None
    substitute_name: str | None = None
    reason: str = ""
    tool_calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0


class CartLine(Strict):
    ingredient: str
    sku: str
    product_name: str
    packs: int = Field(ge=1)
    unit_price: Decimal
    promo: str | None = None
    line_total: Decimal  # always recomputed from get_price results
    substitution_for: str | None = None
    reason: str
    size: float = 0.0
    size_unit: str = ""
    tier: str = ""


class Violation(Strict):
    kind: Literal[
        "price_corrected",
        "sku_not_in_store",
        "out_of_stock",
        "dietary",
        "non_food",
        "unrequested",
        "pack_bound",
        "suspicious_line",
        "over_budget",
        "unverified",
    ]
    ingredient: str | None = None
    sku: str | None = None
    detail: str = ""


class StepTrace(Strict):
    step: str
    ms: float
    tool_calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0


class ShoppingPlan(Strict):
    store_id: str
    servings: int | None = None
    recipe_servings: int | None = None
    lines: list[CartLine] = Field(default_factory=list)
    total: Decimal = Decimal("0.00")
    budget: Decimal | None = None
    within_budget: bool = True
    swaps: list[str] = Field(default_factory=list)
    ingredients: list[NormalizedIngredient] = Field(default_factory=list)
    excluded: list[ExcludedIngredient] = Field(default_factory=list)
    unresolved: list[str] = Field(default_factory=list)
    violations: list[Violation] = Field(default_factory=list)
    steps: list[StepTrace] = Field(default_factory=list)
    tool_calls: int = 0
    text: str = ""
