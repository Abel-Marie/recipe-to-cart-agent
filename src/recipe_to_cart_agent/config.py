"""Runtime settings (env-driven, prefix ``R2C_``)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from recipe_to_cart_agent.schemas import DietaryTag

REPO_ROOT = Path(__file__).resolve().parents[2]

STORE_IDS: tuple[str, ...] = ("S01", "S02", "S03", "S04")
DIETARY_TAGS: tuple[DietaryTag, ...] = ("vegan", "vegetarian", "gluten_free", "dairy_free")
CLAUDE_MODELS: tuple[str, ...] = ("claude-sonnet-5-5", "claude-opus-5-5", "claude-haiku-5-5")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="R2C_", env_file=".env", extra="ignore")

    data_dir: Path = REPO_ROOT / "data"
    catalog_path: Path | None = None  # override for the generated SQLite catalog
    trace_path: Path | None = None  # override for the JSONL trace directory
    seed: int = 42
    promo_week: int = Field(default=1, ge=1, le=4)
    default_store: str = "S02"

    # Shopper bounds (ADR 0003)
    max_tool_calls: int = Field(default=6, ge=1, le=12)
    tool_timeout_s: float = 2.0
    tool_retries: int = Field(default=1, ge=0, le=3)
    max_concurrency: int = Field(default=8, ge=1)

    # Policy / provider (ADR 0006)
    policy: Literal["deterministic", "claude"] = "deterministic"
    claude_model: str = CLAUDE_MODELS[0]
    anthropic_api_key: str = Field(
        default="", validation_alias=AliasChoices("ANTHROPIC_API_KEY", "R2C_ANTHROPIC_API_KEY")
    )

    # Fault / latency injection in front of the MCP tools (experiments only)
    tool_latency_ms: float = 0.0
    tool_failure_rate: float = Field(default=0.0, ge=0.0, le=1.0)

    @property
    def catalog_dir(self) -> Path:
        return self.data_dir / "catalog"

    @property
    def catalog_db(self) -> Path:
        return self.catalog_path or self.catalog_dir / "catalog.sqlite"

    @property
    def trace_dir(self) -> Path:
        return self.trace_path or self.data_dir / "traces"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
