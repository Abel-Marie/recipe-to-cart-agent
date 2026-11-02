from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

# Tests run against a freshly generated catalog in a temp dir (never the developer's data/).
_TMP = Path(tempfile.mkdtemp(prefix="r2c-test-"))
os.environ["R2C_CATALOG_PATH"] = str(_TMP / "catalog.sqlite")
os.environ["R2C_TRACE_PATH"] = str(_TMP / "traces")
os.environ.setdefault("R2C_POLICY", "deterministic")
os.environ.pop("ANTHROPIC_API_KEY", None)

from recipe_to_cart_agent.catalog.generator import generate  # noqa: E402
from recipe_to_cart_agent.catalog.kb import KnowledgeBase, load_kb  # noqa: E402
from recipe_to_cart_agent.catalog.store import CatalogStore, load_catalog  # noqa: E402

generate(Path(os.environ["R2C_CATALOG_PATH"]), seed=42)


@pytest.fixture(scope="session")
def kb() -> KnowledgeBase:
    return load_kb()


@pytest.fixture(scope="session")
def catalog() -> CatalogStore:
    return load_catalog()
