from __future__ import annotations

import pytest

from recipe_to_cart_agent.config import CLAUDE_MODELS, Settings


def test_defaults_are_offline_and_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.policy == "deterministic"
    assert s.max_tool_calls == 6
    assert s.claude_model in CLAUDE_MODELS
    assert s.anthropic_api_key == ""
    assert s.catalog_db.name == "catalog.sqlite"


def test_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("R2C_MAX_TOOL_CALLS", "4")
    monkeypatch.setenv("R2C_CLAUDE_MODEL", "claude-haiku-5-5")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.max_tool_calls == 4
    assert s.claude_model == "claude-haiku-5-5"
    assert s.anthropic_api_key == "test-key"
