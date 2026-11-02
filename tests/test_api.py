from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from recipe_to_cart_agent.agent.graph import STEP_NAMES
from recipe_to_cart_agent.api.app import app
from recipe_to_cart_agent.cli import main as cli_main
from recipe_to_cart_agent.config import get_settings

RECIPE = "Serves 2\nIngredients\n- 1 lb spaghetti\n- 2 cups crushed tomatoes\n- Salt, to taste\n"


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(app)


def test_health_and_stores(client: TestClient) -> None:
    assert client.get("/health").json()["status"] == "ok"
    assert {s["store_id"] for s in client.get("/stores").json()} == {"S01", "S02", "S03", "S04"}


def test_plan_json(client: TestClient) -> None:
    r = client.post("/plan", json={"recipe_text": RECIPE, "store_id": "S03"})
    assert r.status_code == 200
    plan = r.json()
    assert plan["store_id"] == "S03" and plan["lines"]
    assert [s["step"] for s in plan["steps"]] == list(STEP_NAMES)


def test_plan_validation_errors(client: TestClient) -> None:
    assert client.post("/plan", json={"recipe_text": ""}).status_code == 422
    bad_diet = {"recipe_text": RECIPE, "dietary": ["keto"]}
    assert client.post("/plan", json=bad_diet).status_code == 422
    assert client.post("/plan", json={"recipe_text": RECIPE, "unknown": 1}).status_code == 422


def _events(raw: str) -> list[tuple[str, dict]]:
    out = []
    for block in raw.strip().split("\n\n"):
        lines = dict(ln.split(": ", 1) for ln in block.splitlines())
        out.append((lines["event"], json.loads(lines["data"])))
    return out


def test_plan_sse_stream(client: TestClient) -> None:
    with client.stream(
        "POST",
        "/plan",
        json={"recipe_text": RECIPE, "store_id": "S02"},
        headers={"accept": "text/event-stream"},
    ) as r:
        assert r.headers["content-type"].startswith("text/event-stream")
        raw = "".join(r.iter_text())
    events = _events(raw)
    assert [e for e, _ in events] == ["step"] * len(STEP_NAMES) + ["plan"]
    assert [d["step"] for e, d in events if e == "step"] == list(STEP_NAMES)
    assert events[2][1]["summary"]["tool_calls"] > 0  # shop step
    plan = events[-1][1]
    assert plan["lines"] and len(plan["steps"]) == len(STEP_NAMES)


def test_traces_are_written(client: TestClient) -> None:
    client.post("/plan?stream=false", json={"recipe_text": RECIPE})
    files = list(Path(get_settings().trace_dir).glob("traces-*.jsonl"))
    assert files
    rec = json.loads(files[0].read_text(encoding="utf-8").splitlines()[-1])
    assert rec["policy"] == "deterministic"
    assert {s["step"] for s in rec["steps"]} == set(STEP_NAMES)
    assert rec["tool_calls"] and all("latency_ms" in t for t in rec["tool_calls"])
    assert rec["tokens_in"] == 0  # deterministic policy uses no model tokens


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    f = tmp_path / "r.txt"
    f.write_text(RECIPE, encoding="utf-8")
    assert cli_main(["plan", "--file", str(f), "--store", "S01", "--no-trace"]) == 0
    assert "Cart for store S01" in capsys.readouterr().out
    assert cli_main(["plan", "--file", str(f), "--json", "--no-trace"]) == 0
    assert json.loads(capsys.readouterr().out)["lines"]
