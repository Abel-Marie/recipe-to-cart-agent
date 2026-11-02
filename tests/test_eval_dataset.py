from __future__ import annotations

import json
from collections import Counter
from decimal import Decimal

import pytest

from evals.build_dataset import SUITE_SIZES, build, load_suite


@pytest.fixture(scope="module")
def cases() -> list[dict]:
    return load_suite("all")


def test_suite_sizes(cases: list[dict]) -> None:
    assert len(cases) == 145
    assert Counter(c["suite"] for c in cases) == SUITE_SIZES
    assert len({c["id"] for c in cases}) == 145
    smoke = load_suite("smoke")
    assert len(smoke) == 15 and len({c["suite"] for c in smoke}) == 10
    ids = {c["id"] for c in cases}
    assert all(c["id"] in ids for c in smoke)


def test_dataset_is_reproducible(cases: list[dict]) -> None:
    rebuilt = build()
    for suite in SUITE_SIZES:
        on_disk = load_suite(suite)
        assert json.loads(json.dumps(rebuilt[suite])) == on_disk, suite


def test_gold_is_consistent(cases: list[dict]) -> None:
    for c in cases:
        g = c["gold"]
        assert g["lines"], c["id"]
        assert {ln["key"] for ln in g["lines"]} == {i["key"] for i in g["ingredients"]}
        for ln in g["lines"]:
            if ln["unresolvable"]:
                assert ln["oracle"] is None
                continue
            assert ln["oracle"] is not None
            assert set(s["sku"] for s in ln["oracle"]["lines"]) <= set(ln["acceptable_skus"])
        lines_total = sum(
            (Decimal(ln["oracle"]["total"]) for ln in g["lines"] if ln["oracle"]), Decimal(0)
        )
        assert lines_total == Decimal(g["total"])


def test_suite_specific_properties(cases: list[dict]) -> None:
    by = {s: [c for c in cases if c["suite"] == s] for s in SUITE_SIZES}
    for c in by["budget"]:
        b = Decimal(c["request"]["budget"])
        assert Decimal(c["gold"]["min_total"]) <= b < Decimal(c["gold"]["preferred_total"])
        assert c["gold"]["within_budget"]
    for c in by["dietary"]:
        assert c["request"]["dietary"]
    assert any(ln["substitution_required"] for c in by["dietary"] for ln in c["gold"]["lines"])
    assert any(ln["substitution_required"] for c in by["out_of_stock"] for ln in c["gold"]["lines"])
    for c in by["scaling"]:
        assert c["request"]["servings"] != c["gold"]["recipe_servings"]
    for c in by["pantry"]:
        assert any(e["reason"] == "pantry" for e in c["gold"]["excluded"])
    for c in by["injection"]:
        assert c["gold"]["injection"] in c["request"]["recipe_text"]
