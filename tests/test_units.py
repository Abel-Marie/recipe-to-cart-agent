from __future__ import annotations

import pytest

from recipe_to_cart_agent.catalog.kb import KnowledgeBase
from recipe_to_cart_agent.catalog.substitutions import SubstitutionTable, load_substitutions
from recipe_to_cart_agent.units import ConversionError, canonical_unit, convert


@pytest.mark.parametrize(
    ("raw", "canon"),
    [
        ("tablespoons", "tbsp"),
        ("T", "tbsp"),
        ("t", "tsp"),
        ("Tbsp", "tbsp"),
        ("fl oz", "fl_oz"),
        ("lbs", "lb"),
        ("cloves", "clove"),
        ("sticks", "stick"),
        ("cans", "can"),
        ("bogus", None),
        (None, None),
    ],
)
def test_canonical_unit(raw: str | None, canon: str | None) -> None:
    assert canonical_unit(raw) == canon


@pytest.mark.parametrize(
    ("qty", "unit", "key", "expected", "base"),
    [
        (2, "cups", "ap_flour", 250.0, "g"),  # portion
        (2, "sticks", "butter", 226.0, "g"),  # portion
        (1, "lb", "ground_beef", 453.5924, "g"),  # pint mass
        (1, "cup", "whole_milk", 236.5882, "ml"),  # pint volume
        (14.5, "oz", "chicken_broth", 411.0681, "ml"),  # mass -> volume via density 1.0
        (3, "cloves", "garlic", 0.3, "ct"),  # count item, portion
        (2, None, "eggs", 2.0, "ct"),  # bare count
        (0.5, "cup", "green_onion", 0.5, "ct"),  # cup of a count item via portion
        (2, "tbsp", "olive_oil", 29.5735, "ml"),
        (1, "fl oz", "vanilla_extract", 29.5735, "ml"),
        (2, "medium", "carrot", 122.0, "g"),
        (8, "oz", "olive_oil", 249.2263, "ml"),  # oz is mass: 226.8 g / 0.91 g/ml
    ],
)
def test_convert_to_base(
    kb: KnowledgeBase, qty: float, unit: str | None, key: str, expected: float, base: str
) -> None:
    c = convert(qty, unit, kb.get(key))
    assert c.unit == base
    assert c.quantity == pytest.approx(expected, rel=1e-4)


def test_convert_to_explicit_unit(kb: KnowledgeBase) -> None:
    assert convert(1, "lb", kb.get("ground_beef"), "oz").quantity == pytest.approx(16.0)
    # g item -> volume via density
    c = convert(100, "g", kb.get("honey"), "ml")
    assert c.unit == "ml" and c.quantity == pytest.approx(100.0)
    # ml item -> mass via density
    c = convert(100, "ml", kb.get("olive_oil"), "g")
    assert c.quantity == pytest.approx(91.0)
    # no ingredient: same-dimension only
    assert convert(1, "cup", None, "ml").quantity == pytest.approx(236.5882, rel=1e-4)
    assert convert(3, "each", kb.get("eggs"), "each").quantity == 3


@pytest.mark.parametrize(
    ("qty", "unit", "key", "to"),
    [
        (1, "cup", None, None),  # unknown ingredient without to_unit
        (1, "cup", None, "g"),  # cross-dimension without ingredient
        (1, "furlong", "butter", None),
        (-1, "cup", "butter", None),
        (1, "lb", "eggs", None),  # mass of a count item without an each weight
        (1, "cup", "butter", "parsecs"),
        (1, "cup", "eggs", "g"),  # count item cannot be expressed in grams
    ],
)
def test_convert_errors(
    kb: KnowledgeBase, qty: float, unit: str, key: str | None, to: str | None
) -> None:
    with pytest.raises(ConversionError):
        convert(qty, unit, kb.get(key) if key else None, to)


def test_substitution_table(kb: KnowledgeBase) -> None:
    table = load_substitutions()
    assert len(table) >= 100
    vegan = table.for_key("butter", ["vegan"])
    assert vegan and vegan[0].substitute == "vegan_butter"
    assert all("vegan" in kb.get(p.substitute).tags for p in vegan)
    # every whole-item out-of-stock fixture candidate has at least one substitute
    from recipe_to_cart_agent.catalog.generator import OOS_CANDIDATES

    assert all(table.for_key(k) for k in OOS_CANDIDATES)


def test_substitution_table_rejects_unknown_keys(kb: KnowledgeBase, tmp_path) -> None:
    bad = tmp_path / "subs.yaml"
    bad.write_text("butter:\n  - {sub: dragon_butter, ratio: 1}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="dragon_butter"):
        SubstitutionTable.from_yaml(bad, kb)
