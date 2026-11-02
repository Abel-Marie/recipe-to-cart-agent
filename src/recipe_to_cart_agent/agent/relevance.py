"""Does a search hit describe the ingredient the shopper is looking for?

Search ranks products; the shopper still has to decide which hits are *the same item* as the
recipe ingredient ("butter" should not accept "peanut butter"). A product's content tokens are
its title minus brand and size; relevance compares those to the query tokens.
"""

from __future__ import annotations

from typing import Any

from recipe_to_cart_agent.text import jaccard, tokens

MIN_RELEVANCE = 0.34
# words that only mark a dietary variant ("Gluten-Free Spaghetti" is still spaghetti)
VARIANT_MARKERS = frozenset(
    {"gluten", "free", "glutenfree", "organic", "dairy", "dairyfree", "vegan", "plant", "based"}
)


def content_tokens(product: dict[str, Any]) -> frozenset[str]:
    title = str(product["name"]).rsplit(",", 1)[0]  # drop ", 16 oz"
    brand = set(tokens(str(product.get("brand", ""))))
    return frozenset(t for t in tokens(title) if t not in brand)


def relevance(query: str, product: dict[str, Any]) -> float:
    q = frozenset(tokens(query))
    c = content_tokens(product)
    if not q or not c:
        return 0.0
    if q <= c:
        return 0.6 + 0.4 * len(q) / len(c)
    if c <= q:
        return 0.5 + 0.4 * len(c) / len(q)
    return jaccard(q, c)


def best_item_group(
    query: str, results: list[dict[str, Any]], alt_name: str | None = None
) -> list[dict[str, Any]]:
    """Hits that share the best-matching item title (all brands and sizes of that item).

    ``alt_name`` is the KB-normalized item name, if normalization found one; a hit counts as
    relevant if it matches either name. Ties between different items are broken by search rank.
    """
    names = [query] + ([alt_name] if alt_name else [])
    scored = [(max(relevance(n, r) for n in names), i, r) for i, r in enumerate(results)]
    scored = [s for s in scored if s[0] >= MIN_RELEVANCE]
    if not scored:
        return []
    top_score = max(s[0] for s in scored)
    top = min((s for s in scored if s[0] >= top_score - 1e-9), key=lambda s: s[1])
    item = content_tokens(top[2])
    return [r for _, _, r in scored if content_tokens(r) == item]


def is_variant_of(group_item: frozenset[str], product: dict[str, Any]) -> bool:
    """True if ``product`` is the same item as ``group_item`` up to dietary-variant markers."""
    c = content_tokens(product) - VARIANT_MARKERS
    return bool(c) and (group_item - VARIANT_MARKERS) <= c <= (group_item | VARIANT_MARKERS)
