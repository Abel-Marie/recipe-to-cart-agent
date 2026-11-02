"""Small text helpers shared by the KB matcher, the search index, the parser and the policy."""

from __future__ import annotations

import re
import unicodedata

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")
_NO_STRIP = ("ss", "us", "is", "'s")

STOPWORDS = frozenset(
    {"a", "an", "and", "the", "of", "or", "for", "with", "to", "in", "on", "into", "about", "at"}
)


def fold(text: str) -> str:
    """Lowercase and strip accents (jalapeño -> jalapeno)."""
    text = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in text if not unicodedata.combining(ch)).lower()


def singularize(word: str) -> str:
    """Cheap, consistent plural stripping. Applied to both queries and documents."""
    w = word
    if len(w) <= 3:
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("oes"):
        return w[:-2]
    if w.endswith("ves"):
        return w[:-3] + "f"
    if w.endswith(("ches", "shes", "xes", "sses")):
        return w[:-2]
    if w.endswith("s") and not w.endswith(_NO_STRIP):
        return w[:-1]
    return w


def tokens(text: str, *, drop_stopwords: bool = True) -> list[str]:
    """Folded, singularized word tokens. Hyphenated words are also split into parts."""
    out: list[str] = []
    for tok in _TOKEN_RE.findall(fold(text)):
        parts = [tok] if "-" not in tok else [tok.replace("-", ""), *tok.split("-")]
        for p in parts:
            p = p.replace("'", "")
            if not p or (drop_stopwords and p in STOPWORDS):
                continue
            out.append(singularize(p))
    return out


def token_set(text: str) -> frozenset[str]:
    return frozenset(tokens(text))


def jaccard(a: frozenset[str] | set[str], b: frozenset[str] | set[str]) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)
