"""Hybrid product retrieval: dense (LSA) + sparse (BM25) fused with Reciprocal Rank Fusion.

Dense vectors are **not** from a neural encoder (the project runs offline without model
downloads). They are Latent Semantic Analysis embeddings: TF-IDF over word unigrams, word
bigrams and character 3-5-grams, projected with a truncated SVD and L2-normalised. Character
n-grams make the dense side robust to morphology and typos ("jalapeño", "scallion"); BM25 is
precise on exact words. Fusion uses RRF (score = Σ 1 / (k + rank)).

Payload filters (store assortment, category, dietary tags) are applied before ranking, the way
a vector database applies payload filters.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import pairwise
from typing import Literal

import numpy as np

from recipe_to_cart_agent.schemas import Product
from recipe_to_cart_agent.text import fold, tokens

Mode = Literal["hybrid", "dense", "sparse"]
RRF_K = 60


def doc_text(p: Product) -> str:
    return f"{p.name} | {p.description}"


def _dense_features(text: str) -> list[str]:
    toks = tokens(text)
    feats = [f"w:{t}" for t in toks]
    feats += [f"b:{a}_{b}" for a, b in pairwise(toks)]
    for t in toks:
        padded = f" {t} "
        for n in (3, 4, 5):
            feats += [f"c:{padded[i : i + n]}" for i in range(max(len(padded) - n + 1, 0))]
    return feats


@dataclass
class Hit:
    sku: str
    score: float


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = np.array([len(d) for d in docs], dtype=float)
        self.avg = float(self.len.mean()) if len(docs) else 0.0
        df: Counter[str] = Counter()
        for d in docs:
            df.update(set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> np.ndarray:
        out = np.zeros(len(self.tf))
        norm = self.k1 * (1 - self.b + self.b * self.len / max(self.avg, 1e-9))
        for t in set(query):
            idf = self.idf.get(t)
            if idf is None:
                continue
            f = np.array([tf.get(t, 0) for tf in self.tf], dtype=float)
            out += idf * f * (self.k1 + 1) / (f + norm)
        return out


class HybridIndex:
    def __init__(self, products: Iterable[Product], *, dims: int = 160):
        self.products = list(products)
        self.skus = [p.sku for p in self.products]
        self._pos = {s: i for i, s in enumerate(self.skus)}
        texts = [doc_text(p) for p in self.products]
        # name tokens are repeated so the title outweighs the description
        self.bm25 = BM25([tokens(p.name) * 2 + tokens(p.description) for p in self.products])

        feats = [_dense_features(t) for t in texts]
        vocab: dict[str, int] = {}
        for fs in feats:
            for f in fs:
                vocab.setdefault(f, len(vocab))
        self.vocab = vocab
        n = len(texts)
        df = np.zeros(len(vocab))
        rows = []
        for fs in feats:
            c = Counter(fs)
            rows.append(c)
            for f in c:
                df[vocab[f]] += 1
        self.idf = np.log((1 + n) / (1 + df)) + 1.0
        x = np.zeros((n, len(vocab)))
        for i, c in enumerate(rows):
            for f, cnt in c.items():
                x[i, vocab[f]] = 1 + math.log(cnt)
        x *= self.idf
        x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
        k = min(dims, min(x.shape) - 1)
        # Truncated SVD via the eigendecomposition of the (n x n) Gram matrix: X Xᵀ = U S² Uᵀ,
        # Vᵀ = S⁻¹ Uᵀ X. Much faster than a full LAPACK SVD for n_docs << n_features.
        evals, evecs = np.linalg.eigh(x @ x.T)
        top = np.argsort(evals)[::-1][:k]
        s = np.sqrt(np.clip(evals[top], 1e-12, None))
        u = evecs[:, top]
        # fix the sign ambiguity so the index is identical across platforms
        u *= np.where(u[np.abs(u).argmax(axis=0), np.arange(k)] < 0, -1.0, 1.0)
        self.components = (u.T @ x) / s[:, None]  # (k, V), rows = right singular vectors
        emb = x @ self.components.T
        self.doc_emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)
        self.singular_values = s

    # ------------------------------------------------------------------ encoders
    def embed(self, text: str) -> np.ndarray:
        v = np.zeros(len(self.vocab))
        for f, cnt in Counter(_dense_features(text)).items():
            j = self.vocab.get(f)
            if j is not None:
                v[j] = 1 + math.log(cnt)
        v *= self.idf
        v /= np.linalg.norm(v) + 1e-12
        e = self.components @ v
        return e / (np.linalg.norm(e) + 1e-12)

    # ------------------------------------------------------------------ search
    def _mask(
        self,
        allowed_skus: set[str] | None,
        category: str | None,
        dietary: Iterable[str] | None,
    ) -> np.ndarray:
        need = set(dietary or [])
        cat = fold(category).strip() if category else None
        return np.array(
            [
                (allowed_skus is None or p.sku in allowed_skus)
                and (cat is None or p.category == cat)
                and need.issubset(p.dietary_tags)
                for p in self.products
            ]
        )

    def search(
        self,
        query: str,
        *,
        k: int = 10,
        mode: Mode = "hybrid",
        allowed_skus: set[str] | None = None,
        category: str | None = None,
        dietary: Iterable[str] | None = None,
        depth: int = 50,
    ) -> list[Hit]:
        mask = self._mask(allowed_skus, category, dietary)
        if not mask.any():
            return []
        idx = np.flatnonzero(mask)
        dense = self.doc_emb[idx] @ self.embed(query)
        sparse = self.bm25.scores(tokens(query))[idx]
        if mode == "dense":
            order = np.argsort(-dense, kind="stable")
            return [Hit(self.skus[idx[i]], float(dense[i])) for i in order[:k]]
        if mode == "sparse":
            order = np.argsort(-sparse, kind="stable")
            return [Hit(self.skus[idx[i]], float(sparse[i])) for i in order[:k] if sparse[i] > 0]
        fused = np.zeros(len(idx))
        for scores, positive_only in ((dense, False), (sparse, True)):
            order = np.argsort(-scores, kind="stable")[:depth]
            for rank, i in enumerate(order):
                if positive_only and scores[i] <= 0:
                    break
                fused[i] += 1.0 / (RRF_K + rank + 1)
        order = np.argsort(-fused, kind="stable")
        return [Hit(self.skus[idx[i]], float(fused[i])) for i in order[:k] if fused[i] > 0]
