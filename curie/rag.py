"""Hybrid retrieval: BM25 (lexical) + Gemini embeddings (dense), fused with RRF.

If no API key is set or the embedding call fails, the index degrades to
BM25-only and reports that in every search result, so the trace and the
telemetry show which retriever actually answered.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np

from .data import DOCS, norm

EMBED_MODEL = os.getenv("CURIE_EMBED_MODEL", "gemini-embedding-001")
EMBED_DIM = int(os.getenv("CURIE_EMBED_DIM", "768"))
CACHE_DIR = Path(os.getenv("CURIE_CACHE", ".cache"))
STOP = set("a an the and or of to in for on with by is are was be this that it as at from what which who how does do our we you your".split())


def tokens(text: str) -> list[str]:
    return [t for t in norm(text).split() if t not in STOP and len(t) > 1]


def doc_text(d: dict) -> str:
    return f"{d['title']}. {d['text']}"


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.4, b: float = 0.75):
        self.toks = [tokens(d) for d in docs]
        self.k1, self.b = k1, b
        self.avg = sum(map(len, self.toks)) / max(len(self.toks), 1)
        df = Counter(t for ts in self.toks for t in set(ts))
        n = len(self.toks)
        self.idf = {t: math.log(1 + (n - f + .5) / (f + .5)) for t, f in df.items()}
        self.tf = [Counter(ts) for ts in self.toks]

    def scores(self, q: str) -> np.ndarray:
        qt = tokens(q)
        out = np.zeros(len(self.toks))
        for i, tf in enumerate(self.tf):
            L = len(self.toks[i])
            s = 0.0
            for t in qt:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * L / self.avg))
            out[i] = s
        return out


class Embedder:
    def __init__(self, api_key: str | None = None):
        from .llm import make_client
        self.client = make_client()

    def embed(self, texts: list[str], task: str, attempts: int = 4) -> np.ndarray:
        import time
        from google.genai import types
        vecs, step = [], int(os.getenv("CURIE_EMBED_BATCH", "20"))
        for i in range(0, len(texts), step):
            for attempt in range(attempts):  # free-tier quotas are per minute: back off on 429
                try:
                    r = self.client.models.embed_content(
                        model=EMBED_MODEL, contents=texts[i:i + step],
                        config=types.EmbedContentConfig(task_type=task, output_dimensionality=EMBED_DIM))
                    break
                except Exception as e:
                    if "429" not in str(e) or attempt == attempts - 1:
                        raise
                    time.sleep(20 * (attempt + 1))
            vecs += [e.values for e in r.embeddings]
            if len(texts) > step:
                time.sleep(1.0)
        m = np.array(vecs, dtype=np.float32)
        return m / np.clip(np.linalg.norm(m, axis=1, keepdims=True), 1e-9, None)


class Index:
    def __init__(self, api_key: str | None = None, docs: list[dict] = DOCS):
        self.docs = docs
        self.texts = [doc_text(d) for d in docs]
        self.bm25 = BM25(self.texts)
        self.dense = None
        self.embedder = None
        self.status = "bm25 only (no API key)"
        if api_key or os.getenv("GOOGLE_API_KEY"):
            try:
                self.embedder = Embedder(api_key)
                self.dense = self._load_or_build()
                self.status = f"hybrid: BM25 + {EMBED_MODEL} ({EMBED_DIM}-d), RRF fusion"
            except Exception as e:  # degrade, don't die
                self.embedder, self.dense = None, None
                self.status = f"bm25 only (embedding failed: {type(e).__name__}: {str(e)[:160]})"

    @property
    def method(self) -> str:
        return "hybrid" if self.dense is not None else "bm25"

    def _load_or_build(self) -> np.ndarray:
        h = hashlib.sha1((EMBED_MODEL + str(EMBED_DIM) + json.dumps(self.texts)).encode()).hexdigest()[:12]
        f = CACHE_DIR / f"emb_{h}.npy"
        if f.exists():
            return np.load(f)
        m = self.embedder.embed(self.texts, "RETRIEVAL_DOCUMENT")
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.save(f, m)
        return m

    def _filter(self, doc_type="", company="", role="", location="") -> np.ndarray:
        keep = np.ones(len(self.docs), dtype=bool)
        for i, d in enumerate(self.docs):
            if doc_type and norm(d["doc_type"]) != norm(doc_type):
                keep[i] = False
            for key, val in (("company", company), ("role", role), ("location", location)):
                if val and norm(val) not in norm(d.get(key, "")):
                    keep[i] = False
        return keep

    def search(self, query: str, k: int = 6, **filters) -> dict:
        keep = self._filter(**filters)
        if not keep.any():
            return {"method": self.method, "passages": [], "note": "No documents match those filters."}
        lex = self.bm25.scores(query)
        lex_rank = {i: r for r, i in enumerate([i for i in np.argsort(-lex) if keep[i] and lex[i] > 0])}
        dense_rank = {}
        if self.dense is not None:
            try:
                qv = self.embedder.embed([query], "RETRIEVAL_QUERY")[0]
                sim = self.dense @ qv
                dense_rank = {i: r for r, i in enumerate([i for i in np.argsort(-sim) if keep[i]][:50])}
            except Exception:
                dense_rank = {}
        fused = Counter()
        for ranks in (lex_rank, dense_rank):
            for i, r in ranks.items():
                fused[i] += 1 / (60 + r + 1)
        top = [i for i, _ in fused.most_common(k)]
        out = []
        for i in top:
            d = self.docs[i]
            out.append({"doc_id": d["doc_id"], "doc_type": d["doc_type"], "title": d["title"],
                        "company": d.get("company", ""), "location": d.get("location", ""), "date": d["date"],
                        "text": d["text"], "bm25_rank": lex_rank.get(i), "dense_rank": dense_rank.get(i)})
        return {"method": "hybrid" if dense_rank else "bm25", "passages": out}


_INDEX: Index | None = None


def set_index(ix: Index) -> None:
    global _INDEX
    _INDEX = ix


def get_index() -> Index:
    global _INDEX
    if _INDEX is None:
        _INDEX = Index(None)
    return _INDEX


DOC_ID_RE = re.compile(r"\b(JD-\d{4}|BR-\d{2}(?:#p\d)?|MT-\d{2})\b")
