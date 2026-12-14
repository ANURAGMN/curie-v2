"""Retrieval evaluation for GraphRAG: did the right evidence reach the top K, before any LLM is involved?

Each case lists the evidence a good answer needs, as phrases that identify it (they match the PPR baseline's
fact sentences and the hybrid scorer's evidence units alike). Metrics follow the scoring doc:
  Precision@K  share of the top K that is relevant
  Recall@K     share of the needed evidence found in the top K
  MRR          1 / rank of the first relevant item
  nDCG@K       are relevant items near the top (binary gains, log2 discount)
"""
from __future__ import annotations

import math

from . import graph as kg

CASES = [
    {"id": "G-competitors", "question": "Which companies compete with Transitly for GenAI engineers in Bengaluru?",
     "needs": ["away from Transitly", "Meridian AI has a hub in Bengaluru", "FareWise Labs has a hub in Bengaluru",
               "Meridian AI lists GenAI Engineer", "FareWise Labs lists GenAI Engineer"]},
    {"id": "G-krakow", "question": "Who is hiring a Pricing Analyst in Kraków, and what do they pay?",
     "needs": ["JD-0028", "JD-0029", "FareWise Labs has a hub in Kraków", "Pricing Analyst talent in Kraków"]},
    {"id": "G-kestrel", "question": "What is Kestrel Cloud doing in Hyderabad, and how does it affect Cloud Security Engineer hiring there?",
     "needs": ["1,500-seat AI engineering campus", "Kestrel Cloud has a hub in Hyderabad",
               "Cloud Security Engineer talent in Hyderabad", "Kestrel Cloud lists Cloud Security Engineer"]},
    {"id": "G-reskill", "question": "How could a Data Scientist move into Product Manager work, and which skills bridge the gap?",
     "needs": ["Product Manager roles need Agentic AI", "Product Manager roles need Experimentation",
               "Product Manager roles need LLM Evaluation", "BR-06"]},
    {"id": "G-october", "question": "What happened in Bengaluru in October 2026?",
     "needs": ["Doubled pricing-analytics openings"]},
    {"id": "G-hyderabad", "question": "Which companies are hiring GenAI engineers in Hyderabad?",
     "needs": ["Transitly has a hub in Hyderabad", "Kestrel Cloud has a hub in Hyderabad",
               "Transitly lists GenAI Engineer", "Kestrel Cloud lists GenAI Engineer"]},
]

METHODS = {
    "Hybrid (semantic + graph + temporal + bridge)": {"weights": kg.DEFAULT_WEIGHTS},
    "Hybrid without bridge (the doc's 3 terms)": {"weights": {**kg.DEFAULT_WEIGHTS, "bridge": 0.0}},
    "Semantic only": {"weights": {"semantic": 1.0, "graph": 0.0, "temporal": 0.0, "bridge": 0.0}},
    "Graph only (distance decay)": {"weights": {"semantic": 0.0, "graph": 1.0, "temporal": 0.0, "bridge": 0.0}},
    "PPR baseline (previous method)": {"ppr": True},
}


def ranked_texts(question: str, method: dict, emb=None) -> list[str]:
    if method.get("ppr"):
        return [f["text"] for f in kg.retrieve(question)["facts"] if f["src"] != "MT-03"]
    return [c["text"] for c in kg.retrieve_hybrid(question, weights=method["weights"], emb=emb)["scored"]]


def score_case(texts: list[str], needs: list[str], k: int) -> dict:
    top = texts[:k]
    rel = [any(n in t for n in needs) for t in top]
    found, new = set(), []  # nDCG gains: an item counts only when it adds a needed piece not already found
    for t in top:
        hit = {n for n in needs if n in t} - found
        new.append(bool(hit))
        found |= hit
    first = next((i for i, t in enumerate(texts, 1) if any(n in t for n in needs)), None)
    dcg = sum(1 / math.log2(i + 2) for i, r in enumerate(new) if r)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(needs), k)))
    return {"P@K": sum(rel) / k, "R@K": len(found) / len(needs), "MRR": 1 / first if first else 0.0,
            "nDCG@K": dcg / idcg if idcg else 0.0, "missing": [n for n in needs if n not in found]}


def evaluate(k: int = 10, emb=None, methods: dict | None = None) -> dict:
    out = {}
    for name, m in (methods or METHODS).items():
        rows = []
        for c in CASES:
            r = score_case(ranked_texts(c["question"], m, emb), c["needs"], k)
            rows.append({"case": c["id"], **r})
        mean = {key: round(sum(r[key] for r in rows) / len(rows), 3) for key in ("P@K", "R@K", "MRR", "nDCG@K")}
        out[name] = {"mean": mean, "cases": rows}
    return out
