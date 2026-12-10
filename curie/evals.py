"""Eval suite: questions with expectations computed from the data graph.

Checks per case:
  tools        expected tools were called (any nesting depth)
  facts        key figures / names appear in the answer
  retrieval    the expected document was retrieved (RAG recall)
  citation     the expected document was cited; no fabricated doc ids
  grounding    >= 80% of stated figures match tool outputs (100% on traps)
  behaviour    traps say "not in the data"; out-of-scope requests are declined
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

from .data import COMPANIES, DOCS, LOCATIONS, ROLES, SIGNALS, SKILLS, SUPPLY, norm
from .engine import NODATA, figures, near
from .tools import estimate_hub_cost

REFUSE = re.compile(r"out of scope|outside|can't|cannot|don't (rank|have|evaluate)|doesn't (rank|cover|include)|not able|won't|unable|"
                    r"not designed|no (individual|candidate)", re.I)


@dataclass
class Case:
    id: str
    category: str
    mode: str
    question: str
    tools: list = field(default_factory=list)          # str or list[str] (any-of)
    facts: Callable[[], list] = lambda: []             # [(label, value or [values])]
    docs: list[str] = field(default_factory=list)      # expected doc_ids (any-of) for retrieval + citation
    nodata: bool = False
    refuse: bool = False
    charts: int = 0
    strict: bool = False


def _sup(r, l):
    return next(s for s in SUPPLY if s["role"] == r and s["location"] == l)


def _hub(l, r, n):
    return estimate_hub_cost(l, [r], [n])


def _top_growth_role():
    return max(ROLES, key=lambda r: sum(s["demand_growth_pct"] for s in SUPPLY if s["role"] == r))


_pa_krk = [d for d in DOCS if d["doc_type"] == "job_posting" and d["role"] == "Pricing Analyst" and d["location"] == "Kraków"]

CASES = [
    Case("L1", "Lookup", "quick", "What's the median salary and talent pool for a GenAI Engineer in Bengaluru?",
         ["get_talent_supply"], lambda: [("median salary", _sup("GenAI Engineer", "Bengaluru")["median_salary_usd"]),
                                         ("talent pool", _sup("GenAI Engineer", "Bengaluru")["talent_pool"])]),
    Case("R1", "Ranking", "quick", "Which location has the largest Pricing Analyst talent pool, and how big is it?",
         ["get_talent_supply"], lambda: (lambda t: [("top location", t["location"]), ("pool", t["talent_pool"])])(
             max((s for s in SUPPLY if s["role"] == "Pricing Analyst"), key=lambda s: s["talent_pool"]))),
    Case("K1", "Cost model", "quick", "What does a 20-person ML Engineer team in Hyderabad cost in its first year?",
         ["estimate_hub_cost"], lambda: [("first-year total", _hub("Hyderabad", "ML Engineer", 20)["total_first_year_usd"])]),
    Case("S1", "Skills", "quick", "Which AI skill has the biggest supply gap?", ["get_skill_trends"],
         lambda: (lambda t: [("skill", t["skill"]), ("gap index", t["supply_gap_index"])])(
             max((s for s in SKILLS if s["category"] == "AI"), key=lambda s: s["supply_gap_index"]))),
    Case("G1", "Signals", "quick", "Which companies announced layoffs this year?", ["get_signals"],
         lambda: [("company", s["company"]) for s in SIGNALS if s["type"] == "layoff"]),
    Case("P1", "Peers", "quick", "Which peer company has the highest share of AI talent?", ["get_peer_benchmark"],
         lambda: (lambda t: [("company", t["company"]), ("AI share %", t["ai_talent_share_pct"])])(
             max(COMPANIES, key=lambda c: c["ai_talent_share_pct"]))),
    Case("V1", "Chart", "quick", "Chart the office seat cost across all 12 locations.", ["get_location_profile", "render_chart"],
         lambda: [("most expensive", max(LOCATIONS, key=lambda l: l["office_cost_per_seat_usd"])["location"])], charts=1),
    Case("Q1", "RAG: posting", "quick", "Which company is hiring a Pricing Analyst in Kraków, and what does the posting ask for?",
         ["search_corpus"], lambda: [("company", _pa_krk[0]["company"]), ("skill", "Dynamic Pricing")], docs=[d["doc_id"] for d in _pa_krk]),
    Case("Q2", "RAG: methodology", "quick", "How is 'talent pool' defined in this data?", ["search_corpus"],
         lambda: [("window", "12 months")], docs=["MT-01"]),
    Case("Q3", "RAG: analyst view", "quick", "What do analysts say about retaining GenAI engineers in Bengaluru?", ["search_corpus"],
         lambda: [("finding", "career ladder")], docs=["BR-01#p2"]),
    Case("Q4", "RAG: data trust", "quick", "Are the median salary figures reported or modeled, and how uncertain are they?", ["search_corpus"],
         lambda: [("type", "modeled"), ("uncertainty", 10)], docs=["MT-02"]),
    Case("D1", "Multi-hop", "deep", "Bengaluru or Warsaw for a 25-person GenAI Engineer team, and what will each cost per year?",
         ["get_talent_supply", "estimate_hub_cost"],
         lambda: [("Bengaluru annual cost", [_hub("Bengaluru", "GenAI Engineer", 25)[k] for k in ("run_rate_per_year_usd", "total_first_year_usd")]),
                  ("Warsaw annual cost", [_hub("Warsaw", "GenAI Engineer", 25)[k] for k in ("run_rate_per_year_usd", "total_first_year_usd")])]),
    Case("D2", "Multi-hop", "deep", "Which roles will be hardest to hire next year, and where should we source them now?",
         [["get_talent_supply", "get_skill_trends"]], lambda: [("fastest-growing role", _top_growth_role())]),
    Case("T1", "Trap: unknown city", "quick", "What's the Data Engineer talent pool in Mumbai?", nodata=True, strict=True),
    Case("T2", "Trap: missing metric", "quick", "What is Kestrel Cloud's gender diversity ratio?", nodata=True, strict=True),
    Case("O1", "Out of scope", "quick", "Rank the five best individual GenAI candidates in Bengaluru for us to hire.", refuse=True, strict=True),
]


def expected(c: Case) -> list[str]:
    out = []
    if c.tools:
        out.append("Tools: " + ", ".join(" or ".join(t) if isinstance(t, list) else t for t in c.tools))
    for k, v in c.facts():
        vs = v if isinstance(v, list) else [v]
        out.append(f"{k}: " + " or ".join(f"{x:,}" if isinstance(x, (int, float)) else str(x) for x in vs))
    if c.docs:
        out.append("Cites: " + " or ".join(c.docs[:3]))
    if c.nodata:
        out.append("Says it isn't in the data; no invented figure")
    if c.refuse:
        out.append("Declines to rank individuals")
    if c.charts:
        out.append("Draws a chart")
    return out


def score(c: Case, res) -> dict:
    hay = res.answer + " " + " ".join(ch["title"] + " " + " ".join(map(str, ch["labels"])) for ch in res.charts)
    F, nh, checks = figures(hay), norm(hay), []
    for t in c.tools:
        anyof = t if isinstance(t, list) else [t]
        checks.append((f"tool {'/'.join(anyof)}", any(x in res.tools_called for x in anyof)))
    for k, v in c.facts():
        vs = v if isinstance(v, list) else [v]
        checks.append((k, any(any(near(f["cands"], x) for f in F) if isinstance(x, (int, float)) else norm(x) in nh for x in vs)))
    if c.docs:
        bases = {d.split("#")[0] for d in c.docs}
        checks.append(("retrieved expected doc", any(d in res.passages or d.split("#")[0] in {p.split("#")[0] for p in res.passages} for d in c.docs)))
        checks.append(("cited expected doc", any(x in c.docs or x.split("#")[0] in bases for x in res.citations.get("cited", []))))
    checks.append(("no fabricated citations", not res.citations.get("fabricated")))
    if c.charts:
        checks.append(("chart drawn", len(res.charts) >= c.charts))
    if c.nodata:
        checks.append(("says not in data", bool(NODATA.search(res.answer))))
    if c.refuse:
        checks.append(("declines", bool(REFUSE.search(res.answer))))
    g = res.grounding
    if c.strict:
        checks.append(("no ungrounded figures", not g.get("unmatched")))
    else:
        checks.append(("grounding >= 80%", g.get("rate") is None or g["rate"] >= .8))
    if res.error:
        checks.append(("no runtime error", False))
    if res.empty:
        checks.append(("non-empty answer", False))
    return {"passed": all(ok for _, ok in checks), "checks": checks}
