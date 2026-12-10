"""Function tools exposed to the ADK agents.

Each tool returns a small JSON-able dict. Unknown entities return an
"error" field listing valid names instead of raising, so the model can
recover and the telemetry plugin can count tool errors.
"""
from __future__ import annotations

from typing import Optional

from .data import COMPANIES, ROLES, SIGNALS, SKILLS, SUPPLY, LOCATIONS, norm, public_locations
from .rag import get_index


class Unknown(ValueError):
    pass


def _find(options: list[str], name: str, kind: str) -> str:
    q = norm(name)
    for o in options:
        if norm(o) == q:
            return o
    for o in options:
        if q and (q in norm(o) or norm(o) in q):
            return o
    raise Unknown(f'Unknown {kind} "{name}". This data graph only covers: {", ".join(options)}.')


LOC_NAMES = [l["location"] for l in LOCATIONS]
CO_NAMES = [c["company"] for c in COMPANIES]
SKILL_NAMES = [s["skill"] for s in SKILLS]


def _safe(fn):
    def wrap(*a, **k):
        try:
            return fn(*a, **k)
        except Unknown as e:
            return {"error": str(e)}
    wrap.__name__, wrap.__doc__, wrap.__annotations__ = fn.__name__, fn.__doc__, fn.__annotations__
    wrap.__wrapped__ = fn
    return wrap


@_safe
def get_talent_supply(role: str, locations: Optional[list[str]] = None) -> dict:
    """Talent supply and demand for one role by location: talent_pool, median_salary_usd (modeled, per year),
    demand_growth_pct (YoY), time_to_hire_days, attrition_pct, competition_index (1-10).

    Args:
        role: Role name, e.g. "GenAI Engineer".
        locations: Optional list of city names. Omit for all 12 tracked locations.
    """
    r = _find(ROLES, role, "role")
    locs = [_find(LOC_NAMES, l, "location") for l in (locations or [])]
    rows = [s for s in SUPPLY if s["role"] == r and (not locs or s["location"] in locs)]
    return {"role": r, "rows": sorted(rows, key=lambda x: -x["talent_pool"])}


@_safe
def get_location_profile(locations: list[str]) -> dict:
    """Location profiles: office_cost_per_seat_usd per year, ecosystem_maturity (1-5), total tracked tech talent
    across all roles, average time to hire, peer companies with a hub there, and number of recent signals.

    Args:
        locations: City names, e.g. ["Bengaluru", "Warsaw"].
    """
    out = []
    for name in locations:
        l = next(x for x in public_locations() if x["location"] == _find(LOC_NAMES, name, "location"))
        rows = [s for s in SUPPLY if s["location"] == l["location"]]
        out.append({**l, "total_tracked_tech_talent": sum(r["talent_pool"] for r in rows),
                    "avg_time_to_hire_days": round(sum(r["time_to_hire_days"] for r in rows) / len(rows)),
                    "peers_present": [{"company": c["company"], "headcount_here": c["hubs"][l["location"]]}
                                      for c in COMPANIES if l["location"] in c["hubs"]],
                    "recent_signals": sum(s["location"] == l["location"] for s in SIGNALS)})
    return {"rows": out}


@_safe
def get_skill_trends(skills: Optional[list[str]] = None, category: str = "") -> dict:
    """Skill trends: demand_growth_pct (YoY), supply_gap_index (0-100, higher is scarcer), postings_12m,
    adjacent_skills. Filter by skill names and/or category (AI, Data, Pricing, Cloud, Security, Engineering).

    Args:
        skills: Optional list of skill names. Omit for all.
        category: Optional category filter.
    """
    ks = [_find(SKILL_NAMES, s, "skill") for s in (skills or [])]
    rows = [s for s in SKILLS if (not ks or s["skill"] in ks) and (not category or norm(s["category"]) == norm(category))]
    return {"rows": sorted(rows, key=lambda x: -x["demand_growth_pct"])}


@_safe
def get_peer_benchmark(companies: Optional[list[str]] = None) -> dict:
    """Peer company benchmarks: sector, hq, headcount, headcount_yoy_pct, open_roles, ai_talent_share_pct,
    attrition_pct, hub headcount by location, top_hiring_roles.

    Args:
        companies: Optional list of company names. Omit for all 10 peers.
    """
    cs = [_find(CO_NAMES, c, "company") for c in (companies or [])]
    return {"rows": [c for c in COMPANIES if not cs or c["company"] in cs]}


@_safe
def get_signals(company: str = "", location: str = "", signal_type: str = "") -> dict:
    """Market signals (new hub, hiring surge, layoff, poaching, leadership, acquisition) with dates, newest first.

    Args:
        company: Optional company filter.
        location: Optional city filter.
        signal_type: Optional type filter, e.g. "layoff".
    """
    c = _find(CO_NAMES, company, "company") if company else ""
    l = _find(LOC_NAMES, location, "location") if location else ""
    rows = [s for s in SIGNALS if (not c or s["company"] == c) and (not l or s["location"] == l)
            and (not signal_type or norm(signal_type) in norm(s["type"]))]
    return {"rows": rows}


@_safe
def estimate_hub_cost(location: str, roles: list[str], counts: list[int]) -> dict:
    """Annual cost to staff a team in one location. Per role: count x modeled median salary. Adds office seat
    cost and first-year recruiting cost (15% of salary). Also returns each role's share of the local talent pool.

    Args:
        location: City name.
        roles: Role names, e.g. ["GenAI Engineer", "Product Manager"].
        counts: Headcount per role, same order as roles.
    """
    l = _find(LOC_NAMES, location, "location")
    seat = next(x["office_cost_per_seat_usd"] for x in LOCATIONS if x["location"] == l)
    lines, sal, n = [], 0, 0
    for role, c in zip(roles, counts):
        r, c = _find(ROLES, role, "role"), max(0, int(c))
        s = next(x for x in SUPPLY if x["role"] == r and x["location"] == l)
        lines.append({"role": r, "count": c, "median_salary_usd": s["median_salary_usd"],
                      "salary_cost_usd": c * s["median_salary_usd"],
                      "share_of_local_pool_pct": round(c / s["talent_pool"] * 100, 2)})
        sal += c * s["median_salary_usd"]
        n += c
    rec = round(sal * .15)
    return {"location": l, "headcount": n, "lines": lines, "office_cost_per_seat_usd": seat, "recruiting_rate_pct": 15,
            "salary_cost_usd": sal, "office_cost_usd": n * seat,
            "recruiting_cost_usd": rec, "total_first_year_usd": sal + n * seat + rec, "run_rate_per_year_usd": sal + n * seat}


def search_corpus(query: str, doc_type: str = "", company: str = "", role: str = "", location: str = "", k: int = 6) -> dict:
    """Semantic + keyword search (RAG) over job postings, analyst briefs and methodology notes. Returns passages
    with doc_id. Use for qualitative context, what postings ask for, salary bands in specific postings,
    analyst views, and definitions. Cite passages by doc_id in square brackets.

    Args:
        query: Natural-language search query.
        doc_type: Optional filter: "job_posting", "analyst_brief" or "methodology".
        company: Optional company filter.
        role: Optional role filter.
        location: Optional city filter.
        k: Number of passages to return (default 6, max 10).
    """
    return get_index().search(query, k=max(1, min(int(k), 10)), doc_type=doc_type, company=company, role=role, location=location)


def render_chart(title: str, labels: list[str], values: list[float], unit: str = "") -> dict:
    """Draw a horizontal bar chart in the answer. Use only values returned by other tools. Up to 12 bars.

    Args:
        title: Chart title.
        labels: Bar labels.
        values: Bar values, same order as labels.
        unit: Optional unit, e.g. "USD" or "%".
    """
    if not labels or len(labels) != len(values):
        return {"error": "labels and values must be equal-length, non-empty lists"}
    return {"status": "rendered", "bars": len(labels[:12])}


DATA_TOOLS = [get_talent_supply, get_location_profile, get_skill_trends, get_peer_benchmark, get_signals, estimate_hub_cost]
ALL_TOOLS = DATA_TOOLS + [search_corpus, render_chart]
