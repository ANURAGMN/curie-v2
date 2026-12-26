"""GraphRAG over Curie's data graph.

The simulated tables (companies, hubs, roles, skills, supply, signals, postings,
analyst briefs) are mapped to a property graph, the same way PuppyGraph maps
relational tables to nodes and edges without copying data (see puppygraph/).

Local search, in the spirit of Microsoft GraphRAG:
  1. link entities named in the question to graph nodes
  2. rank the neighbourhood with personalized PageRank seeded on those nodes,
     and add shortest paths between seeds (multi-hop links)
  3. turn the edges of that subgraph into numbered facts [F1], [F2], ...
  4. ask Gemini to answer only from the facts and cite them

Global view: Louvain communities with deterministic summaries (no LLM cost).
"""
from __future__ import annotations

import math
import re
import time
import time as time_mod
from itertools import combinations
from typing import Any

import networkx as nx

from . import data as D

TYPE_COLOR = {"Company": "#e3120b", "Location": "#1f6feb", "Role": "#8250df", "Skill": "#1a7f37",
              "Posting": "#9a6700", "Signal": "#cf222e", "Brief": "#57606a"}
ALIASES = {"bangalore": "Bengaluru", "gurgaon": "Gurugram", "krakow": "Kraków", "genai": "GenAI Engineer",
           "sre": "DevOps / SRE", "devops": "DevOps / SRE", "ml engineers": "ML Engineer", "pm": "Product Manager",
           "zero trust": "Zero Trust Security", "finops": "Cloud FinOps", "llm eval": "LLM Evaluation", "evals": "LLM Evaluation"}


def nid(ntype: str, name: str) -> str:
    return f"{ntype}:{name}"


def build() -> nx.MultiDiGraph:
    G = nx.MultiDiGraph()

    def node(ntype, name, **props):
        G.add_node(nid(ntype, name), type=ntype, name=name, **props)

    def edge(a, b, rel, src, **props):
        G.add_edge(a, b, key=rel, rel=rel, src=src, **props)

    for l in D.public_locations():
        node("Location", l["location"], country=l["country"], office_cost_per_seat_usd=l["office_cost_per_seat_usd"],
             ecosystem_maturity=l["ecosystem_maturity"])
    for r in D.ROLES:
        node("Role", r)
    for s in D.SKILLS:
        node("Skill", s["skill"], category=s["category"], demand_growth_pct=s["demand_growth_pct"],
             supply_gap_index=s["supply_gap_index"])
    for s in D.SKILLS:
        for a in s["adjacent_skills"]:
            if a in {x["skill"] for x in D.SKILLS} and not G.has_edge(nid("Skill", a), nid("Skill", s["skill"]), "ADJACENT_TO"):
                edge(nid("Skill", s["skill"]), nid("Skill", a), "ADJACENT_TO", "skills")
    for r, sks in D.ROLE_SKILLS.items():
        for s in sks:
            if G.has_node(nid("Skill", s)):
                edge(nid("Role", r), nid("Skill", s), "NEEDS", "role_skills")
    for s in D.SUPPLY:
        edge(nid("Role", s["role"]), nid("Location", s["location"]), "SUPPLY_IN", "supply",
             talent_pool=s["talent_pool"], median_salary_usd=s["median_salary_usd"],
             demand_growth_pct=s["demand_growth_pct"], time_to_hire_days=s["time_to_hire_days"],
             attrition_pct=s["attrition_pct"])
    for c in D.COMPANIES:
        node("Company", c["company"], sector=c["sector"], headcount=c["headcount"], headcount_yoy_pct=c["headcount_yoy_pct"],
             open_roles=c["open_roles"], ai_talent_share_pct=c["ai_talent_share_pct"], attrition_pct=c["attrition_pct"])
        edge(nid("Company", c["company"]), nid("Location", c["hq"]), "HQ_IN", "companies")
        for loc, n in c["hubs"].items():
            edge(nid("Company", c["company"]), nid("Location", loc), "HAS_HUB", "companies", headcount=n)
        for r in c["top_hiring_roles"]:
            edge(nid("Company", c["company"]), nid("Role", r), "HIRES", "companies")
    for i, s in enumerate(D.SIGNALS, 1):
        sid = f"SIG-{i:02d}"
        node("Signal", sid, date=s["date"], kind=s["type"], text=s["signal"])
        edge(nid("Signal", sid), nid("Company", s["company"]), "ABOUT", sid)
        edge(nid("Signal", sid), nid("Location", s["location"]), "AT", sid)
        # Entity extraction from the signal text: companies named in it (other than the subject) get a TARGETS
        # edge, so "hiring GenAI engineers away from Transitly" links the signal to Transitly, not only to Meridian AI.
        for c in D.COMPANIES:
            if c["company"] != s["company"] and re.search(rf"\b{re.escape(c['company'])}\b", s["signal"]):
                edge(nid("Signal", sid), nid("Company", c["company"]), "TARGETS", sid)
    for d in D.DOCS:
        if d["doc_type"] == "job_posting":
            p = nid("Posting", d["doc_id"])
            node("Posting", d["doc_id"], title=d["title"], salary_low_usd=d["salary_band_usd"][0],
                 salary_high_usd=d["salary_band_usd"][1], date=d["date"])
            edge(nid("Company", d["company"]), p, "POSTED", d["doc_id"])
            edge(p, nid("Role", d["role"]), "FOR_ROLE", d["doc_id"])
            edge(p, nid("Location", d["location"]), "LOCATED_IN", d["doc_id"])
            for s in d["skills"]:
                if G.has_node(nid("Skill", s)):
                    edge(p, nid("Skill", s), "REQUIRES", d["doc_id"])
    for bid, title, dt, roles, locs, paras in D.BRIEFS:
        node("Brief", bid, title=title, date=dt, summary=paras[0])
        for r in roles:
            edge(nid("Brief", bid), nid("Role", r), "COVERS", bid)
        for l in locs:
            edge(nid("Brief", bid), nid("Location", l), "COVERS", bid)
    return G


G = build()
UG = nx.Graph(G)  # undirected simple view for ranking and paths
BG = nx.Graph([(u, v) for u, v, k in G.edges(keys=True) if k != "SUPPLY_IN"])  # specific links only, for bridges


def stats() -> dict:
    kinds: dict[str, int] = {}
    for _, a in G.nodes(data=True):
        kinds[a["type"]] = kinds.get(a["type"], 0) + 1
    rels: dict[str, int] = {}
    for *_, a in G.edges(data=True):
        rels[a["rel"]] = rels.get(a["rel"], 0) + 1
    return {"nodes": G.number_of_nodes(), "edges": G.number_of_edges(), "node_types": kinds, "edge_types": rels}


# ---------------------------------------------------------------- entity linking
_NAMED = [(D.norm(a["name"]), n) for n, a in G.nodes(data=True) if a["type"] in ("Company", "Location", "Role", "Skill")]
_NAMED += [(D.norm(k), next(n for n, a in G.nodes(data=True) if a["name"] == v)) for k, v in ALIASES.items()]
_NAMED.sort(key=lambda x: -len(x[0]))  # longest names first, so "ML Engineer" beats a bare "ML"


def link(question: str) -> list[str]:
    q = " " + D.norm(question) + " "
    found: list[str] = []
    for name, n in _NAMED:
        if re.search(rf"\b{re.escape(name)}s?\b", q):
            if n not in found:
                found.append(n)
            q = re.sub(rf"\b{re.escape(name)}s?\b", " ", q)  # don't let "Engineer" re-match inside a role
    return found


# ---------------------------------------------------------------- facts
def _money(v):
    return f"${v:,}"


def fact_text(u: str, v: str, a: dict) -> str:
    nu, nv = G.nodes[u]["name"], G.nodes[v]["name"]
    r = a["rel"]
    if r == "SUPPLY_IN":
        return (f"{nu} talent in {nv}: pool {a['talent_pool']:,}, modeled median salary {_money(a['median_salary_usd'])}, "
                f"demand growth {a['demand_growth_pct']}%, time to hire {a['time_to_hire_days']} days, attrition {a['attrition_pct']}%")
    if r == "HAS_HUB":
        return f"{nu} has a hub in {nv} with {a['headcount']:,} staff"
    if r == "HQ_IN":
        return f"{nu} is headquartered in {nv}"
    if r == "HIRES":
        return f"{nu} lists {nv} among its top hiring roles"
    if r == "NEEDS":
        return f"{nu} roles need {nv}"
    if r == "ADJACENT_TO":
        return f"{nu} is an adjacent skill to {nv}"
    if r == "ABOUT":
        s = G.nodes[u]
        return f"{s['date']} {s['kind']} signal about {nv}: {s['text']}"
    if r == "AT":
        return f"Signal {nu} happened in {nv}"
    if r == "TARGETS":
        sg = G.nodes[u]
        about = next(G.nodes[x]["name"] for _, x, k in G.out_edges(u, keys=True) if k == "ABOUT")
        return f"{sg['date']} {sg['kind']} signal by {about} targets {nv}: {sg['text']}"
    if r == "POSTED":
        p = G.nodes[v]
        return f"{nu} posted {p['title']} ({nv}), salary band {_money(p['salary_low_usd'])}-{_money(p['salary_high_usd'])}"
    if r == "FOR_ROLE":
        return f"Posting {nu} is for the {nv} role"
    if r == "LOCATED_IN":
        return f"Posting {nu} is located in {nv}"
    if r == "REQUIRES":
        return f"Posting {nu} asks for {nv}"
    if r == "COVERS":
        b = G.nodes[u]
        return f"Analyst brief {nu} \"{b['title']}\" covers {nv}: {b['summary']}"
    return f"{nu} {r} {nv}"


def node_fact(n: str) -> str | None:
    a = G.nodes[n]
    if a["type"] == "Company":
        return (f"{a['name']} ({a['sector']}): headcount {a['headcount']:,}, headcount change {a['headcount_yoy_pct']}% YoY, "
                f"{a['open_roles']} open roles, AI talent share {a['ai_talent_share_pct']}%, attrition {a['attrition_pct']}%")
    if a["type"] == "Location":
        return (f"{a['name']} ({a['country']}): office cost {_money(a['office_cost_per_seat_usd'])} per seat per year, "
                f"ecosystem maturity {a['ecosystem_maturity']}/5")
    if a["type"] == "Skill":
        return f"Skill {a['name']} ({a['category']}): demand growth {a['demand_growth_pct']}%, supply gap index {a['supply_gap_index']}/100"
    return None


COVERAGE = ("Coverage: the graph tracks only these locations: " + ", ".join(l["location"] for l in D.LOCATIONS)
            + "; these roles: " + ", ".join(D.ROLES) + "; and 10 fictional peer companies. Anything else is not tracked.")


# ---------------------------------------------------------------- retrieval
_NBR = {n: list(UG.neighbors(n)) for n in UG.nodes}


def ppr(seeds: list[str], alpha: float = 0.85, iters: int = 60, tol: float = 1e-9) -> dict[str, float]:
    """Personalized PageRank by power iteration (pure Python: no scipy needed on the host)."""
    p = {n: 1.0 / len(seeds) for n in seeds}
    r = dict(p)
    for _ in range(iters):
        nxt = {n: (1 - alpha) * w for n, w in p.items()}
        for n, w in r.items():
            nb = _NBR[n]
            if not nb:  # dangling: teleport back to the seeds
                for s in p:
                    nxt[s] = nxt.get(s, 0) + alpha * w * p[s]
                continue
            share = alpha * w / len(nb)
            for m in nb:
                nxt[m] = nxt.get(m, 0) + share
        if sum(abs(nxt.get(n, 0) - r.get(n, 0)) for n in set(nxt) | set(r)) < tol:
            r = nxt
            break
        r = nxt
    return r

def retrieve(question: str, max_nodes: int = 30, max_facts: int = 60) -> dict:
    t0 = time.perf_counter()
    seeds = link(question)
    if not seeds:
        return {"seeds": [], "bridges": [], "nodes": [], "facts": [], "paths": [], "ms": round((time.perf_counter() - t0) * 1000)}
    pr = ppr(seeds)
    # Postings and signals are many and individually small: let them in only when next to two or more seeds.
    keep = set(seeds)
    bridge: set[str] = set()
    # Bridge nodes first: anything that touches two or more seeds is the multi-hop evidence (e.g. a posting that is
    # FOR_ROLE Pricing Analyst and LOCATED_IN Kraków), plus the company that owns it.
    if len(seeds) > 1:
        bridges = [n for n in UG.nodes if n not in keep and sum(1 for s in seeds if UG.has_edge(n, s)) >= 2]
        for n in sorted(bridges, key=lambda n: -pr.get(n, 0))[: max_nodes // 2]:
            keep.add(n)
            bridge.add(n)
            keep.update(m for m in UG.neighbors(n) if G.nodes[m]["type"] == "Company")
    for n in sorted(pr, key=pr.get, reverse=True):
        if len(keep) >= max_nodes:
            break
        t = G.nodes[n]["type"]
        if t in ("Posting", "Signal") and sum(1 for s in seeds if UG.has_edge(n, s)) < min(2, len(seeds)):
            continue
        keep.add(n)
    paths = []
    for a, b in combinations(seeds, 2):
        try:
            p = nx.shortest_path(UG, a, b)
            paths.append(p)
            keep.update(p)
        except nx.NetworkXNoPath:
            pass
    facts, seen = [], set()
    for n in seeds:
        f = node_fact(n)
        if f:
            facts.append({"text": f, "src": G.nodes[n]["type"].lower() + "s", "score": 1.0})
    for u, v, a in G.edges(data=True):
        if u in keep and v in keep:
            k = (u, v, a["rel"])
            if k in seen:
                continue
            seen.add(k)
            touches = (u in seeds) + (v in seeds) + 1.5 * ((u in bridge) or (v in bridge))
            facts.append({"text": fact_text(u, v, a), "src": a["src"], "score": touches + pr.get(u, 0) + pr.get(v, 0)})
    for n in keep - set(seeds):
        f = node_fact(n)
        if f:
            facts.append({"text": f, "src": G.nodes[n]["type"].lower() + "s", "score": pr.get(n, 0)})
    facts.sort(key=lambda f: -f["score"])
    facts = facts[:max_facts - 1] + [{"text": COVERAGE, "src": "MT-03", "score": 0}]
    for i, f in enumerate(facts, 1):
        f["id"] = f"F{i}"
    return {"seeds": seeds, "bridges": sorted(bridge), "nodes": sorted(keep, key=lambda n: -pr.get(n, 0)), "facts": facts, "paths": paths,
            "ms": round((time.perf_counter() - t0) * 1000)}


# ================================================================ hybrid relevance scoring
# Score(f) = w_s·S_semantic + w_g·S_graph + w_t·S_temporal + w_b·S_bridge
# The first three terms follow graphrag_relevance_scoring_approach.md (semantic match, graph-distance decay,
# time alignment). The bridge term rewards facts that touch a node joining two or more question entities: the
# multi-hop evidence that semantic similarity and distance from one start node both miss.

DEFAULT_WEIGHTS = {"semantic": 0.40, "graph": 0.25, "temporal": 0.15, "bridge": 0.20}
DEFAULT_PARAMS = {"lam": 0.5, "max_hops": 2, "half_life_days": 180, "align_half_life_days": 30,
                  "top_k": 25, "min_score": 0.45, "min_keep": 8}
MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                      "september", "october", "november", "december"], 1)}
INTENTS = [  # (intent, node type the answer is made of, trigger phrases)
    ("company", "Company", ["which compan", "what compan", "competitor", "compete", "rival", "who is hiring",
                            "who s hiring", "whos hiring", "which employer", "peers"]),
    ("skill", "Skill", ["skill", "reskill", "upskill", "learn"]),
    ("location", "Location", ["where", "which city", "which location", "which hub", "best place"]),
    ("role", "Role", ["which role", "what role", "hardest to hire"]),
    ("event", "Signal", ["what happened", "what changed", "news", "latest", "recent", "events", "signals"]),
]


def _d(s: str):
    import datetime as dt
    return dt.date.fromisoformat(s if len(s) == 10 else s + "-15")


DATA_AS_OF = max(_d(a["date"]) for _, a in G.nodes(data=True) if a.get("date"))
RECORD_TYPES = ("Posting", "Signal", "Brief")  # scored as one evidence record each, carrying all their links
EDGE_FACT_RELS = ("HQ_IN", "HAS_HUB", "HIRES", "NEEDS", "ADJACENT_TO", "SUPPLY_IN")


def _linked(n: str, rel: str, out: bool = True) -> list[str]:
    es = G.out_edges(n, keys=True) if out else G.in_edges(n, keys=True)
    return [G.nodes[(v if out else u)]["name"] for u, v, k in es if k == rel]


def record_text(n: str) -> str:
    """One self-contained sentence per posting, signal or brief (the candidate unit for dated evidence)."""
    a = G.nodes[n]
    if a["type"] == "Posting":
        co, role, loc = _linked(n, "POSTED", out=False), _linked(n, "FOR_ROLE"), _linked(n, "LOCATED_IN")
        return (f"{co[0]} posted {a['title']} ({a['name']}, {a['date']}): {role[0]} role in {loc[0]}; asks for "
                f"{', '.join(_linked(n, 'REQUIRES'))}; salary band {_money(a['salary_low_usd'])}-{_money(a['salary_high_usd'])}")
    if a["type"] == "Signal":
        tg = _linked(n, "TARGETS")
        return (f"{a['date']} {a['kind']} signal by {_linked(n, 'ABOUT')[0]} in {_linked(n, 'AT')[0]}"
                + (f" (targets {', '.join(tg)})" if tg else "") + f": {a['text']}")
    if a["type"] == "Brief":
        return f"Analyst brief {a['name']} \"{a['title']}\" ({a['date']}) covers {', '.join(_linked(n, 'COVERS'))}: {a['summary']}"
    return node_fact(n) or a["name"]


def candidate_units() -> list[dict]:
    """Every scoreable evidence unit in the graph: structural edge facts, evidence records, entity profiles."""
    units = []
    for u, v, a in G.edges(data=True):
        if a["rel"] in EDGE_FACT_RELS:
            units.append({"text": fact_text(u, v, a), "rel": a["rel"], "src": a["src"], "ends": [u, v], "date": None})
    for n, a in G.nodes(data=True):
        if a["type"] in RECORD_TYPES:
            units.append({"text": record_text(n), "rel": a["type"].upper(), "src": a["name"],
                          "ends": [n] + list(UG.neighbors(n)), "anchor": n, "date": a.get("date")})
        elif node_fact(n):
            units.append({"text": node_fact(n), "rel": "PROFILE", "src": a["type"].lower() + "s", "ends": [n],
                          "anchor": n, "date": None})
    return units


UNITS = candidate_units()


def parse_question(question: str) -> dict:
    """Step 1: entities, intent and time constraint. No LLM: name matching and simple patterns."""
    import calendar
    import datetime as dt
    q = D.norm(question)
    intent, target = "general", None
    for name, typ, words in INTENTS:
        if any(w in q for w in words):
            intent, target = name, typ
            break
    time = {"mode": "freshness", "label": f"none stated: prefer recent (as of {DATA_AS_OF})"}
    m = re.search(r"\b(20\d\d)-(\d\d)-(\d\d)\b", question)
    mm = re.search(r"\b(" + "|".join(MONTHS) + r")\b(?:\s+(20\d\d))?", q)
    last = re.search(r"\b(?:last|past)\s+(\d+)\s+(day|week|month)s?\b", q)
    if m:
        t = dt.date(int(m[1]), int(m[2]), int(m[3]))
        time = {"mode": "window", "start": t, "end": t, "label": f"on {t}"}
    elif mm:
        y = int(mm[2]) if mm[2] else DATA_AS_OF.year
        mo = MONTHS[mm[1]]
        start, end = dt.date(y, mo, 1), dt.date(y, mo, calendar.monthrange(y, mo)[1])
        if re.search(r"\b(since|after|from)\s+" + mm[1], q):
            end = DATA_AS_OF
        time = {"mode": "window", "start": start, "end": end, "label": f"{start} to {end}"}
    elif last:
        days = int(last[1]) * {"day": 1, "week": 7, "month": 30}[last[2]]
        start = DATA_AS_OF - dt.timedelta(days=days)
        time = {"mode": "window", "start": start, "end": DATA_AS_OF, "label": f"{start} to {DATA_AS_OF}"}
    return {"seeds": link(question), "intent": intent, "target_type": target, "time": time}


def temporal_score(date: str | None, time: dict, p: dict) -> float:
    """Step 6: undated snapshot facts are neutral (0.5). Dated facts: alignment to the asked window, else freshness."""
    if not date:
        return 0.5
    t = _d(date)
    if time["mode"] == "window":
        gap = 0 if time["start"] <= t <= time["end"] else min(abs((t - time["start"]).days), abs((t - time["end"]).days))
        return math.exp(-math.log(2) / p["align_half_life_days"] * gap)
    return 0.5 ** (max((DATA_AS_OF - t).days, 0) / p["half_life_days"])


class FactEmbeddings:
    """Gemini embeddings for every fact sentence, built once and cached to disk (one vector per fact)."""

    def __init__(self):
        import hashlib
        import json
        import numpy as np
        from .rag import CACHE_DIR, EMBED_DIM, EMBED_MODEL, Embedder
        texts = sorted({u["text"] for u in UNITS} | {COVERAGE})
        self.row = {t: i for i, t in enumerate(texts)}
        self.embedder = Embedder()
        h = hashlib.sha1((EMBED_MODEL + str(EMBED_DIM) + json.dumps(texts)).encode()).hexdigest()[:12]
        f = CACHE_DIR / f"graphfacts_{h}.npy"
        if f.exists():
            self.m = np.load(f)
        else:
            self.m = self.embedder.embed(texts, "RETRIEVAL_DOCUMENT")
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            np.save(f, self.m)
        self.status = f"Gemini embeddings: {len(texts)} evidence units, {self.m.shape[1]}-d"

    def scores(self, question: str, texts: list[str]):
        import numpy as np
        if not hasattr(self, "_q"):
            self._q = {}
        if question not in self._q:  # one embedding call per distinct question
            # one attempt, no backoff: a question never waits on quota; the caller falls back to BM25
            self._q[question] = self.embedder.embed([question], "RETRIEVAL_QUERY", attempts=1)[0]
        qv = self._q[question]
        return np.array([float(self.m[self.row[t]] @ qv) if t in self.row else 0.0 for t in texts])


def semantic_scores(question: str, texts: list[str], emb: "FactEmbeddings | None" = None) -> tuple[list[float], str]:
    """Step 5: cosine similarity of question and fact embeddings (BM25 keyword match if embeddings are unavailable),
    min-max normalised over the candidates so it sits on the same 0-1 scale as the other terms."""
    import numpy as np
    method = "bm25"
    if emb is not None:
        try:
            raw, method = emb.scores(question, texts), "embeddings"
        except Exception:  # noqa: BLE001 - quota or network: fall back, don't fail the question
            emb = None
    if emb is None:
        from .rag import BM25
        raw = BM25(texts).scores(question)
    lo, hi = float(np.min(raw)), float(np.max(raw))
    return ([(float(x) - lo) / (hi - lo) if hi > lo else 0.0 for x in raw], method)


def retrieve_hybrid(question: str, weights: dict | None = None, params: dict | None = None,
                    emb: "FactEmbeddings | None" = None) -> dict:
    t0 = time_mod.perf_counter()
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    p = {**DEFAULT_PARAMS, **(params or {})}
    parsed = parse_question(question)
    seeds = parsed["seeds"]
    base = {"method": "hybrid", "parsed": parsed, "seeds": seeds, "bridges": [], "bridge_used": [], "nodes": [],
            "facts": [], "scored": [], "paths": [], "weights": w, "params": p, "counts": {}}
    if not seeds:
        base["ms"] = round((time_mod.perf_counter() - t0) * 1000)
        return base

    # Step 2: bounded traversal (max_hops from any seed)
    dist = {s: nx.single_source_shortest_path_length(UG, s, cutoff=p["max_hops"] + 1) for s in seeds}
    hop = lambda n: min(dist[s].get(n, 99) for s in seeds)  # noqa: E731
    in_scope = {n for n in UG.nodes if hop(n) <= p["max_hops"]}

    # Step 3: bridge nodes (direct edge to 2+ seeds). SUPPLY_IN is left out: it links every role to every city, so
    # it would make every city a "bridge". For a "which companies" question only Company bridges count.
    bridges = [n for n in UG.nodes if n not in seeds and sum(BG.has_edge(n, s) for s in seeds) >= 2]
    used = [b for b in bridges if G.nodes[b]["type"] == parsed["target_type"]] or bridges
    used_set = set(used)
    seed_links = parsed["target_type"] in (None, "Signal")

    # Step 4: candidates = evidence units inside the scope (records/profiles: the unit's own node; edge facts: both
    # ends), then hard filters
    def in_reach(c):
        return hop(c["anchor"]) <= p["max_hops"] if "anchor" in c else all(e in in_scope for e in c["ends"])
    cands = [{**c} for c in UNITS if in_reach(c)]
    n_cands = len(cands)
    tm = parsed["time"]
    if tm["mode"] == "window":  # hard filter: dated evidence outside the asked window is not eligible
        cands = [c for c in cands if not c["date"] or tm["start"] <= _d(c["date"]) <= tm["end"]]

    # Steps 5-8: score every candidate, combine, rank
    sem, sem_method = semantic_scores(question, [c["text"] for c in cands], emb)
    ww = dict(w)
    if len(seeds) < 2:  # one entity: no bridges exist, so share the bridge weight across the other terms
        ww["bridge"] = 0.0
    tot = sum(ww.values()) or 1.0
    ww = {k: x / tot for k, x in ww.items()}
    for c, s in zip(cands, sem):
        c["semantic"] = round(s, 3)
        pts = [c["anchor"]] if "anchor" in c else c["ends"]
        c["graph"] = round(sum(math.exp(-p["lam"] * min(dist[sd].get(e, 99) for e in pts)) for sd in seeds) / len(seeds), 3)
        c["temporal"] = round(temporal_score(c["date"], tm, p), 3)
        # bridge evidence: touches a bridge node; or, when the question is about the named entities themselves
        # (no answer type such as "which companies"), an edge fact that directly links two of them
        c["bridge"] = int(any(e in used_set for e in c["ends"])
                          or (seed_links and c["rel"] in EDGE_FACT_RELS and sum(e in seeds for e in c["ends"]) >= 2))
        c["score"] = round(ww["semantic"] * c["semantic"] + ww["graph"] * c["graph"]
                           + ww["temporal"] * c["temporal"] + ww["bridge"] * c["bridge"], 4)
    cands.sort(key=lambda c: -c["score"])
    for i, c in enumerate(cands, 1):
        c["rank"] = i

    # Step 9: select (threshold, capped at top-K, never fewer than min_keep) + the coverage fact
    sel = [c for c in cands if c["score"] >= p["min_score"]][: p["top_k"]]
    if len(sel) < p["min_keep"]:
        sel = cands[: p["min_keep"]]
    facts = [{**c} for c in sel] + [{"text": COVERAGE, "src": "MT-03", "rel": "COVERAGE", "ends": [], "score": None}]
    for i, f in enumerate(facts, 1):
        f["id"] = f"F{i}"
    paths = []
    for a_, b_ in combinations(seeds, 2):
        try:
            paths.append(nx.shortest_path(UG, a_, b_))
        except nx.NetworkXNoPath:
            pass
    # nodes to draw: entities, bridges in use, and the top 12 evidence units (a record by its own node only)
    nodes = list(dict.fromkeys(seeds + used + [e for f in facts[:12] for e in ([f["anchor"]] if "anchor" in f else f["ends"])]))
    base.update({"bridges": bridges, "bridge_used": used, "nodes": nodes, "facts": facts, "scored": cands,
                 "paths": paths, "semantic_method": sem_method, "weights_effective": ww,
                 "counts": {"graph_nodes": G.number_of_nodes(), "graph_edges": G.number_of_edges(),
                            "nodes_in_scope": len(in_scope), "candidates": n_cands,
                            "after_filters": len(cands), "selected": len(sel)},
                 "ms": round((time_mod.perf_counter() - t0) * 1000)})
    return base


def dot(nodes: list[str], seeds: list[str], paths: list[list[str]], limit: int = 40) -> str:
    """Graphviz DOT for the retrieved subgraph (rendered client-side by st.graphviz_chart)."""
    show = list(dict.fromkeys(seeds + [n for p in paths for n in p] + nodes))[:limit]
    on_path = {(p[i], p[i + 1]) for p in paths for i in range(len(p) - 1)}
    out = ['graph G {', 'graph [overlap=false, splines=true, bgcolor="transparent", rankdir=LR];',
           'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10, fontcolor=white];',
           'edge [fontname="Helvetica", fontsize=8, color="#8c959f"];']
    ix = {n: f"n{i}" for i, n in enumerate(show)}
    for n in show:
        a = G.nodes[n]
        label = a["name"] if a["type"] != "Posting" else f"{a['name']}\\n{a['title'][:28]}"
        pen = ', penwidth=3, color="#000000"' if n in seeds else ""
        out.append(f'{ix[n]} [label="{label}\\n({a["type"]})", fillcolor="{TYPE_COLOR[a["type"]]}"{pen}];')
    done = set()
    for u, v, a in G.edges(data=True):
        if u in ix and v in ix and (u, v) not in done:
            done.add((u, v))
            bold = (u, v) in on_path or (v, u) in on_path
            style = ', color="#e3120b", penwidth=2.5' if bold else ""
            out.append(f'{ix[u]} -- {ix[v]} [label="{a["rel"]}"{style}];')
    out.append("}")
    return "\n".join(out)


# ---------------------------------------------------------------- answer
PROMPT = """You are Curie, a workforce-intelligence analyst. Answer the question using ONLY the graph facts below.
Cite every claim with the fact ids in square brackets, e.g. [F3] or [F3, F7]. Copy figures exactly from the facts.
When the answer needs a link across several facts (company -> hub -> talent pool, role -> skill -> adjacent skill),
spell out the chain. If the facts do not cover the question, say so plainly. Keep it under 180 words.
The data is simulated: companies are fictional.

Question: {q}

Graph facts:
{facts}
"""


def answer(question: str, ctx: dict, models: list[str]) -> dict:
    from . import llm
    from .engine import PRICE_IN, PRICE_OUT, TRANSIENT, figures, near, _numbers

    facts_txt = "\n".join(f"[{f['id']}] {f['text']} (source: {f['src']})" for f in ctx["facts"])
    out = {"answer": "", "model": None, "tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0, "fallbacks": [], "ms": 0}
    if not ctx["facts"]:
        out["answer"] = "I couldn't link this question to anything in the graph. Name a company, city, role or skill that Curie tracks."
        return out
    client = llm.make_client()
    from .engine import COMPONENTS, _tok
    parts = {"Instructions": PROMPT.split("Question:")[0].strip(), "Tools": "", "Knowledge": facts_txt,
             "Memory": "", "State": "", "Steps so far": "", "Query": question}
    comps = {k: {"tokens_est": _tok(len(parts.get(k, ""))), "chars": len(parts.get(k, "")),
                 "items": (len(ctx["facts"]) if k == "Knowledge" else int(bool(parts.get(k)))), "text": parts.get(k, "")[:8000]}
             for k in COMPONENTS}
    out["context"] = {"agent": "graphrag", "components": comps, "tokens_est": sum(v["tokens_est"] for v in comps.values()),
                      "prompt_tokens": None, "duplicated_state": []}
    t0 = time.perf_counter()
    for m in models:
        if llm.is_cooling(m):
            continue
        try:
            r = client.models.generate_content(model=m, contents=PROMPT.format(q=question, facts=facts_txt))
            out["answer"], out["model"] = (r.text or "").strip(), m
            u = r.usage_metadata
            out["tokens_in"] = getattr(u, "prompt_token_count", 0) or 0
            out["context"]["prompt_tokens"] = out["tokens_in"]
            out["tokens_out"] = (getattr(u, "candidates_token_count", 0) or 0) + (getattr(u, "thoughts_token_count", 0) or 0)
            break
        except Exception as e:  # noqa: BLE001
            if not TRANSIENT.search(str(e)):  # not quota/overload: stop, report, keep the evidence on screen
                out["error"] = f"{type(e).__name__}: {str(e)[:200]}"
                break
            llm.cool_down(m, str(e))
            out["fallbacks"].append({"model": m, "error": str(e)[:160]})
    out["ms"] = round((time.perf_counter() - t0) * 1000)
    out["cost_usd"] = round(out["tokens_in"] / 1e6 * PRICE_IN + out["tokens_out"] / 1e6 * PRICE_OUT, 6)
    if not out["model"]:
        out["answer"] = (f"The model call failed ({out['error']}). The retrieved evidence is shown below." if out.get("error")
                         else "Every Gemini model is out of quota or busy right now. The retrieved evidence is shown below.")
        return out
    nums: list[float] = []
    _numbers([f["text"] for f in ctx["facts"]], nums)
    F = figures(re.sub(r"\bF\d+\b", " ", out["answer"]))
    miss = [f["raw"] for f in F if not any(near(f["cands"], d) for d in nums)]
    cited = set(re.findall(r"F\d+", out["answer"]))
    valid = {f["id"] for f in ctx["facts"]}
    out["grounding"] = {"figures": len(F), "grounded": len(F) - len(miss), "unmatched": miss}
    out["citations"] = {"cited": len(cited), "invalid": sorted(cited - valid)}
    return out


# ---------------------------------------------------------------- global view: communities
def communities() -> list[dict]:
    core = UG.subgraph([n for n, a in G.nodes(data=True) if a["type"] not in ("Posting",)])
    comms = nx.community.louvain_communities(core, seed=D.SEED, resolution=1.1)
    rows = []
    for i, c in enumerate(sorted(comms, key=len, reverse=True), 1):
        by: dict[str, list[str]] = {}
        for n in sorted(c, key=lambda n: -core.degree(n)):
            by.setdefault(G.nodes[n]["type"], []).append(G.nodes[n]["name"])
        rows.append({"community": i, "size": len(c),
                     "companies": ", ".join(by.get("Company", [])[:4]), "locations": ", ".join(by.get("Location", [])[:4]),
                     "roles": ", ".join(by.get("Role", [])[:4]), "skills": ", ".join(by.get("Skill", [])[:5]),
                     "signals": len(by.get("Signal", [])), "briefs": ", ".join(by.get("Brief", []))})
    return rows


# ---------------------------------------------------------------- pattern queries (openCypher shown, run in Python)
def _hubs(c):
    return {v for _, v, k in G.out_edges(nid("Company", c), keys=True) if k == "HAS_HUB"}


def _hires(c):
    return {v for _, v, k in G.out_edges(nid("Company", c), keys=True) if k == "HIRES"}


def _needs(r):
    return {v for _, v, k in G.out_edges(nid("Role", r), keys=True) if k == "NEEDS"}


def q_competitors(company: str) -> list[dict]:
    me_h, me_r = _hubs(company), _hires(company)
    rows = []
    for c in D.COMPANIES:
        o = c["company"]
        if o == company:
            continue
        h, r = me_h & _hubs(o), me_r & _hires(o)
        if h and r:
            rows.append({"competitor": o, "shared_hubs": ", ".join(sorted(G.nodes[x]["name"] for x in h)),
                         "shared_roles": ", ".join(sorted(G.nodes[x]["name"] for x in r)), "overlap": len(h) * len(r)})
    return sorted(rows, key=lambda r: -r["overlap"])


def q_reskill(src_role: str, dst_role: str) -> list[dict]:
    have, want = _needs(src_role), _needs(dst_role)
    rows = []
    for t in sorted(want - have):
        bridges = [G.nodes[s]["name"] for s in have if G.has_edge(s, t, "ADJACENT_TO") or G.has_edge(t, s, "ADJACENT_TO")]
        rows.append({"skill_to_learn": G.nodes[t]["name"], "bridge_from_current_skills": ", ".join(sorted(set(bridges))) or "(no direct bridge)",
                     "supply_gap_index": G.nodes[t].get("supply_gap_index")})
    return rows


def q_hub_signals(company: str) -> list[dict]:
    rows = []
    for loc in _hubs(company):
        for s, _, k in G.in_edges(loc, keys=True):
            if k != "AT":
                continue
            about = next(v for _, v, kk in G.out_edges(s, keys=True) if kk == "ABOUT")
            if G.nodes[about]["name"] == company:
                continue
            a = G.nodes[s]
            rows.append({"date": a["date"], "company": G.nodes[about]["name"], "location": G.nodes[loc]["name"],
                         "type": a["kind"], "signal": a["text"]})
    return sorted(rows, key=lambda r: r["date"], reverse=True)


def q_skill_path(a: str, b: str) -> list[str]:
    sk = UG.subgraph([n for n, x in G.nodes(data=True) if x["type"] == "Skill"])
    try:
        return [G.nodes[n]["name"] for n in nx.shortest_path(sk, nid("Skill", a), nid("Skill", b))]
    except nx.NetworkXNoPath:
        return []


PATTERNS = {
    "Competitors for the same talent": {
        "params": ["company"],
        "cypher": """MATCH (c:Company {name: $company})-[:HAS_HUB]->(l:Location)<-[:HAS_HUB]-(p:Company),
      (c)-[:HIRES]->(r:Role)<-[:HIRES]-(p)
RETURN p.name AS competitor, collect(DISTINCT l.name) AS shared_hubs,
       collect(DISTINCT r.name) AS shared_roles
ORDER BY size(shared_hubs) * size(shared_roles) DESC""",
        "fn": q_competitors},
    "Reskilling path between two roles": {
        "params": ["role", "role"],
        "cypher": """MATCH (b:Role {name: $to})-[:NEEDS]->(t:Skill)
WHERE NOT (:Role {name: $from})-[:NEEDS]->(t)
OPTIONAL MATCH (:Role {name: $from})-[:NEEDS]->(s:Skill)-[:ADJACENT_TO]-(t)
RETURN t.name AS skill_to_learn, collect(s.name) AS bridge_from_current_skills,
       t.supply_gap_index AS supply_gap_index""",
        "fn": q_reskill},
    "Competitor signals in my hub cities": {
        "params": ["company"],
        "cypher": """MATCH (c:Company {name: $company})-[:HAS_HUB]->(l:Location)<-[:AT]-(s:Signal)-[:ABOUT]->(o:Company)
WHERE o <> c
RETURN s.date, o.name, l.name, s.kind, s.text ORDER BY s.date DESC""",
        "fn": q_hub_signals},
    "Shortest skill adjacency path": {
        "params": ["skill", "skill"],
        "cypher": """MATCH p = shortestPath((a:Skill {name: $from})-[:ADJACENT_TO*..6]-(b:Skill {name: $to}))
RETURN [n IN nodes(p) | n.name] AS path""",
        "fn": q_skill_path},
}


def to_tables() -> dict[str, list[dict[str, Any]]]:
    """Node and edge tables, for the PuppyGraph kit (puppygraph/export.py)."""
    nodes: dict[str, list[dict]] = {}
    for n, a in G.nodes(data=True):
        row = {"id": n, **{k: v for k, v in a.items() if k != "type"}}
        nodes.setdefault(a["type"], []).append(row)
    edges: dict[str, list[dict]] = {}
    for i, (u, v, a) in enumerate(G.edges(data=True), 1):
        row = {"id": f"e{i}", "from_id": u, "to_id": v, **{k: x for k, x in a.items() if k not in ("rel",)}}
        edges.setdefault(a["rel"], []).append(row)
    return {"nodes": nodes, "edges": edges}
