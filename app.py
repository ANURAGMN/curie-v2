"""Curie v2: agentic talent intelligence on simulated data.

Google ADK multi-agent system + hybrid RAG (Gemini embeddings + BM25),
with an eval suite and production-style telemetry. Run: streamlit run app.py
"""
from __future__ import annotations

import os
import uuid

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Curie v2 · talent intelligence prototype", page_icon="◆", layout="wide")

# ---- secrets -> env before importing ADK (owner's key only; never accept viewer keys into a shared process)
for k in ("GOOGLE_API_KEY", "GOOGLE_GENAI_USE_VERTEXAI", "CURIE_MODEL", "CURIE_EMBED_MODEL", "CURIE_PRICE_IN_PER_M", "CURIE_PRICE_OUT_PER_M", "CURIE_MAX_QUERIES"):
    try:
        if k in st.secrets and not os.getenv(k):
            os.environ[k] = str(st.secrets[k])
    except Exception:
        pass

from curie import telemetry  # noqa: E402
from curie.agents import DEFAULT_MODEL, PROMPT_VERSION  # noqa: E402
from curie.data import COMPANIES, CORPUS_SUMMARY, DOCS, ROLES, SIGNALS, SKILLS, SUPPLY, public_locations  # noqa: E402
from curie.engine import PRICE_IN, PRICE_OUT, ask  # noqa: E402
from curie import llm  # noqa: E402
from curie import graph as kg  # noqa: E402
from curie import graph_eval  # noqa: E402
from curie.llm import backend  # noqa: E402
from curie.evals import CASES, expected, score  # noqa: E402
from curie.rag import Index, set_index  # noqa: E402

API_KEY = os.getenv("GOOGLE_API_KEY", "")
MAX_Q = int(os.getenv("CURIE_MAX_QUERIES", "40"))


@st.cache_resource(show_spinner="Building the retrieval index (embedding the corpus once)…")
def load_index() -> Index:
    return Index(API_KEY or None)


@st.cache_data(ttl=600, show_spinner="Checking which Gemini models have quota left…")
def model_health() -> list[dict]:
    return llm.probe_all()


INDEX = load_index()
set_index(INDEX)
ss = st.session_state
ss.setdefault("msgs", [])
ss.setdefault("used", 0)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### Curie v2")
    st.caption("Prototype on **simulated** data: fictional companies, simulated figures.")
    if API_KEY:
        health = model_health()
        llm.HEALTH.update({h["model"]: h for h in health})
    _models = llm.preferred_order()
    model = st.selectbox("Model", _models, index=0,
                         help="Ordered by live health: models with free-tier quota left come first. If one fails, Curie fails over to the next.")
    if API_KEY:
        with st.expander("Model health"):
            hdf = pd.DataFrame([llm.HEALTH.get(m, {"model": m, "status": "unknown"}) for m in _models])
            st.dataframe(hdf[[c for c in ["model", "status", "detail"] if c in hdf.columns]], hide_index=True, width="stretch",
                         column_config={"detail": st.column_config.TextColumn("detail", help="Error from the probe, if any")})
            if st.button("Re-check models", width="stretch"):
                model_health.clear()
                st.rerun()
    mode = st.radio("Mode", ["quick", "deep"], format_func={"quick": "Quick answer (1 agent)", "deep": "Deep Research (multi-agent)"}.get)
    st.divider()
    st.markdown("**Status**")
    st.caption(("Gemini key: set · " + backend() if API_KEY else "Gemini key: **missing**. Add GOOGLE_API_KEY in app secrets.")
               + f"  \nRetrieval: {INDEX.status}  \nCorpus: {CORPUS_SUMMARY['job_postings']} job postings, "
               f"{CORPUS_SUMMARY['brief_passages']} brief passages, {CORPUS_SUMMARY['methodology_notes']} methodology notes  \n"
               f"Prompt version: {PROMPT_VERSION}  \nCost rates (illustrative): ${PRICE_IN}/M in, ${PRICE_OUT}/M out  \n"
               f"Questions this session: {ss.used}/{MAX_Q}")
    if st.button("New chat", width="stretch"):
        ss.msgs = []
        st.rerun()

tab_start, tab_ask, tab_data, tab_rag, tab_graph, tab_eval, tab_tel, tab_about = st.tabs(
    ["Start here", "Ask Curie", "Data graph", "Corpus & retrieval", "GraphRAG", "Evals", "Telemetry", "How it works"])

with tab_start:
    st.markdown(open("GUIDE.md", encoding="utf-8").read() if os.path.exists("GUIDE.md") else "See README.md")


def run_and_log(q: str, md: str, source: str, history=None):
    qid = uuid.uuid4().hex[:12]
    res = ask(q, md, model, history)
    telemetry.log_query(res, qid, source)
    ss.used += 1
    return res, qid


def show_result(m: dict, i: int):
    res, qid = m["res"], m["qid"]
    if res.error:
        st.error(f"Run error: {res.error}")
    st.markdown(res.answer or "_No answer was produced._")
    for ch in res.charts:
        st.caption(ch["title"] + (f" ({ch['unit']})" if ch["unit"] else ""))
        st.bar_chart(pd.DataFrame({"label": ch["labels"], "value": ch["values"]}), x="label", y="value", horizontal=True)
    g, c = res.grounding, res.citations
    gtxt = f"{g['grounded']}/{g['figures']} figures grounded" if g.get("figures") else "no figures stated"
    st.caption(f"{res.mode} · {res.model} · {res.latency_ms/1000:.1f}s · {res.llm_calls} model calls · "
               f"{res.input_tokens + res.output_tokens:,} tokens · ~${res.cost_usd:.4f} · {gtxt} · "
               f"{len(c.get('cited', []))} citations" + (f" · **{len(c['fabricated'])} fabricated**" if c.get("fabricated") else ""))
    if g.get("unmatched"):
        st.caption("Unmatched figures (derived or ungrounded): " + ", ".join(g["unmatched"][:6]))
    if res.plan:
        with st.expander("Plan (planner agent)"):
            st.markdown(res.plan)
    with st.expander(f"Agent trace ({len(res.trace)} steps)"):
        st.dataframe(pd.DataFrame(res.trace)[["kind", "agent", "tool", "args", "ok", "ms", "detail"]] if res.trace else pd.DataFrame(),
                     hide_index=True, width="stretch")
    if res.passages:
        cited = set(c.get("cited", []))
        with st.expander(f"Sources: {len(res.passages)} passages retrieved ({res.retrieval_method})"):
            for p in sorted(res.passages.values(), key=lambda p: p["doc_id"] not in cited and p["doc_id"].split('#')[0] not in cited):
                mark = "cited" if p["doc_id"] in cited or p["doc_id"].split("#")[0] in cited else "retrieved"
                st.markdown(f"**[{p['doc_id']}]** {p['title']} · _{mark}_  \n{p['text']}")
    fb = st.feedback("thumbs", key=f"fb{i}")
    if fb is not None and m.get("fb") != fb:
        telemetry.feedback(qid, int(fb))
        m["fb"] = fb


# ---------------------------------------------------------------- Ask
with tab_ask:
    EX = [("deep", "Bengaluru or Warsaw for a 25-person GenAI Engineer team, and what will each cost per year?"),
          ("quick", "What does a 20-person ML Engineer team in Hyderabad cost in its first year?"),
          ("quick", "Which company is hiring a Pricing Analyst in Kraków, and what does the posting ask for?"),
          ("quick", "What do analysts say about retaining GenAI engineers in Bengaluru?"),
          ("deep", "Which roles will be hardest to hire next year, and where should we source them now?"),
          ("quick", "What's the Data Engineer talent pool in Mumbai?")]
    st.markdown("#### Ask a workforce question")
    cols = st.columns(3)
    pick = None
    for j, (md, q) in enumerate(EX):
        if cols[j % 3].button(f"{'Deep' if md == 'deep' else 'Quick'} · {q}", key=f"ex{j}", width="stretch"):
            pick = (md, q)
    for i, m in enumerate(ss.msgs):
        with st.chat_message(m["role"]):
            if m["role"] == "user":
                st.markdown(m["content"])
            else:
                show_result(m, i)
    typed = st.chat_input("Ask about talent, locations, skills, peers or postings…")
    q, md = (pick[1], pick[0]) if pick else (typed, mode)
    if q:
        if not API_KEY:
            st.error("No Gemini API key configured. Add GOOGLE_API_KEY to the app's secrets.")
        elif ss.used >= MAX_Q:
            st.warning(f"This demo allows {MAX_Q} questions per session.")
        else:
            history = [{"role": x["role"], "content": x["content"] if x["role"] == "user" else x["res"].answer} for x in ss.msgs]
            ss.msgs.append({"role": "user", "content": q})
            with st.chat_message("user"):
                st.markdown(q)
            with st.chat_message("assistant"):
                with st.spinner("Deep Research: planner → researcher (4 specialists) → writer…" if md == "deep" else "Curie is working…"):
                    res, qid = run_and_log(q, md, "chat", history)
            ss.msgs.append({"role": "assistant", "content": res.answer, "res": res, "qid": qid})
            st.rerun()

# ---------------------------------------------------------------- Data graph
with tab_data:
    st.caption("The structured data Curie's function tools read. Simulated.")
    role = st.selectbox("Role", ROLES)
    st.markdown("**Talent supply by location**")
    st.dataframe(pd.DataFrame([s for s in SUPPLY if s["role"] == role]).sort_values("talent_pool", ascending=False),
                 hide_index=True, width="stretch")
    c1, c2 = st.columns(2)
    c1.markdown("**Skills**")
    c1.dataframe(pd.DataFrame(SKILLS), hide_index=True, width="stretch")
    c2.markdown("**Locations**")
    c2.dataframe(pd.DataFrame(public_locations()), hide_index=True, width="stretch")
    st.markdown("**Peer companies (fictional)**")
    st.dataframe(pd.DataFrame(COMPANIES).astype({"hubs": str, "top_hiring_roles": str}), hide_index=True, width="stretch")
    st.markdown("**Signals**")
    st.dataframe(pd.DataFrame(SIGNALS), hide_index=True, width="stretch")

# ---------------------------------------------------------------- Corpus & retrieval
with tab_rag:
    st.caption(f"Retrieval: {INDEX.status}. Test the retriever directly; ranks show what each method contributed before fusion.")
    if INDEX.method == "bm25" and API_KEY and st.button("Rebuild embeddings", help="Retries embedding the corpus, e.g. after a quota limit resets."):
        load_index.clear()
        st.rerun()
    c1, c2, c3 = st.columns([3, 1, 1])
    rq = c1.text_input("Search the corpus", "GenAI engineer retention Bengaluru")
    dt = c2.selectbox("Type", ["", "job_posting", "analyst_brief", "methodology"])
    k = c3.slider("k", 1, 10, 6)
    if rq:
        hits = INDEX.search(rq, k=k, doc_type=dt)
        st.markdown(f"Method used: **{hits['method']}**")
        st.dataframe(pd.DataFrame(hits["passages"])[["doc_id", "doc_type", "title", "bm25_rank", "dense_rank", "text"]] if hits["passages"] else pd.DataFrame(),
                     hide_index=True, width="stretch")
    with st.expander(f"Browse all {len(DOCS)} documents"):
        st.dataframe(pd.DataFrame(DOCS)[["doc_id", "doc_type", "title", "company", "role", "location", "date", "text"]],
                     hide_index=True, width="stretch")

# ---------------------------------------------------------------- GraphRAG
GRAPH_EXAMPLES = [
    "Which companies compete with Transitly for GenAI engineers in Bengaluru?",
    "Who is hiring a Pricing Analyst in Kraków, and what do they pay?",
    "What happened in Bengaluru in October 2026?",
    "How could a Data Scientist move into Product Manager work, and which skills bridge the gap?",
    "What is Kestrel Cloud doing in Hyderabad, and how does it affect Cloud Security Engineer hiring there?",
    "Is Mumbai a good place to hire DevOps / SRE engineers?",
]
GRAPH_METHODS = {"Hybrid relevance scoring (recommended)": "hybrid", "PPR baseline (previous method)": "ppr"}
HOW_IT_WORKS = r"""
Every question goes through the same nine steps. Steps 1–9 take tens of milliseconds and use at most one embedding call; only
the answer itself uses the LLM.

| Step | What happens | Example: *"Which companies compete with Transitly for GenAI engineers in Bengaluru?"* |
|---|---|---|
| 1. Parse | Match names to graph entities (no LLM); detect the **intent** (what kind of node the answer is made of) and any **time window** | Entities: Transitly, GenAI Engineer, Bengaluru · intent: *company* · time: none, so prefer recent |
| 2. Traverse | Keep nodes within **2 hops** of any entity | 175 of 176 nodes (this graph is small and dense) |
| 3. Bridges | Nodes with a direct, specific link to **2+ entities**. For "which companies" only Company bridges count; the blanket SUPPLY_IN relation is ignored | Meridian AI, FareWise Labs (each HIRES GenAI Engineer and HAS_HUB Bengaluru) |
| 4. Candidates | Every **evidence unit** in reach: one per posting, signal and brief (with all its links), one per structural edge (hub, hiring, skill, supply), one profile per entity | ≈400 units |
| 5. Hard filters | Rules, not scores: dated evidence outside an asked time window is dropped | "in October 2026" keeps only October evidence |
| 6. Score | Four scores per unit, each 0–1 (below) | |
| 7. Combine | Weighted sum | |
| 8. Rank | Sort by final score | The poaching signal ranks #1 |
| 9. Select | Keep units above the threshold, capped at top-K (never fewer than 8), plus a fixed coverage fact; number them [F1]…[Fn] | The LLM answers only from these and cites them |

**The score**
"""
SCORE_TERMS = """
| Term | Formula | What it rewards |
|---|---|---|
| **Semantic** | cosine(question embedding, unit embedding), min-max scaled over the candidates. Falls back to BM25 keyword match if embeddings are unavailable | Wording that matches the question |
| **Graph** | average over the question's entities of e<sup>−λ·hops</sup> (λ = 0.5: 0 hops → 1.0, 1 → 0.61, 2 → 0.37) | Evidence close to *all* the entities |
| **Temporal** | No time asked: freshness 0.5<sup>age ÷ half-life</sup> (180 days). Time asked: 1 inside the window, decaying outside it (30-day half-life). Undated snapshot facts: 0.5 | Recent, or on-period, evidence |
| **Bridge** | 1 if the unit involves a bridge node (or, for questions about the named entities themselves, directly links two of them), else 0 | Multi-hop evidence that connects the entities |

The first three terms follow the relevance-scoring approach (semantic + graph + temporal). The **bridge** term is added
because, for questions that connect several entities, the answer is often a node *between* them: "Meridian AI has a hub in
Bengaluru" matches the question's wording poorly and sits no closer than a non-competitor, but it links two of the entities.
With one entity there are no bridges, so its weight is shared across the other three. Weights are starting values, tuned
against the retrieval eval below, not universal defaults. A high score means *worth showing the model*, not *proof*.
"""


@st.cache_data
def graph_communities():
    return kg.communities()


@st.cache_resource(show_spinner=False)
def fact_embedder() -> dict:
    """Builds the evidence-unit embeddings in a background thread, so no question ever waits for them."""
    import threading
    holder = {"fe": None, "status": "BM25 keyword match (no Gemini key)"}
    if API_KEY:
        holder["status"] = "BM25 keyword match (Gemini embeddings still building in the background)"

        def run():
            try:
                holder["fe"] = kg.FactEmbeddings()
                holder["status"] = holder["fe"].status
            except Exception as e:  # noqa: BLE001
                holder["status"] = f"BM25 keyword match (embedding failed: {type(e).__name__}: {str(e)[:100]})"
        threading.Thread(target=run, daemon=True).start()
    return holder


def load_fact_embeddings():
    h = fact_embedder()
    return h["fe"], h["status"]


def graph_settings() -> tuple[dict, dict]:
    with st.expander("Scoring settings"):
        st.caption("Weights are normalised to sum to 1. Change them and ask again to see the ranking move.")
        c = st.columns(4)
        w = {"semantic": c[0].slider("Semantic weight", 0.0, 1.0, kg.DEFAULT_WEIGHTS["semantic"], 0.05),
             "graph": c[1].slider("Graph weight", 0.0, 1.0, kg.DEFAULT_WEIGHTS["graph"], 0.05),
             "temporal": c[2].slider("Temporal weight", 0.0, 1.0, kg.DEFAULT_WEIGHTS["temporal"], 0.05),
             "bridge": c[3].slider("Bridge weight", 0.0, 1.0, kg.DEFAULT_WEIGHTS["bridge"], 0.05)}
        d = st.columns(4)
        p = {"lam": d[0].slider("λ (distance decay)", 0.1, 2.0, kg.DEFAULT_PARAMS["lam"], 0.1),
             "half_life_days": d[1].slider("Freshness half-life (days)", 30, 720, kg.DEFAULT_PARAMS["half_life_days"], 30),
             "top_k": d[2].slider("Top-K", 5, 60, kg.DEFAULT_PARAMS["top_k"], 5),
             "min_score": d[3].slider("Minimum score", 0.0, 1.0, kg.DEFAULT_PARAMS["min_score"], 0.05)}
    return w, p


with tab_graph:
    fact_embedder()  # start building evidence embeddings as soon as the page loads
    gs = kg.stats()
    st.caption("The same simulated data as a property graph. Vector RAG finds passages that *sound* like the question; "
               "GraphRAG follows *relationships* (company → hub → city, role → skill → adjacent skill) and scores every piece "
               "of evidence on four signals before the LLM sees it. Built with networkx in-process; the same schema runs on "
               "PuppyGraph (see `puppygraph/` in the repo).")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Nodes", gs["nodes"])
    m2.metric("Edges", gs["edges"])
    m3.metric("Evidence units", len(kg.UNITS))
    m4.metric("Edge types", len(gs["edge_types"]))
    with st.expander("How GraphRAG retrieves evidence: steps and scoring", expanded=False):
        st.markdown(HOW_IT_WORKS)
        st.latex(r"\text{Score} = w_s S_{\text{semantic}} + w_g S_{\text{graph}} + w_t S_{\text{temporal}} + w_b S_{\text{bridge}}"
                 r"\qquad (0.40,\ 0.25,\ 0.15,\ 0.20)")
        st.markdown(SCORE_TERMS, unsafe_allow_html=True)
    with st.expander("Graph schema"):
        c1, c2 = st.columns(2)
        c1.dataframe(pd.DataFrame(gs["node_types"].items(), columns=["node label", "count"]), hide_index=True, width="stretch")
        c2.dataframe(pd.DataFrame(gs["edge_types"].items(), columns=["edge label", "count"]), hide_index=True, width="stretch")
        st.code("(Company)-[:HQ_IN|HAS_HUB {headcount}]->(Location)    (Company)-[:HIRES]->(Role)\n"
                "(Role)-[:SUPPLY_IN {talent_pool, median_salary_usd, attrition_pct, ...}]->(Location)\n"
                "(Role)-[:NEEDS]->(Skill)-[:ADJACENT_TO]-(Skill)\n"
                "(Company)-[:POSTED]->(Posting)-[:FOR_ROLE]->(Role)   (Posting)-[:LOCATED_IN]->(Location)   (Posting)-[:REQUIRES]->(Skill)\n"
                "(Signal)-[:ABOUT]->(Company)   (Signal)-[:TARGETS]->(Company)   (Signal)-[:AT]->(Location)\n"
                "(Brief)-[:COVERS]->(Role|Location)", language="text")
        st.caption("TARGETS edges come from the signal text: a company named in a signal (e.g. 'hiring GenAI engineers away "
                   "from Transitly') is linked to it, so the evidence is reachable from that company.")

    st.markdown("#### Ask the graph")

    def _pick_example():
        if ss.g_ex != "(type your own)":
            ss.g_q = ss.g_ex

    ss.setdefault("g_q", GRAPH_EXAMPLES[0])
    st.selectbox("Example", ["(type your own)"] + GRAPH_EXAMPLES, key="g_ex", on_change=_pick_example)
    gq = st.text_input("Question", key="g_q")
    gm = GRAPH_METHODS[st.radio("Retrieval method", list(GRAPH_METHODS), horizontal=True)]
    weights, params = graph_settings() if gm == "hybrid" else (None, None)
    cc1, cc2 = st.columns([1, 3])
    compare = cc2.checkbox("Also answer with vector RAG (Quick mode) for comparison", value=False,
                           help="Uses one more question from your session allowance.")
    if cc1.button("Ask GraphRAG", type="primary", disabled=not gq):
        if ss.used >= MAX_Q:
            st.warning("Session question limit reached.")
        else:
            if gm == "hybrid":
                fe, fe_status = load_fact_embeddings()
                ctx = kg.retrieve_hybrid(gq, weights=weights, params=params, emb=fe)
                ctx["semantic_status"] = fe_status if (fe is None or ctx.get("semantic_method") == "embeddings") else \
                    "BM25 keyword match (the question's embedding call failed, e.g. quota)"
            else:
                ctx = {**kg.retrieve(gq), "method": "ppr"}
            out = kg.answer(gq, ctx, [model] + [m for m in llm.preferred_order() if m != model]) if API_KEY else \
                {"answer": "No Gemini key set: showing the retrieved evidence only.", "model": None, "ms": 0}
            qid = uuid.uuid4().hex[:12]
            telemetry.log_graph(qid, gq, ctx, out)
            ss.used += 1
            ss.g_last = {"q": gq, "ctx": ctx, "out": out}
            if compare and ss.used < MAX_Q:
                ss.g_last["rag"] = run_and_log(gq, "quick", "graphrag-compare")
    last = ss.get("g_last")
    if last:
        ctx, out = last["ctx"], last["out"]
        name = lambda n: kg.G.nodes[n]["name"]  # noqa: E731
        cols = st.columns(2) if "rag" in last else [st.container()]
        with cols[0]:
            st.markdown(f"**GraphRAG answer** · {'hybrid relevance scoring' if ctx.get('method') == 'hybrid' else 'PPR baseline'}")
            st.markdown(out["answer"])
            g, c = out.get("grounding", {}), out.get("citations", {})
            if out.get("model"):
                st.caption(f"{out['model']} · retrieval {ctx['ms']} ms + generation {out['ms']/1000:.1f}s · "
                           f"{out['tokens_in'] + out['tokens_out']:,} tokens · ~${out['cost_usd']:.4f} · "
                           + (f"{g['grounded']}/{g['figures']} figures grounded" if g.get("figures") else "no figures stated")
                           + f" · {c.get('cited', 0)} facts cited" + (f" · **invalid: {', '.join(c['invalid'])}**" if c.get("invalid") else ""))
            if g.get("unmatched"):
                st.caption("Unmatched figures: " + ", ".join(g["unmatched"][:6]))
            for fb in out.get("fallbacks", []):
                st.caption(f"Skipped {fb['model']} (quota or busy), failed over.")
        if "rag" in last:
            with cols[1]:
                st.markdown("**Vector RAG answer (Quick mode)**")
                res, _ = last["rag"]
                st.markdown(res.answer or "_No answer._")
                gg = res.grounding
                st.caption(f"{res.model} · {res.latency_ms/1000:.1f}s · {res.input_tokens + res.output_tokens:,} tokens · "
                           + (f"{gg['grounded']}/{gg['figures']} figures grounded" if gg.get("figures") else "no figures stated"))

        st.markdown("##### How this answer was retrieved")
        if ctx.get("method") == "hybrid":
            pq, cn = ctx["parsed"], ctx["counts"]
            a1, a2, a3 = st.columns(3)
            a1.markdown("**1 · Entities**  \n" + (", ".join(f"{name(n)} ({kg.G.nodes[n]['type']})" for n in ctx["seeds"]) or "none found"))
            a2.markdown(f"**1 · Intent**  \n{pq['intent']}" + (f" (answer is a {pq['target_type']})" if pq["target_type"] else ""))
            a3.markdown(f"**1 · Time**  \n{pq['time']['label']}")
            if ctx["seeds"]:
                st.markdown(f"**2–5 · Scope and candidates:** {cn['graph_nodes']} nodes → {cn['nodes_in_scope']} within "
                            f"{ctx['params']['max_hops']} hops → {cn['candidates']} evidence units → {cn['after_filters']} after "
                            f"hard filters → **{cn['selected']} selected** (+ coverage fact)")
                st.markdown("**3 · Bridges:** " + (", ".join(f"{name(b)} ({kg.G.nodes[b]['type']})" for b in ctx["bridge_used"][:10])
                                                     if ctx["bridge_used"] else "none (one entity, or nothing links two of them)")
                            + ("" if len(ctx["bridge_used"]) == len(ctx["bridges"]) else
                               f"  \n<span style='color:gray'>Other bridges not used for this intent: "
                               f"{', '.join(name(b) for b in ctx['bridges'] if b not in ctx['bridge_used'])[:200]}</span>"),
                            unsafe_allow_html=True)
                we = ctx["weights_effective"]
                st.markdown(f"**6–8 · Scores** · semantic via {ctx.get('semantic_status', ctx.get('semantic_method'))} · "
                            f"weights used: semantic {we['semantic']:.2f}, graph {we['graph']:.2f}, temporal {we['temporal']:.2f}, "
                            f"bridge {we['bridge']:.2f}")
                top = pd.DataFrame(ctx["scored"][:40])
                top["selected"] = top["rank"] <= cn["selected"]
                st.dataframe(top[["rank", "score", "semantic", "graph", "temporal", "bridge", "selected", "text", "src"]],
                             hide_index=True, width="stretch", height=380,
                             column_config={"score": st.column_config.ProgressColumn("score", min_value=0, max_value=1, format="%.3f"),
                                            "text": st.column_config.TextColumn("evidence", width="large")})
                st.caption("Top 40 of all candidates. Rows marked *selected* went to the model, numbered F1, F2… in this order.")
        else:
            st.markdown("**Entities:** " + (", ".join(f"{name(n)} ({kg.G.nodes[n]['type']})" for n in ctx["seeds"]) or "none")
                        + "  \n**Method:** personalized PageRank from the entities ranks the neighbourhood; nodes touching 2+ "
                          "entities are kept first; each edge between kept nodes becomes a fact.")
            if ctx.get("bridges"):
                st.markdown("**Bridge nodes:** " + ", ".join(name(n) for n in ctx["bridges"][:12]))
        for pth in ctx.get("paths", []):
            st.caption("Path between entities: " + " → ".join(name(n) for n in pth))
        if ctx["nodes"]:
            st.markdown("**Evidence subgraph** (black outline: question entities; red edges: shortest paths between them)")
            st.graphviz_chart(kg.dot(ctx["nodes"], ctx["seeds"], ctx["paths"]), width="stretch")
        with st.expander(f"9 · Evidence sent to the model ({len(ctx['facts'])} facts)"):
            st.dataframe(pd.DataFrame(ctx["facts"])[["id", "text", "src"]] if ctx["facts"] else pd.DataFrame(),
                         hide_index=True, width="stretch")

    st.markdown("#### Retrieval evaluation")
    st.caption("Did the right evidence reach the top K, before any LLM is involved? Each test question lists the evidence a "
               "good answer needs; the same questions run through each method. Precision@K: share of the top K that is "
               "relevant. Recall@K: share of the needed evidence found. MRR: 1 ÷ rank of the first relevant item. "
               "nDCG@K: are the needed items near the top. No LLM calls; with a Gemini key, one embedding call per question.")
    e1, e2 = st.columns([1, 3])
    k_eval = e2.slider("K", 5, 25, 10, 5, key="g_eval_k")
    if e1.button("Run retrieval eval"):
        fe, fe_status = load_fact_embeddings()
        ss.g_eval = {"k": k_eval, "res": graph_eval.evaluate(k=k_eval, emb=fe), "semantic": fe_status}
    if ss.get("g_eval"):
        ev = ss.g_eval
        st.dataframe(pd.DataFrame([{"method": m, **v["mean"]} for m, v in ev["res"].items()]).rename(
            columns=lambda c: c.replace("@K", f"@{ev['k']}")), hide_index=True, width="stretch")
        st.caption(f"Semantic term computed with: {ev['semantic']}. Six labelled questions: indicative, not a benchmark.")
        pick = st.selectbox("Per-question results for", list(ev["res"]))
        st.dataframe(pd.DataFrame(ev["res"][pick]["cases"]).assign(missing=lambda d: d["missing"].map(lambda x: "; ".join(x) or "–")),
                     hide_index=True, width="stretch")
    with st.expander("Test questions and the evidence each one needs"):
        st.dataframe(pd.DataFrame([{"id": c["id"], "question": c["question"], "needs": " · ".join(c["needs"])}
                                   for c in graph_eval.CASES]), hide_index=True, width="stretch")

    st.markdown("#### Pattern queries (openCypher)")
    st.caption("Questions with a known shape don't need scoring: run them as exact graph queries. The openCypher shown is "
               "what you would run on PuppyGraph; here the same traversal runs in Python over the in-memory graph.")
    pname = st.selectbox("Pattern", list(kg.PATTERNS))
    pat = kg.PATTERNS[pname]
    companies = [c["company"] for c in COMPANIES]
    skills = [s["skill"] for s in SKILLS]
    if pat["params"] == ["company"]:
        args = [st.selectbox("Company", companies, key="p_co")]
    elif pat["params"] == ["role", "role"]:
        a1, a2 = st.columns(2)
        args = [a1.selectbox("From role", ROLES, index=ROLES.index("Data Scientist"), key="p_r1"),
                a2.selectbox("To role", ROLES, index=ROLES.index("Product Manager"), key="p_r2")]
    else:
        a1, a2 = st.columns(2)
        args = [a1.selectbox("From skill", skills, index=skills.index("Kubernetes"), key="p_s1"),
                a2.selectbox("To skill", skills, index=skills.index("LLM Evaluation"), key="p_s2")]
    st.code(pat["cypher"], language="cypher")
    rows = pat["fn"](*args)
    if rows and isinstance(rows[0], str):
        st.success(" → ".join(rows))
    elif rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    else:
        st.info("No matches.")

    st.markdown("#### Global view: communities")
    st.caption("Louvain community detection over companies, locations, roles, skills, signals and briefs: clusters of the "
               "market that move together. Summaries are built from the graph, so they cost no model calls.")
    st.dataframe(pd.DataFrame(graph_communities()), hide_index=True, width="stretch")

# ---------------------------------------------------------------- Evals
with tab_eval:
    st.markdown(f"#### Eval suite · {len(CASES)} cases")
    st.caption("Expectations are computed from the data graph. Each run is stored, so you can compare models and prompt versions.")
    st.dataframe(pd.DataFrame([{"id": c.id, "category": c.category, "mode": c.mode, "question": c.question,
                                "expected": " | ".join(expected(c))} for c in CASES]), hide_index=True, width="stretch")
    c1, c2 = st.columns([2, 1])
    label = c1.text_input("Run label", f"{PROMPT_VERSION} · {model}")
    sel = c2.multiselect("Cases (empty = all)", [c.id for c in CASES])
    if st.button("Run eval", type="primary", disabled=not API_KEY):
        todo = [c for c in CASES if not sel or c.id in sel]
        run_id, rows, bar = uuid.uuid4().hex[:10], [], st.progress(0.0, "Starting…")
        for n, c in enumerate(todo, 1):
            bar.progress((n - 1) / len(todo), f"{c.id}: {c.question[:70]}")
            res, qid = run_and_log(c.question, c.mode, "eval")
            sc = score(c, res)
            telemetry.log_eval(run_id, label, c, sc, res, qid)
            rows.append({"id": c.id, "category": c.category, "passed": sc["passed"],
                         "failed checks": ", ".join(k for k, ok in sc["checks"] if not ok),
                         "grounding": res.grounding.get("rate"), "latency_s": res.latency_ms / 1000, "cost_usd": res.cost_usd,
                         "answer": res.answer[:300]})
        bar.progress(1.0, "Done")
        df = pd.DataFrame(rows)
        st.metric("Pass rate", f"{df.passed.mean():.0%}", help=f"{int(df.passed.sum())} of {len(df)} cases")
        st.dataframe(df, hide_index=True, width="stretch")
    st.markdown("**Run history: compare models and prompt versions**")
    try:
        st.dataframe(telemetry.read_sql("""SELECT label, model, prompt_version, MIN(ts) AS started, COUNT(*) AS cases,
            ROUND(AVG(passed)*100,1) AS pass_pct, ROUND(AVG(grounding_rate)*100,1) AS grounding_pct,
            ROUND(AVG(latency_ms)/1000.0,1) AS avg_latency_s, ROUND(AVG(cost_usd),5) AS avg_cost_usd
            FROM eval_results GROUP BY run_id ORDER BY started DESC"""), hide_index=True, width="stretch")
        piv = telemetry.read_sql("SELECT label, case_id, passed FROM eval_results")
        if len(piv):
            st.dataframe(piv.pivot_table(index="case_id", columns="label", values="passed", aggfunc="last"), width="stretch")
    except Exception as e:
        st.caption(f"No eval runs yet ({e.__class__.__name__}).")

# ---------------------------------------------------------------- Telemetry
with tab_tel:
    try:
        q = telemetry.read_sql("SELECT * FROM queries")
    except Exception:
        q = pd.DataFrame()
    if q.empty:
        st.info("No queries logged yet. Ask Curie something or run the eval suite.")
    else:
        k = st.columns(4)
        k[0].metric("Queries", len(q))
        k[1].metric("Error rate", f"{(q.error.fillna('') != '').mean():.1%}")
        k[2].metric("Empty-answer rate", f"{q.empty_answer.mean():.1%}")
        k[3].metric("Abstain rate", f"{q.abstained.mean():.1%}", help="Answers that say the data doesn't cover the question")
        k = st.columns(4)
        k[0].metric("p50 / p95 latency", f"{q.latency_ms.median()/1000:.1f}s / {q.latency_ms.quantile(.95)/1000:.1f}s")
        k[1].metric("Avg cost / query", f"${q.cost_usd.mean():.4f}")
        k[2].metric("Avg grounding", f"{q.grounding_rate.dropna().mean():.0%}" if q.grounding_rate.notna().any() else "n/a")
        fbq = q.feedback.dropna()
        k[3].metric("Thumbs-up rate", f"{fbq.mean():.0%}" if len(fbq) else "n/a", help=f"{len(fbq)} rated answers")
        st.markdown("**By mode and model**")
        st.dataframe(telemetry.read_sql("""SELECT mode, model, COUNT(*) n, ROUND(AVG(latency_ms)/1000.0,1) avg_latency_s,
            ROUND(AVG(cost_usd),5) avg_cost_usd, ROUND(AVG(input_tokens+output_tokens)) avg_tokens, ROUND(AVG(llm_calls),1) avg_model_calls,
            ROUND(AVG(tool_calls),1) avg_tool_calls, ROUND(AVG(grounding_rate)*100,1) grounding_pct,
            SUM(fabricated_citations) fabricated_citations FROM queries GROUP BY mode, model"""), hide_index=True, width="stretch")
        st.markdown("**Recent queries**")
        st.dataframe(q.sort_values("ts", ascending=False)[["ts", "source", "mode", "question", "latency_ms", "cost_usd", "grounding_rate",
                     "empty_answer", "abstained", "error", "feedback"]].head(50), hide_index=True, width="stretch")
    st.markdown("**SQL console** (read-only: tables `queries`, `tool_calls`, `eval_results`)")
    presets = {
        "Tool error rate by tool": "SELECT tool, COUNT(*) calls, ROUND(100.0*SUM(ok=0)/COUNT(*),1) error_pct, ROUND(AVG(ms)) avg_ms FROM tool_calls WHERE kind='tool' GROUP BY tool ORDER BY calls DESC",
        "Slowest queries": "SELECT question, mode, latency_ms, llm_calls, tool_calls FROM queries ORDER BY latency_ms DESC LIMIT 10",
        "Ungrounded answers": "SELECT question, figures, grounded_figures, grounding_rate FROM queries WHERE grounding_rate < 0.8 ORDER BY ts DESC",
        "Eval failures": "SELECT label, case_id, checks FROM eval_results WHERE passed=0 ORDER BY ts DESC",
        "Thumbs-down answers": "SELECT question, answer FROM queries WHERE feedback=0",
    }
    p = st.selectbox("Preset", list(presets))
    sql = st.text_area("SQL", presets[p], height=90)
    if st.button("Run SQL"):
        try:
            st.dataframe(telemetry.read_sql(sql), hide_index=True, width="stretch")
        except Exception as e:
            st.error(str(e))

# ---------------------------------------------------------------- About
with tab_about:
    st.markdown(open("ARCHITECTURE.md", encoding="utf-8").read() if os.path.exists("ARCHITECTURE.md") else "See README.md")
