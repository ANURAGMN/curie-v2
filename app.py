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
    "Who is hiring a Pricing Analyst in Kraków, and what do they pay?",
    "Which companies compete with Transitly for GenAI engineers in Bengaluru?",
    "How could a Data Scientist move into Product Manager work, and which skills bridge the gap?",
    "What is Kestrel Cloud doing in Hyderabad, and how does it affect Cloud Security Engineer hiring there?",
    "Is Mumbai a good place to hire DevOps / SRE engineers?",
]


@st.cache_data
def graph_communities():
    return kg.communities()


with tab_graph:
    gs = kg.stats()
    st.caption("Same simulated data, modeled as a property graph. Vector RAG finds passages that *sound* similar; GraphRAG follows "
               "*relationships* (company → hub → talent pool, role → skill → adjacent skill), so multi-hop questions get the "
               "connecting facts. Built with networkx in-process; the same schema runs on PuppyGraph (see `puppygraph/` in the repo).")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Nodes", gs["nodes"])
    m2.metric("Edges", gs["edges"])
    m3.metric("Node types", len(gs["node_types"]))
    m4.metric("Edge types", len(gs["edge_types"]))
    with st.expander("Graph schema"):
        c1, c2 = st.columns(2)
        c1.dataframe(pd.DataFrame(gs["node_types"].items(), columns=["node label", "count"]), hide_index=True, width="stretch")
        c2.dataframe(pd.DataFrame(gs["edge_types"].items(), columns=["edge label", "count"]), hide_index=True, width="stretch")
        st.code("(Company)-[:HQ_IN|HAS_HUB {headcount}]->(Location)    (Company)-[:HIRES]->(Role)\n"
                "(Role)-[:SUPPLY_IN {talent_pool, median_salary_usd, attrition_pct, ...}]->(Location)\n"
                "(Role)-[:NEEDS]->(Skill)-[:ADJACENT_TO]-(Skill)\n"
                "(Company)-[:POSTED]->(Posting)-[:FOR_ROLE]->(Role)   (Posting)-[:LOCATED_IN]->(Location)   (Posting)-[:REQUIRES]->(Skill)\n"
                "(Signal)-[:ABOUT]->(Company)   (Signal)-[:AT]->(Location)   (Brief)-[:COVERS]->(Role|Location)", language="text")

    st.markdown("#### Ask the graph")
    def _pick_example():
        if ss.g_ex != "(type your own)":
            ss.g_q = ss.g_ex

    ss.setdefault("g_q", GRAPH_EXAMPLES[0])
    st.selectbox("Example", ["(type your own)"] + GRAPH_EXAMPLES, key="g_ex", on_change=_pick_example)
    gq = st.text_input("Question", key="g_q")
    cc1, cc2 = st.columns([1, 3])
    compare = cc2.checkbox("Also answer with vector RAG (Quick mode) for comparison", value=False,
                           help="Uses one more question from your session allowance.")
    if cc1.button("Ask GraphRAG", type="primary", disabled=not gq):
        if ss.used >= MAX_Q:
            st.warning("Session question limit reached.")
        else:
            ctx = kg.retrieve(gq)
            out = kg.answer(gq, ctx, [model] + [m for m in llm.preferred_order() if m != model]) if API_KEY else \
                {"answer": "No Gemini key set: showing retrieved graph facts only.", "model": None, "ms": 0}
            qid = uuid.uuid4().hex[:12]
            telemetry.log_graph(qid, gq, ctx, out)
            ss.used += 1
            ss.g_last = {"q": gq, "ctx": ctx, "out": out}
            if compare and ss.used < MAX_Q:
                ss.g_last["rag"] = run_and_log(gq, "quick", "graphrag-compare")
    last = ss.get("g_last")
    if last:
        ctx, out = last["ctx"], last["out"]
        left, right = st.columns([3, 2]) if "rag" not in last else st.columns(2)
        with left:
            st.markdown("**GraphRAG answer**")
            st.markdown(out["answer"])
            g, c = out.get("grounding", {}), out.get("citations", {})
            if out.get("model"):
                st.caption(f"graphrag · {out['model']} · retrieval {ctx['ms']} ms + generation {out['ms']/1000:.1f}s · "
                           f"{out['tokens_in'] + out['tokens_out']:,} tokens · ~${out['cost_usd']:.4f} · "
                           + (f"{g['grounded']}/{g['figures']} figures grounded" if g.get("figures") else "no figures stated")
                           + f" · {c.get('cited', 0)} facts cited" + (f" · **invalid: {', '.join(c['invalid'])}**" if c.get("invalid") else ""))
            if g.get("unmatched"):
                st.caption("Unmatched figures: " + ", ".join(g["unmatched"][:6]))
            for fb in out.get("fallbacks", []):
                st.caption(f"Skipped {fb['model']} (quota or busy), failed over.")
        if "rag" in last:
            with right:
                st.markdown("**Vector RAG answer (Quick mode)**")
                res, _ = last["rag"]
                st.markdown(res.answer or "_No answer._")
                gg = res.grounding
                st.caption(f"{res.model} · {res.latency_ms/1000:.1f}s · {res.input_tokens + res.output_tokens:,} tokens · "
                           + (f"{gg['grounded']}/{gg['figures']} figures grounded" if gg.get("figures") else "no figures stated"))
        else:
            with right:
                st.markdown("**Linked entities**")
                st.write(", ".join(kg.G.nodes[n]["name"] + f" ({kg.G.nodes[n]['type']})" for n in ctx["seeds"]) or "none")
                if ctx.get("bridges"):
                    st.markdown("**Bridge nodes** (touch 2+ entities)")
                    st.write(", ".join(kg.G.nodes[n]["name"] for n in ctx["bridges"][:12]))
                for p in ctx["paths"]:
                    st.caption("Path: " + " → ".join(kg.G.nodes[n]["name"] for n in p))
        if ctx["nodes"]:
            st.markdown("**Retrieved subgraph** (black outline: linked entities; red edges: paths between them)")
            st.graphviz_chart(kg.dot(ctx["nodes"], ctx["seeds"], ctx["paths"]), width="stretch")
        with st.expander(f"Graph facts sent to the model ({len(ctx['facts'])})"):
            st.dataframe(pd.DataFrame(ctx["facts"])[["id", "text", "src"]] if ctx["facts"] else pd.DataFrame(),
                         hide_index=True, width="stretch")

    st.markdown("#### Pattern queries (openCypher)")
    st.caption("Questions that are hard for vector search but natural for a graph. The openCypher shown is what you would run "
               "on PuppyGraph; here the same traversal runs in Python over the in-memory graph.")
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
    st.caption("Louvain community detection over companies, locations, roles, skills, signals and briefs. This is the "
               "'global search' half of GraphRAG: clusters of the market that move together. Summaries are built from the graph, so they cost no model calls.")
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
