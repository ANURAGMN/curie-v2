# Curie v2: agentic talent intelligence (prototype)

My own version of Draup's Curie: a workforce-intelligence agent that answers hiring, location and skills questions from a talent data graph, shows its work, and measures its own answer quality.

**All data is simulated.** Companies are fictional and every figure, posting and brief is synthetic.

- **Google ADK multi-agent system.** A quick single agent, plus a Deep Research pipeline (planner → researcher → writer). The researcher calls four specialist sub-agents (Talent Intelligence, Universe, Signals, Braindesk) as AgentTools.
- **Hybrid RAG** over job postings, analyst briefs and methodology notes: BM25 plus Gemini embeddings, fused with reciprocal rank fusion, with citations by `doc_id`.
- **GraphRAG tab.** The same data as a property graph (176 nodes, 974 edges). Every evidence unit (a posting, signal or brief record, a structural edge, an entity profile) is scored on four signals: semantic match (Gemini embeddings), graph-distance decay, time alignment and a bridge term for evidence linking several of the question's entities. Top units go to the model as cited facts. The tab shows each retrieval step and score, compares with vector RAG and with the previous PPR method, and includes a retrieval eval (Precision@K, Recall@K, MRR, nDCG), openCypher pattern queries and Louvain communities. The [`puppygraph/`](puppygraph/) folder runs the identical graph on PuppyGraph (Docker) over openCypher and Gremlin.
- **Built-in quality measurement.** Every answer gets a grounding check (each figure is traced to tool output) and a citation check (no fabricated sources). A 16-case eval suite covers retrieval recall, hallucination traps and out-of-scope refusals.
- **Production-style telemetry.** Error rate, empty-answer rate, abstain rate, p50/p95 latency, tokens and cost per query, thumbs feedback, and a read-only SQL console over the logs.
- **Resilience.** Quick retries on transient errors, then automatic failover down a model chain (Flash-Lite → 3.5 Flash → 3.6 Flash), recorded in the trace. Retrieval falls back to BM25 if embeddings are unavailable, with a **Rebuild embeddings** button.

**Live demo:** https://curie-v2-anuragmn.streamlit.app (the **Start here** tab is a 5-minute tour; same text in [GUIDE.md](GUIDE.md))

See [ARCHITECTURE.md](ARCHITECTURE.md) for the diagram and design choices.

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # add your GOOGLE_API_KEY
streamlit run app.py
```

Get a free Gemini API key at https://aistudio.google.com/apikey.

## Deploy on Streamlit Community Cloud

1. Go to https://share.streamlit.io and sign in with GitHub.
2. **Create app** → choose this repo, branch `main`, main file `app.py`.
3. **Advanced settings** → Python 3.12 → paste your secrets (see `.streamlit/secrets.toml.example`):
   ```toml
   GOOGLE_API_KEY = "…"            # Gemini Developer API key (AI Studio)
   # GOOGLE_GENAI_USE_VERTEXAI = "TRUE"   # only for a Vertex AI express-mode key
   # CURIE_FALLBACK_MODELS = "gemini-3.1-flash-lite,gemini-3.5-flash,gemini-3.6-flash"
   ```
4. **Deploy.** The first load embeds the corpus once (a few seconds), then caches it.

The default model is **gemini-3.1-flash-lite** (highest free-tier rate limits); pick another in the sidebar. On the free tier, a full eval run can exhaust the daily quota, so enable billing on the AI Studio project for reliable runs (a full run costs well under $0.10).

The deployed app uses your API key for every visitor. `CURIE_MAX_QUERIES` limits questions per browser session. Telemetry lives in a local SQLite file, which resets whenever Streamlit Cloud restarts the app. That's fine for a demo; production would write to a warehouse.

## Tests (no API key needed)

```bash
pip install pytest && python -m pytest -q tests
```

Fourteen tests. A scripted fake model runs the real ADK runner, the nested specialist agents, the recorder plugin, RAG, scoring and telemetry end to end; another test covers model failover on a 503; five more cover GraphRAG: hybrid scoring, time-window filtering, the retrieval eval, failover, grounding and the pattern queries.

## Project layout

```
app.py              Streamlit UI: Start here, Ask, Data graph, Corpus & retrieval, GraphRAG, Evals, Telemetry
GUIDE.md            Reviewer tour shown in the Start here tab
curie/data.py       Simulated data graph + synthetic RAG corpus (deterministic seed)
curie/rag.py        BM25 + Gemini embeddings, RRF fusion, filters, BM25 fallback
curie/llm.py        Gemini client config: backend choice, retry policy
curie/tools.py      ADK function tools
curie/agents.py     ADK agents: quick agent, deep SequentialAgent with AgentTool specialists
curie/engine.py     Runner + RecorderPlugin (trace, tokens, cost), grounding/citation checks, model failover
curie/graph.py      GraphRAG: property graph, question parsing, hybrid relevance scoring (PPR baseline), cited answers, communities, patterns
curie/graph_eval.py Retrieval eval: labelled questions, Precision@K, Recall@K, MRR, nDCG
curie/evals.py      16 eval cases with data-derived expectations and scoring
curie/telemetry.py  SQLite logging and read-only SQL
puppygraph/         Same graph on PuppyGraph: Postgres tables, schema.json, docker-compose, openCypher/Gremlin
tests/              Offline end-to-end tests with a fake LLM
```

Cost figures use illustrative token prices. Set `CURIE_PRICE_IN_PER_M` and `CURIE_PRICE_OUT_PER_M` to your model's real rates.
