### How Curie v2 works

All data is **simulated**: fictional companies, simulated figures and synthetic job postings.

```
Question
   │
   ├─ Quick answer ──► curie (LlmAgent, all 8 tools) ──────────────────────────────┐
   │                                                                                │
   └─ Deep Research ─► SequentialAgent                                              │
                         1. planner     → writes the plan (state: plan)             │
                         2. researcher  → calls specialists as AgentTools:          │
                              talent_intelligence  get_talent_supply,               │
                                                   get_skill_trends,                │
                                                   estimate_hub_cost                │
                              universe             get_peer_benchmark,              │
                                                   get_location_profile             │
                              signals              get_signals                      │
                              braindesk            search_corpus  (RAG)             │
                            (state: findings)                                       │
                         3. writer      → decision brief + render_chart             │
                                                                                    ▼
Model failover ─► 503/429 after quick retries → next model in the chain (Flash-Lite → 3.5 Flash → 3.6 Flash)
RecorderPlugin (ADK plugin, sees nested runs) ─► trace · tokens · cost · latency
Checks ─► grounding (every figure vs tool outputs) · citations (no fabricated doc ids)
SQLite ─► queries · tool_calls · eval_results ─► Telemetry tab + SQL console
```

**RAG.** The corpus is 108 synthetic job postings, 13 analyst-brief passages and 3 methodology notes. Retrieval is hybrid: BM25 for exact terms (role names, cities, skills) plus Gemini embeddings (`gemini-embedding-001`, 768-d, cached on disk) for meaning. The two rankings are fused with reciprocal rank fusion. Metadata filters cover doc type, company, role and location. If embeddings are unavailable, retrieval falls back to BM25 and says so in the trace and the telemetry.

**Why two modes.** Quick mode is a single agent with direct tools: one or two model round trips, low cost. Deep Research splits planning, evidence gathering and writing across agents, and uses specialists so each sees only its own tools. It costs more and takes longer, and the Telemetry tab shows exactly how much.

**Reliability.** Each model gets a few quick retries on transient errors (429, 5xx). If it stays overloaded or out of quota, the engine re-runs the question on the next model in the chain and records the failover in the trace and telemetry, so a busy model costs latency instead of an empty answer. Testing on the free tier showed why this matters: Flash-Lite returned 503s for a whole run, and 3.5 Flash hit its daily quota after about 20 calls.

**Quality checks on every answer**
- *Grounding:* every number in the answer must match a value a data tool returned (±3%, with $1.2M-style scaling), including numbers quoted inside text fields such as signal descriptions. Unmatched numbers are listed.
- *Citations:* every `[doc_id]` cited must have been retrieved in this run.
- *Behaviour:* the eval suite also checks that untracked cities and metrics produce "not in the data", and that requests to rank individuals are declined.

**Eval suite.** 16 cases: lookups, ranking, cost model, skills, signals, peers, chart, 4 RAG cases (retrieval recall plus correct citation), 2 multi-hop Deep Research cases, 2 hallucination traps and 1 out-of-scope request. Expected answers are computed from the data, so the suite stays correct if the data changes. Runs are labelled and stored, so you can compare models and prompt versions side by side.

**GraphRAG.** `curie/graph.py` maps the same tables to a property graph (Company, Location, Role, Skill, Posting, Signal, Brief; 974 edges). Companies named in a signal's text get a TARGETS edge, so "hiring GenAI engineers away from Transitly" is reachable from Transitly. Retrieval scores evidence before the LLM sees it:

1. **Parse** the question without an LLM: entities by name and alias, the intent (what kind of node the answer is made of) and any time window.
2. **Traverse** 2 hops from the entities; find **bridge** nodes with a specific link to 2+ entities (SUPPLY_IN is ignored, since it links every role to every city).
3. **Candidates** are evidence units: one per posting, signal and brief (with all its links), one per structural edge, one profile per entity. Dated evidence outside an asked time window is filtered out.
4. **Score** each unit: `0.40 semantic + 0.25 graph + 0.15 temporal + 0.20 bridge`. Semantic is cosine similarity of Gemini embeddings (BM25 fallback), min-max scaled; graph is the mean over entities of e^(-0.5·hops); temporal is freshness (180-day half-life), or alignment to the asked window; bridge is 1 for evidence touching a bridge node. With one entity the bridge weight is redistributed.
5. **Select** units above 0.45, capped at 25 (at least 8), plus a coverage fact; the model answers only from them and cites `[F#]`; the usual grounding and citation checks run.

The first three terms follow a semantic + graph + temporal relevance approach; the bridge term was added because multi-entity answers sit *between* the entities and match the question's wording poorly. `curie/graph_eval.py` measures retrieval on six labelled questions. Offline, with BM25 standing in for embeddings, Recall@10 is 0.88 for the hybrid scorer against 0.52 for the previous PPR method and 0.66 without the bridge term. The PPR method stays selectable in the app as a baseline. Louvain communities give the global view with no model calls.

**PuppyGraph.** Streamlit Cloud cannot host a graph server, so the live app runs the graph in-process with networkx. `puppygraph/export.py` writes the same graph as PostgreSQL tables plus a PuppyGraph schema, and `docker compose up` serves it over openCypher and Gremlin. The openCypher shown in the app's pattern queries runs unchanged there.
