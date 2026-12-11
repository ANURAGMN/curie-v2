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

**GraphRAG.** `curie/graph.py` maps the same tables to a property graph (Company, Location, Role, Skill, Posting, Signal, Brief; 14 edge types). A question is linked to graph entities by name and alias, the neighbourhood is ranked by personalized PageRank seeded on those entities, and "bridge" nodes that touch two or more entities are kept first, because they carry the multi-hop evidence (a posting that is both FOR_ROLE Pricing Analyst and LOCATED_IN Kraków). Shortest paths between entities are added and drawn. The subgraph's edges become numbered facts; Gemini answers only from them and cites `[F#]`, and the same grounding check runs on the answer. A coverage fact is always included so out-of-scope questions (Mumbai) get an honest refusal. Louvain communities give the global view with no model calls. Microsoft GraphRAG's LLM-extracted index was not used: Draup's data is already structured, so the graph comes straight from the tables and costs nothing to build.

**PuppyGraph.** Streamlit Cloud cannot host a graph server, so the live app runs the graph in-process with networkx. `puppygraph/export.py` writes the same graph as PostgreSQL tables plus a PuppyGraph schema, and `docker compose up` serves it over openCypher and Gremlin. The openCypher shown in the app's pattern queries runs unchanged there.
