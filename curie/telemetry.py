"""SQLite telemetry: every query, every tool call, every eval result.

The Telemetry tab reads these tables and offers a read-only SQL console,
so quality, error rate, empty-answer rate, latency and cost per query can
be sliced by mode, model and prompt version.
"""
from __future__ import annotations

import json
import os
import sqlite3
import time
from pathlib import Path

DB = Path(os.getenv("CURIE_DB", "curie_telemetry.db"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS queries(
  id TEXT PRIMARY KEY, ts TEXT, source TEXT, mode TEXT, model TEXT, prompt_version TEXT, question TEXT, answer TEXT,
  latency_ms INTEGER, llm_calls INTEGER, input_tokens INTEGER, output_tokens INTEGER, cost_usd REAL,
  tool_calls INTEGER, tool_errors INTEGER, agents_used TEXT, retrieval_method TEXT, passages INTEGER,
  citations INTEGER, fabricated_citations INTEGER, figures INTEGER, grounded_figures INTEGER, grounding_rate REAL,
  empty_answer INTEGER, abstained INTEGER, error TEXT, feedback INTEGER);
CREATE TABLE IF NOT EXISTS tool_calls(
  query_id TEXT, seq INTEGER, kind TEXT, agent TEXT, tool TEXT, args TEXT, ok INTEGER, ms INTEGER, detail TEXT);
CREATE TABLE IF NOT EXISTS eval_results(
  run_id TEXT, ts TEXT, label TEXT, model TEXT, prompt_version TEXT, case_id TEXT, category TEXT, mode TEXT,
  passed INTEGER, checks TEXT, grounding_rate REAL, latency_ms INTEGER, cost_usd REAL, query_id TEXT);
"""


def conn() -> sqlite3.Connection:
    c = sqlite3.connect(DB)
    c.executescript(SCHEMA)
    return c


def log_query(res, qid: str, source: str = "chat") -> None:
    agents = sorted({t["agent"] for t in res.trace if t.get("agent")})
    with conn() as c:
        c.execute("INSERT OR REPLACE INTO queries VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
            qid, time.strftime("%Y-%m-%d %H:%M:%S"), source, res.mode, res.model, res.prompt_version, res.question, res.answer,
            res.latency_ms, res.llm_calls, res.input_tokens, res.output_tokens, res.cost_usd,
            sum(t["kind"] == "tool" for t in res.trace), sum(not t["ok"] for t in res.trace if t["kind"] == "tool"),
            ",".join(agents), res.retrieval_method, len(res.passages), len(res.citations.get("cited", [])),
            len(res.citations.get("fabricated", [])), res.grounding.get("figures", 0), res.grounding.get("grounded", 0),
            res.grounding.get("rate"), int(res.empty), int(res.abstained), res.error, None))
        c.executemany("INSERT INTO tool_calls VALUES (?,?,?,?,?,?,?,?,?)", [
            (qid, i, t["kind"], t["agent"], t["tool"], t["args"], int(t["ok"]), t["ms"], t["detail"]) for i, t in enumerate(res.trace)])


def log_graph(qid: str, question: str, ctx: dict, out: dict, source: str = "graphrag") -> None:
    """GraphRAG queries land in the same table (mode = 'graphrag'), so the Telemetry tab can compare them with RAG."""
    g, c = out.get("grounding", {}), out.get("citations", {})
    with conn() as db:
        db.execute("INSERT OR REPLACE INTO queries VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
            qid, time.strftime("%Y-%m-%d %H:%M:%S"), source, "graphrag", out.get("model"), f"graph-{ctx.get('method', 'ppr')}", question, out.get("answer", ""),
            ctx.get("ms", 0) + out.get("ms", 0), 1 + len(out.get("fallbacks", [])), out.get("tokens_in", 0), out.get("tokens_out", 0),
            out.get("cost_usd", 0.0), 0, 0, "graphrag", "graph", len(ctx.get("facts", [])), c.get("cited", 0),
            len(c.get("invalid", [])), g.get("figures", 0), g.get("grounded", 0),
            round(g["grounded"] / g["figures"], 3) if g.get("figures") else None,
            int(not out.get("answer")), 0, None if out.get("model") else "no model available", None))


def feedback(qid: str, value: int) -> None:
    with conn() as c:
        c.execute("UPDATE queries SET feedback=? WHERE id=?", (value, qid))


def log_eval(run_id: str, label: str, case, score: dict, res, qid: str) -> None:
    with conn() as c:
        c.execute("INSERT INTO eval_results VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
            run_id, time.strftime("%Y-%m-%d %H:%M:%S"), label, res.model, res.prompt_version, case.id, case.category, case.mode,
            int(score["passed"]), json.dumps(score["checks"]), res.grounding.get("rate"), res.latency_ms, res.cost_usd, qid))


def read_sql(sql: str):
    """Read-only query for the SQL console."""
    import pandas as pd
    if not DB.exists():
        conn().close()
    ro = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        return pd.read_sql_query(sql, ro)
    finally:
        ro.close()
