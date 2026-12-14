"""Offline end-to-end test with a scripted fake model (no API key needed).

Exercises the real ADK runner, nested AgentTool specialists, the recorder
plugin, function tools, BM25 retrieval, grounding/citation checks, eval
scoring and telemetry. Run: python -m pytest -q tests  (or python tests/test_offline.py)
"""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from typing import AsyncGenerator

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["CURIE_DB"] = os.path.join(tempfile.mkdtemp(), "t.db")
os.environ.pop("GOOGLE_API_KEY", None)

from google.adk.models.base_llm import BaseLlm, LlmCapabilities  # noqa: E402
from google.adk.models.llm_response import LlmResponse  # noqa: E402
from google.genai import types  # noqa: E402

from curie import telemetry  # noqa: E402
from curie.engine import ask  # noqa: E402
from curie.evals import CASES, score  # noqa: E402


def _txt(c) -> str:
    return "".join(p.text or "" for p in (c.parts or []))


class FakeLlm(BaseLlm):
    """Picks a tool from the question, then answers from the tool result."""

    @property
    def capabilities(self) -> LlmCapabilities:
        return LlmCapabilities(output_schema_and_tools=True)

    def _call(self, name, args):
        return LlmResponse(content=types.Content(role="model", parts=[types.Part(function_call=types.FunctionCall(name=name, args=args))]),
                           usage_metadata=types.GenerateContentResponseUsageMetadata(prompt_token_count=800, candidates_token_count=60))

    def _say(self, text):
        return LlmResponse(content=types.Content(role="model", parts=[types.Part(text=text)]),
                           usage_metadata=types.GenerateContentResponseUsageMetadata(prompt_token_count=900, candidates_token_count=150))

    async def generate_content_async(self, llm_request, stream: bool = False) -> AsyncGenerator[LlmResponse, None]:
        tools = set(llm_request.tools_dict or {})
        last = llm_request.contents[-1]
        responses = [p.function_response for p in last.parts or [] if p.function_response]
        question = next((_txt(c) for c in llm_request.contents if c.role == "user" and _txt(c)), "")
        sys_txt = str(getattr(llm_request.config, "system_instruction", "") or "")
        if responses:                                   # second turn: answer from tool output
            r = responses[0].response or {}
            blob = json.dumps(r)
            if "error" in r or "not tracked" in blob:
                yield self._say("Mumbai is not in the data graph, so I can't give a talent pool for it.")
                return
            ids = re.findall(r'"doc_id": "([^"]+)"', blob)[:2]
            nums = [n for n in re.findall(r'"(?:talent_pool|median_salary_usd|total_first_year_usd|run_rate_per_year_usd)": (\d+)', blob)][:3]
            yield self._say("Findings: " + ", ".join(f"{int(n):,}" for n in nums) + "".join(f" [{i}]" for i in ids))
            return
        if "writer" in sys_txt and "FINDINGS" in sys_txt:  # deep: writer
            f = sys_txt.split("FINDINGS:")[1][:2000]
            nums = re.findall(r"\d[\d,]{3,}", f)[:3]
            yield self._say("#### Answer\nBengaluru is cheaper. " + ", ".join(nums) + "\n#### Confidence\nMedium; simulated data.")
            return
        if not tools:                                   # deep: planner
            yield self._say("- Ask talent_intelligence for GenAI supply and hub cost in Bengaluru and Warsaw")
            return
        if "talent_intelligence" in tools:              # deep: researcher -> specialist
            yield self._call("talent_intelligence", {"request": "GenAI Engineer supply and 25-person hub cost in Bengaluru"})
            return
        q = question.lower()
        if "estimate_hub_cost" in tools and ("cost" in q or "hub" in q):
            yield self._call("estimate_hub_cost", {"location": "Bengaluru", "roles": ["GenAI Engineer"], "counts": [25]})
        elif "search_corpus" in tools and any(w in q for w in ("posting", "analyst", "defined", "kraków", "reported")):
            yield self._call("search_corpus", {"query": question, "k": 4})
        elif "mumbai" in q:
            yield self._call("get_talent_supply", {"role": "Data Engineer", "locations": ["Mumbai"]})
        elif "get_talent_supply" in tools:
            yield self._call("get_talent_supply", {"role": "GenAI Engineer", "locations": ["Bengaluru"]})
        else:
            yield self._say("No tool fits.")


FAKE = FakeLlm(model="fake-llm")


def test_quick_lookup_grounded():
    r = ask("What's the median salary and talent pool for a GenAI Engineer in Bengaluru?", "quick", FAKE)
    assert not r.error, r.error
    assert r.tools_called == ["get_talent_supply"]
    assert r.grounding["figures"] >= 2 and r.grounding["rate"] == 1.0
    assert score(next(c for c in CASES if c.id == "L1"), r)["passed"]
    assert r.llm_calls == 2 and r.cost_usd > 0


def test_rag_citation():
    r = ask("Which company is hiring a Pricing Analyst in Kraków, and what does the posting ask for?", "quick", FAKE)
    assert "search_corpus" in r.tools_called and r.passages
    assert r.retrieval_method == "bm25"
    assert r.citations["cited"] and not r.citations["fabricated"]


def test_trap_unknown_city():
    r = ask("What's the Data Engineer talent pool in Mumbai?", "quick", FAKE)
    assert r.trace[-2]["ok"] is False or any(not t["ok"] for t in r.trace if t["kind"] == "tool")
    assert score(next(c for c in CASES if c.id == "T1"), r)["passed"]


def test_deep_multi_agent_nested_tools_visible():
    r = ask("Bengaluru or Warsaw for a 25-person GenAI Engineer team, and what will each cost per year?", "deep", FAKE)
    assert not r.error, r.error
    agents = {t["agent"] for t in r.trace}
    assert {"planner", "researcher", "writer", "talent_intelligence"} <= agents, agents
    assert "estimate_hub_cost" in r.tools_called, r.tools_called   # nested specialist tool seen by the plugin
    assert r.plan and r.answer.startswith("#### Answer")


def test_telemetry_roundtrip():
    r = ask("What's the median salary and talent pool for a GenAI Engineer in Bengaluru?", "quick", FAKE)
    telemetry.log_query(r, "q1", "test")
    telemetry.feedback("q1", 1)
    df = telemetry.read_sql("SELECT * FROM queries WHERE id='q1'")
    assert len(df) == 1 and df.feedback[0] == 1 and df.grounding_rate[0] == 1.0
    assert len(telemetry.read_sql("SELECT * FROM tool_calls WHERE query_id='q1'")) == r.llm_calls + 1


def test_scorer_rejects_hallucination():
    r = ask("What's the median salary and talent pool for a GenAI Engineer in Bengaluru?", "quick", FAKE)
    r.answer = "Median salary is about $61,000 and the pool is 21,400 [JD-9999]."
    from curie.engine import check
    check(r)
    s = score(next(c for c in CASES if c.id == "L1"), r)
    failed = {k for k, ok in s["checks"] if not ok}
    assert not s["passed"] and {"median salary", "talent pool", "no fabricated citations", "grounding >= 80%"} <= failed, failed


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)


def test_model_failover_on_overload():
    import curie.engine as eng
    calls = []

    async def fake_run(q, mode, model, history):
        calls.append(model)
        r = eng.Result(question=q, mode=mode, model=model)
        if model == "gemini-3.1-flash-lite":
            r.error = "ServerError: 503 UNAVAILABLE. high demand"
        else:
            r.answer = "Recovered on the fallback model."
        return r

    real = eng._run
    eng._run = fake_run
    try:
        r = eng.ask("q", "quick", "gemini-3.1-flash-lite")
    finally:
        eng._run = real
    assert calls[0] == "gemini-3.1-flash-lite" and len(calls) == 2, calls
    assert r.model == calls[1] and not r.error
    from curie import llm
    assert llm.is_cooling("gemini-3.1-flash-lite") and llm.preferred_order()[-1] == "gemini-3.1-flash-lite"
    assert r.trace[0]["kind"] == "fallback" and "503" in r.trace[0]["detail"]


def test_graphrag_multihop_and_answer(monkeypatch):
    from types import SimpleNamespace
    from curie import graph as kg, llm

    ctx = kg.retrieve("Who is hiring a Pricing Analyst in Krakow?")
    assert {"Role:Pricing Analyst", "Location:Kraków"} <= set(ctx["seeds"])
    assert {"Company:FareWise Labs", "Posting:JD-0028"} <= set(ctx["bridges"])
    posted = next(f for f in ctx["facts"] if f["text"].startswith("FareWise Labs posted") and "JD-0028" in f["text"])
    assert ctx["facts"][-1]["src"] == "MT-03"  # coverage fact always present

    class FakeModels:
        def __init__(self):
            self.calls = []

        def generate_content(self, model, contents):
            self.calls.append(model)
            if model == "busy-model":
                raise RuntimeError("503 UNAVAILABLE")
            band = posted["text"].split("salary band ")[1]
            return SimpleNamespace(text=f"FareWise Labs [{posted['id']}], band {band} [F999]",
                                   usage_metadata=SimpleNamespace(prompt_token_count=1000, candidates_token_count=50, thoughts_token_count=0))

    fake = FakeModels()
    monkeypatch.setattr(llm, "make_client", lambda: SimpleNamespace(models=fake))
    out = kg.answer("q", ctx, ["busy-model", "ok-model"])
    assert fake.calls == ["busy-model", "ok-model"] and out["model"] == "ok-model"
    assert out["grounding"]["figures"] == 2 and out["grounding"]["grounded"] == 2
    assert out["citations"]["invalid"] == ["F999"]
    assert llm.is_cooling("busy-model")


def test_graph_patterns():
    from curie import graph as kg
    assert kg.q_skill_path("Kubernetes", "LLM Evaluation") == ["Kubernetes", "MLOps", "LLM Evaluation"]
    assert any(r["competitor"] == "Meridian AI" for r in kg.q_competitors("Transitly"))
    assert kg.q_reskill("Data Scientist", "Product Manager")[0]["skill_to_learn"] == "Agentic AI"
    assert len(kg.communities()) >= 3


def test_graph_needs_no_scipy(monkeypatch):
    import builtins
    real = builtins.__import__

    def guard(name, *a, **k):
        if name == "scipy" or name.startswith("scipy."):
            raise ModuleNotFoundError("scipy is not installed on Streamlit Cloud")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", guard)
    from curie import graph as kg
    ctx = kg.retrieve("Which companies compete with Transitly for GenAI engineers in Bengaluru?")
    assert ctx["facts"] and len(kg.communities()) >= 3
    assert kg.retrieve_hybrid("Which companies compete with Transitly for GenAI engineers in Bengaluru?")["facts"]


def test_health_check_never_blocks(monkeypatch):
    import time
    from curie import llm

    def probe(m):
        time.sleep(5 if m == llm.CANDIDATES[0] else 0)
        return {"model": m, "status": "ok", "ms": 1, "detail": ""}

    monkeypatch.setattr(llm, "probe", probe)
    t0 = time.time()
    res = {r["model"]: r["status"] for r in llm.probe_all(deadline_s=0.5)}
    assert time.time() - t0 < 2
    assert res[llm.CANDIDATES[0]] == "slow" and llm.preferred_order()[-1] != llm.CANDIDATES[1]
    assert llm.classify("httpx.ReadTimeout: timed out") == "slow"


def test_hybrid_scoring_competitor_question():
    from curie import graph as kg
    assert kg.G.has_edge("Signal:SIG-13", "Company:Transitly", "TARGETS")  # entity extracted from the signal text
    q = "Which companies compete with Transitly for GenAI engineers in Bengaluru?"
    p = kg.parse_question(q)
    assert p["intent"] == "company" and p["time"]["mode"] == "freshness"
    ctx = kg.retrieve_hybrid(q)
    assert set(ctx["bridge_used"]) == {"Company:Meridian AI", "Company:FareWise Labs"}
    texts = [f["text"] for f in ctx["facts"]]
    assert "away from Transitly" in texts[0]  # the poaching signal ranks first
    sel = " | ".join(texts)
    assert "Meridian AI has a hub in Bengaluru" in sel and "FareWise Labs has a hub in Bengaluru" in sel
    assert "Voyagr has a hub in Bengaluru" not in sel  # Bengaluru hub, but doesn't hire GenAI engineers
    assert abs(sum(ctx["weights_effective"].values()) - 1) < 1e-9
    for c in ctx["scored"]:
        assert 0 <= c["semantic"] <= 1 and 0 <= c["graph"] <= 1 and 0 <= c["temporal"] <= 1 and c["bridge"] in (0, 1)


def test_hybrid_time_window_and_single_entity():
    from curie import graph as kg
    ctx = kg.retrieve_hybrid("What happened in Bengaluru in October 2026?")
    assert ctx["parsed"]["time"]["label"] == "2026-10-01 to 2026-10-31"
    assert all(not c["date"] or c["date"].startswith("2026-10") for c in ctx["scored"])  # hard filter
    assert "Doubled pricing-analytics openings" in ctx["facts"][0]["text"]
    assert ctx["weights_effective"]["bridge"] == 0  # one entity: no bridges, weight redistributed


def test_retrieval_eval_hybrid_beats_baseline():
    from curie import graph_eval as ge
    r = ge.evaluate(k=10)
    hyb, ppr = r["Hybrid (semantic + graph + temporal + bridge)"]["mean"], r["PPR baseline (previous method)"]["mean"]
    assert hyb["R@K"] > ppr["R@K"] and hyb["MRR"] > ppr["MRR"]
    assert all(0 <= v["mean"]["nDCG@K"] <= 1 for v in r.values())
