"""Runs one question through Curie and returns a fully instrumented result.

A single ADK plugin (RecorderPlugin) sees every model call and tool call,
including those inside nested AgentTool runs, so the trace, token usage,
cost, grounding and citation checks cover the whole multi-agent run.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from google.adk.apps import App
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from .agents import DEFAULT_MODEL, PROMPT_VERSION, build_deep, build_quick
from .rag import DOC_ID_RE

# Illustrative USD prices per 1M tokens. Set real rates for your model in env vars.
PRICE_IN = float(os.getenv("CURIE_PRICE_IN_PER_M", "0.30"))
PRICE_OUT = float(os.getenv("CURIE_PRICE_OUT_PER_M", "2.50"))
NODATA = re.compile(r"not (in|available|covered|tracked|included|part of)|no data|isn't (in|available|covered|tracked|included)|"
                    r"doesn't (include|cover|have|track)|don't (have|track|cover)|outside|unavailable|can't|cannot|unable|out of scope", re.I)


@dataclass
class Result:
    question: str
    mode: str
    model: str
    answer: str = ""
    plan: str = ""
    trace: list[dict] = field(default_factory=list)
    charts: list[dict] = field(default_factory=list)
    passages: dict[str, dict] = field(default_factory=dict)
    retrieval_method: str = ""
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    error: str = ""
    tool_numbers: list[float] = field(default_factory=list)
    grounding: dict = field(default_factory=dict)
    citations: dict = field(default_factory=dict)
    prompt_version: str = PROMPT_VERSION
    contexts: list[dict] = field(default_factory=list)   # what each model call actually received, by component
    session_state: dict = field(default_factory=dict)     # ADK session state at the end of the run
    memory: dict = field(default_factory=dict)            # conversation memory passed in, if any

    @property
    def cost_usd(self) -> float:
        return round(self.input_tokens / 1e6 * PRICE_IN + self.output_tokens / 1e6 * PRICE_OUT, 6)

    @property
    def tools_called(self) -> list[str]:
        return [t["tool"] for t in self.trace if t["kind"] == "tool"]

    @property
    def empty(self) -> bool:
        return len(self.answer.strip()) < 15

    @property
    def abstained(self) -> bool:
        return bool(NODATA.search(self.answer))


def _numbers(v: Any, out: list[float]) -> None:
    if isinstance(v, bool):
        return
    if isinstance(v, (int, float)):
        out.append(float(v))
    elif isinstance(v, str):  # figures quoted inside text fields, e.g. "Cut about 600 roles"
        out.extend(float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*(?:\.\d+)?", v))
    elif isinstance(v, dict):
        for x in v.values():
            _numbers(x, out)
    elif isinstance(v, (list, tuple)):
        for x in v:
            _numbers(x, out)


SPECIALISTS = ("talent_intelligence", "universe", "signals", "braindesk")
HISTORY_HEAD = "Conversation so far (for context only):"
COMPONENTS = {  # order and meaning follow the context-engineering survey's C = A(c_instr, c_know, c_tools, c_mem, c_state, c_query)
    "Instructions": "System instructions and rules for this agent",
    "Tools": "Tool definitions the model can call (names, descriptions, parameter schemas)",
    "Knowledge": "Data returned by tools, retrieved passages and specialist answers",
    "Memory": "Earlier conversation turns carried into this question",
    "State": "Outputs of earlier agents in this run, injected from session state",
    "Steps so far": "This agent's own tool calls earlier in the same run",
    "Query": "The question (or the calling agent's request)",
}


def _tok(chars: int) -> int:
    return max(0, round(chars / 4))  # rough: about 4 characters per token


def snapshot(agent: str, llm_request, state: dict) -> dict:
    """Split one model request into context components, with sizes and the raw text."""
    comp = {k: [] for k in COMPONENTS}
    cfg = llm_request.config
    si = getattr(cfg, "system_instruction", None) if cfg else None
    instr = si if isinstance(si, str) else "".join(p.text or "" for p in (si.parts if si and si.parts else []))
    for key in ("plan", "findings"):  # ADK templates {plan}/{findings} into the instruction: that part is state
        v = state.get(key)
        if isinstance(v, str) and len(v) > 20 and v in instr:
            instr = instr.replace(v, f"<{key} from session state: {len(v):,} chars>")
            comp["State"].append(f"[{key}]\n{v}")
    comp["Instructions"].append(instr)
    for t in (getattr(cfg, "tools", None) or []):
        for fd in (getattr(t, "function_declarations", None) or []):
            try:
                comp["Tools"].append(json.dumps(fd.model_dump(exclude_none=True, mode="json"), ensure_ascii=False))
            except Exception:  # noqa: BLE001
                comp["Tools"].append(getattr(fd, "name", "tool"))
    first_user = True
    for c in llm_request.contents or []:
        shared = False  # once a "For context:" part starts, the rest of that message is shared history
        for p in c.parts or []:
            if p.text and not getattr(p, "thought", False):
                txt = p.text
                if c.role == "user" and (shared or txt.startswith("For context:")) and not first_user:
                    shared = True
                    comp["State"].append("[shared history] " + txt)
                    continue
                if c.role == "user" and first_user:
                    first_user = False
                    if txt.startswith(HISTORY_HEAD) and "\n\nNew question: " in txt:
                        hist, q = txt.split("\n\nNew question: ", 1)
                        comp["Memory"].append(hist)
                        txt = q
                    comp["Query"].append(txt)
                elif c.role == "user" and txt.startswith("For context:"):
                    # ADK's shared history: what earlier agents in this run said, quoted for this agent
                    comp["State"].append("[shared history] " + txt)
                elif c.role == "user":
                    comp["Query"].append(txt)
                else:
                    comp["Steps so far"].append(txt)
            elif p.function_call:
                fc = p.function_call
                comp["Steps so far"].append(f"call {fc.name}({json.dumps(dict(fc.args or {}), ensure_ascii=False)})")
            elif p.function_response:
                fr = p.function_response
                body = json.dumps(fr.response, ensure_ascii=False, default=str)
                label = "specialist" if fr.name in SPECIALISTS else ("retrieved passages" if fr.name == "search_corpus" else "tool data")
                comp["Knowledge"].append(f"[{fr.name} · {label}]\n{body}")
    # the same earlier-agent output can arrive twice: templated into the instruction and in the shared history
    dup = [k for k in ("plan", "findings") if isinstance(state.get(k), str) and len(state[k]) > 20
           and any(state[k][:200] in x for x in comp["State"] if x.startswith("[shared history]"))
           and any(x.startswith(f"[{k}]") for x in comp["State"])]
    out = {}
    for k, parts in comp.items():
        text = "\n\n".join(x for x in parts if x)
        out[k] = {"tokens_est": _tok(len(text)), "chars": len(text), "items": len([x for x in parts if x]), "text": text[:8000]}
    return {"agent": agent, "components": out, "tokens_est": sum(v["tokens_est"] for v in out.values()),
            "prompt_tokens": None, "duplicated_state": dup}


class RecorderPlugin(BasePlugin):
    def __init__(self, res: Result):
        super().__init__(name="curie_recorder")
        self.res = res
        self._t: dict[str, float] = {}

    async def before_model_callback(self, *, callback_context, llm_request):
        self._t["m" + callback_context.agent_name] = time.perf_counter()
        try:
            st_ = callback_context.state.to_dict() if hasattr(callback_context.state, "to_dict") else dict(callback_context.state)
            self.res.contexts.append(snapshot(callback_context.agent_name, llm_request, st_))
        except Exception as e:  # noqa: BLE001 - inspection must never break a run
            self.res.contexts.append({"agent": callback_context.agent_name, "components": {}, "tokens_est": 0,
                                      "prompt_tokens": None, "error": str(e)[:200]})
        return None

    async def after_model_callback(self, *, callback_context, llm_response):
        r = self.res
        u = llm_response.usage_metadata
        if llm_response.partial:
            return None
        r.llm_calls += 1
        for c in reversed(r.contexts):  # attach the model-reported prompt size to this agent's latest request
            if c["agent"] == callback_context.agent_name and c["prompt_tokens"] is None:
                c["prompt_tokens"] = (u.prompt_token_count if u else None) or 0
                break
        if u:
            r.input_tokens += u.prompt_token_count or 0
            r.output_tokens += (u.candidates_token_count or 0) + (getattr(u, "thoughts_token_count", 0) or 0)
        t0 = self._t.pop("m" + callback_context.agent_name, None)
        r.trace.append({"kind": "model", "agent": callback_context.agent_name, "tool": "", "args": "",
                        "ok": not llm_response.error_code, "ms": round((time.perf_counter() - t0) * 1000) if t0 else None,
                        "detail": llm_response.error_message or ""})
        return None

    async def before_tool_callback(self, *, tool, tool_args, tool_context):
        self._t["t" + tool_context.function_call_id if tool_context.function_call_id else "t" + tool.name] = time.perf_counter()
        return None

    async def after_tool_callback(self, *, tool, tool_args, tool_context, result):
        r = self.res
        key = "t" + (tool_context.function_call_id or tool.name)
        t0 = self._t.pop(key, None)
        res = result if isinstance(result, dict) else {"result": result}
        ok = "error" not in res
        rows = len(res.get("rows", res.get("passages", res.get("lines", []))) or [])
        is_agent = tool.name in ("talent_intelligence", "universe", "signals", "braindesk")
        r.trace.append({"kind": "agent" if is_agent else "tool", "agent": tool_context.agent_name, "tool": tool.name,
                        "args": json.dumps(tool_args, ensure_ascii=False)[:300], "ok": ok,
                        "ms": round((time.perf_counter() - t0) * 1000) if t0 else None,
                        "detail": res.get("error", f"{rows} rows" if rows else "")})
        if tool.name == "render_chart" and ok:
            r.charts.append({"title": tool_args.get("title", ""), "labels": tool_args.get("labels", [])[:12],
                             "values": tool_args.get("values", [])[:12], "unit": tool_args.get("unit", "")})
        elif tool.name == "search_corpus" and ok:
            r.retrieval_method = res.get("method", "")
            for p in res.get("passages", []):
                r.passages[p["doc_id"]] = p
            _numbers(res.get("passages", []), r.tool_numbers)  # salary bands etc. quoted from postings
        elif not is_agent and ok:
            _numbers(res, r.tool_numbers)
        return None

    async def on_tool_error_callback(self, *, tool, tool_args, tool_context, error):
        self.res.trace.append({"kind": "tool", "agent": tool_context.agent_name, "tool": tool.name,
                               "args": json.dumps(tool_args)[:300], "ok": False, "ms": None, "detail": str(error)[:200]})
        return {"error": str(error)[:300]}


FIG = re.compile(r"(\$)?(\d[\d,]*(?:\.\d+)?)\s?(k|K|M|mn|%)?(?![\w-])")


def figures(text: str) -> list[dict]:
    """Numbers stated in an answer, with plausible scalings ($1.2M -> 1,200,000). Skips years, small counts and doc ids."""
    text = DOC_ID_RE.sub(" ", text)
    out = []
    for m in FIG.finditer(text):
        raw = m.group(2)
        v = float(raw.replace(",", ""))
        dollar, suf = m.group(1), m.group(3) or ""
        if not dollar and not suf and 2020 <= v <= 2035:
            continue
        if not dollar and not suf and "." not in raw and v <= 12:
            continue
        cands = [v] + ([v * 1e3] if suf.lower() == "k" else []) + ([v * 1e6] if suf in ("M", "mn") else [])
        out.append({"raw": m.group(0).strip(), "cands": cands})
    return out


def near(cands: list[float], d: float) -> bool:
    return any(abs(x - d) <= max(abs(d) * .03, .5) for x in cands)


def check(res: Result) -> None:
    F = figures(res.answer)
    miss = [f["raw"] for f in F if not any(near(f["cands"], d) for d in res.tool_numbers)]
    res.grounding = {"figures": len(F), "grounded": len(F) - len(miss), "unmatched": miss,
                     "rate": round((len(F) - len(miss)) / len(F), 3) if F else None}
    cited = sorted(set(DOC_ID_RE.findall(res.answer)))
    retrieved = set(res.passages)
    retrieved_bases = {d.split("#")[0] for d in retrieved}
    fabricated = [c for c in cited if c not in retrieved and c not in retrieved_bases]
    res.citations = {"cited": cited, "fabricated": fabricated, "retrieved": len(retrieved)}


async def _run(question: str, mode: str, model: str, history: list[dict] | None) -> Result:
    res = Result(question=question, mode=mode, model=model if isinstance(model, str) else getattr(model, "model", "custom"))
    agent = build_deep(model) if mode == "deep" else build_quick(model)
    svc = InMemorySessionService()
    runner = Runner(app=App(name="curie", root_agent=agent, plugins=[RecorderPlugin(res)]), session_service=svc)
    sid = uuid.uuid4().hex
    await svc.create_session(app_name="curie", user_id="u", session_id=sid)
    prompt = question
    if history and mode == "quick":
        ctx = "\n".join(f"{h['role'].upper()}: {h['content'][:600]}" for h in history[-4:])
        prompt = f"{HISTORY_HEAD}\n{ctx}\n\nNew question: {question}"
        res.memory = {"turns": len(history[-4:]), "chars": len(ctx), "text": ctx}
    msg = types.Content(role="user", parts=[types.Part(text=prompt)])
    final_by_agent: dict[str, str] = {}
    t0 = time.perf_counter()
    try:
        async for ev in runner.run_async(user_id="u", session_id=sid, new_message=msg):
            if ev.content and ev.content.parts and not ev.partial:
                txt = "".join(p.text or "" for p in ev.content.parts if not getattr(p, "thought", False))
                if txt.strip():
                    final_by_agent[ev.author] = txt
            if ev.error_message:
                res.error = ev.error_message[:300]
    except Exception as e:  # surface, don't crash the UI
        res.error = f"{type(e).__name__}: {str(e)[:300]}"
    res.latency_ms = round((time.perf_counter() - t0) * 1000)
    try:
        sess = await svc.get_session(app_name="curie", user_id="u", session_id=sid)
        res.session_state = {k: (v if isinstance(v, (int, float, bool)) else str(v)[:6000]) for k, v in (sess.state or {}).items()}
    except Exception:  # noqa: BLE001
        pass
    if mode == "deep":
        res.plan = final_by_agent.get("planner", "")
        res.answer = final_by_agent.get("writer", "")
    else:
        res.answer = final_by_agent.get("curie", "")
    check(res)
    return res


TRANSIENT = re.compile(r"\b(503|429|500|502|504|404)\b|UNAVAILABLE|RESOURCE_EXHAUSTED|NOT_FOUND|overloaded|high demand", re.I)
MAX_FAILOVERS = int(os.getenv("CURIE_MAX_FAILOVERS", "4"))


def ask(question: str, mode: str = "quick", model: str = DEFAULT_MODEL, history: list[dict] | None = None) -> Result:
    """Run once; if the model stays overloaded or rate-limited after its retries, fail over down the chain."""
    if not isinstance(model, str):
        return asyncio.run(_run(question, mode, model, history))
    from . import llm
    order = [m for m in llm.preferred_order() if m != model]
    first = [model] if not llm.is_cooling(model) else []
    chain = (first + order)[:MAX_FAILOVERS + 1] or [model]
    tried, t0 = [], time.perf_counter()
    for m in chain:
        res = asyncio.run(_run(question, mode, m, history))
        if not (res.error and TRANSIENT.search(res.error)):
            break
        llm.cool_down(m, res.error)
        tried.append((m, res.error[:120]))
        if m == chain[-1]:
            break
    if tried:
        res.trace = [{"kind": "fallback", "agent": "engine", "tool": m, "args": "", "ok": False, "ms": None,
                      "detail": f"failed over: {err}"} for m, err in tried] + res.trace
        res.latency_ms = round((time.perf_counter() - t0) * 1000)
    return res
