"""One place that decides how to reach Gemini.

Default: the Gemini Developer API (AI Studio keys). Set
GOOGLE_GENAI_USE_VERTEXAI = "TRUE" to use a Vertex AI express-mode key
instead. Transient 429/5xx errors are retried with backoff.
"""
from __future__ import annotations

import os

from google.genai import types

# A few quick retries per model; persistent overload fails over to the next model (engine.FALLBACK_CHAIN).
RETRY = types.HttpRetryOptions(attempts=3, initial_delay=2.0, max_delay=8.0, http_status_codes=[408, 429, 500, 502, 503, 504])


def api_key() -> str:
    return os.getenv("GOOGLE_API_KEY", "")


def use_vertex() -> bool:
    flag = os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "").strip().lower()
    if flag in ("1", "true", "yes"):
        return True
    return False  # default: Gemini Developer API (AI Studio keys, including the newer "AQ." format)


def backend() -> str:
    return "Vertex AI" if use_vertex() else "Gemini Developer API"


def client_kwargs() -> dict:
    kw = {"vertexai": use_vertex()}
    if api_key():
        kw["api_key"] = api_key()
    return kw


def make_client():
    from google import genai
    return genai.Client(**client_kwargs(), http_options=types.HttpOptions(retry_options=RETRY))


def make_model(name):
    """ADK model object for a model id; passes through anything that is already a model object."""
    if not isinstance(name, str):
        return name
    from google.adk.models import Gemini
    return Gemini(model=name, retry_options=RETRY, client_kwargs=client_kwargs())


# ---------------------------------------------------------------- model health and failover order
# Free-tier quota is counted per model, so spreading load across several models multiplies capacity.
CANDIDATES = [m.strip() for m in os.getenv(
    "CURIE_CANDIDATE_MODELS",
    "gemini-3.1-flash-lite,gemini-3.5-flash-lite,gemini-3.5-flash,gemini-3.6-flash,gemini-3.7-flash,gemini-2.5-flash-lite,gemini-2.5-flash",
).split(",") if m.strip()]
HEALTH: dict[str, dict] = {}        # model -> last probe result
_COOLDOWN: dict[str, float] = {}    # model -> unix time until which it is skipped


def classify(err: str) -> str:
    e = err or ""
    if "429" in e or "RESOURCE_EXHAUSTED" in e:
        return "quota"
    if "503" in e or "UNAVAILABLE" in e or "overloaded" in e or "high demand" in e:
        return "busy"
    if "404" in e or "NOT_FOUND" in e or "not found" in e:
        return "missing"
    if "timed out" in e.lower() or "timeout" in e.lower():
        return "slow"
    return "error"


PROBE_TIMEOUT_MS = 8000


def probe(model: str) -> dict:
    """One tiny request, no retries: is this model usable with this key right now?"""
    import time
    from google import genai
    t0 = time.perf_counter()
    try:
        # keep a reference (an unreferenced client closes itself); hard 8 s timeout, one attempt
        client = genai.Client(**client_kwargs(), http_options=types.HttpOptions(
            timeout=PROBE_TIMEOUT_MS, retry_options=types.HttpRetryOptions(attempts=1)))
        client.models.generate_content(
            model=model, contents="Reply with OK.", config=types.GenerateContentConfig(max_output_tokens=8))
        status, detail = "ok", ""
    except Exception as e:  # noqa: BLE001
        status, detail = classify(str(e)), str(e)[:140]
    return {"model": model, "status": status, "ms": round((time.perf_counter() - t0) * 1000), "detail": detail}


def probe_all(models: list[str] | None = None, deadline_s: float = 10.0) -> list[dict]:
    """Probe all models in parallel; anything not back within the deadline is marked 'slow' (the page never waits longer)."""
    from concurrent.futures import ThreadPoolExecutor, wait
    models = models or CANDIDATES
    ex = ThreadPoolExecutor(max_workers=len(models))
    futs = {ex.submit(probe, m): m for m in models}
    done, _ = wait(futs, timeout=deadline_s)
    ex.shutdown(wait=False, cancel_futures=True)
    res = [f.result() if f in done else {"model": m, "status": "slow", "ms": None, "detail": "no reply within the deadline"}
           for f, m in futs.items()]
    HEALTH.update({r["model"]: r for r in res})
    return res


def cool_down(model: str, err: str) -> None:
    import time
    kind = classify(err)
    _COOLDOWN[model] = time.time() + {"quota": 900, "busy": 120, "slow": 120, "missing": 86400}.get(kind, 60)
    HEALTH[model] = {**HEALTH.get(model, {"model": model}), "status": kind, "detail": err[:140]}


def is_cooling(model: str) -> bool:
    import time
    return _COOLDOWN.get(model, 0) > time.time()


def preferred_order() -> list[str]:
    """Healthy models first (probe order), then unknown, then known-bad; cooling models go last."""
    rank = {"ok": 0, None: 1, "slow": 2, "busy": 2, "error": 3, "quota": 4, "missing": 5}
    return sorted(CANDIDATES, key=lambda m: (is_cooling(m), rank.get(HEALTH.get(m, {}).get("status"), 1), CANDIDATES.index(m)))
