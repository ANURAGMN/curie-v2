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
