"""One place that decides how to reach Gemini.

Two key types work:
  * Gemini Developer API keys (AI Studio, usually start with "AIza")
  * Vertex AI express-mode keys (start with "AQ.")
Set GOOGLE_GENAI_USE_VERTEXAI to force one or the other; otherwise the key's
prefix decides. Transient 429/5xx errors are retried with backoff.
"""
from __future__ import annotations

import os

from google.genai import types

RETRY = types.HttpRetryOptions(attempts=4, initial_delay=2.0, max_delay=20.0, http_status_codes=[408, 429, 500, 502, 503, 504])


def api_key() -> str:
    return os.getenv("GOOGLE_API_KEY", "")


def use_vertex() -> bool:
    flag = os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "").strip().lower()
    if flag in ("1", "true", "yes"):
        return True
    if flag in ("0", "false", "no"):
        return False
    return api_key().startswith("AQ.")


def backend() -> str:
    return "Vertex AI (express key)" if use_vertex() else "Gemini Developer API"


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
