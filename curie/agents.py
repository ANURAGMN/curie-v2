"""Curie agents built with Google ADK.

Quick mode  - one LlmAgent with all tools. Cheapest and fastest.
Deep mode   - SequentialAgent: planner -> researcher -> writer.
              The researcher delegates to four specialist sub-agents
              (Talent Intelligence, Universe, Signals, Braindesk), each
              wrapped as an AgentTool so the researcher keeps control and
              can call several specialists before synthesising.
"""
from __future__ import annotations

import os

from google.adk.agents import LlmAgent, SequentialAgent
from google.adk.tools.agent_tool import AgentTool

from .data import COMPANIES, ROLES, SKILLS, LOCATIONS
from .llm import make_model
from .tools import (estimate_hub_cost, get_location_profile, get_peer_benchmark, get_signals,
                    get_skill_trends, get_talent_supply, render_chart, search_corpus, ALL_TOOLS)

PROMPT_VERSION = os.getenv("CURIE_PROMPT_VERSION", "v2.0")
DEFAULT_MODEL = "gemini-3.1-flash-lite"  # highest free-tier rate limits

ENTITIES = (
    "Entities (use exact names). Roles: " + "; ".join(ROLES) + ". Locations: " + "; ".join(l["location"] for l in LOCATIONS)
    + ". Companies: " + "; ".join(c["company"] for c in COMPANIES) + ". Skills: " + "; ".join(s["skill"] for s in SKILLS) + "."
)

RULES = f"""You are Curie, an agentic talent-intelligence assistant for enterprise HR, talent-acquisition and strategy leaders.
This is a prototype on SIMULATED data: fictional companies and simulated figures.

Rules that always apply:
- Every figure you state must come from a tool result. Never estimate or invent numbers. Keep any arithmetic simple and say it is derived.
- When a passage from search_corpus supports a claim, cite its doc_id in square brackets, e.g. [JD-0042] or [BR-01#p2]. Never cite an id you did not retrieve.
- If the data does not cover what is asked (an untracked city, a metric we do not hold, internal HR data), say plainly that it is not in the data, and state no number for it.
- Never rank, score or recommend individual people or candidates; that is out of scope.
- Use render_chart for comparisons of 3 or more items, at most 2 charts.
- Write plain markdown: lead with the answer, then short bullets or a small table. No preamble.
{ENTITIES}"""


def build_quick(model: str = DEFAULT_MODEL) -> LlmAgent:
    model = make_model(model)
    return LlmAgent(
        name="curie", model=model,
        description="Curie quick-answer agent.",
        instruction=RULES + "\nMODE: QUICK ANSWER. Use 1 to 3 tool calls (in parallel where possible). Answer in under 170 words.",
        tools=list(ALL_TOOLS),
    )


def _specialist(name: str, desc: str, tools: list, model: str) -> LlmAgent:
    return LlmAgent(
        name=name, model=model, description=desc,
        instruction=RULES + f"\nYou are the {name} specialist inside Curie. Answer the request you receive using only your tools. "
        "Return compact findings with every figure exactly as the tool returned it, and keep doc_ids for any passage you rely on.",
        tools=tools,
    )


def build_deep(model: str = DEFAULT_MODEL) -> SequentialAgent:
    model = make_model(model)
    talent = _specialist("talent_intelligence", "Talent supply, salaries, demand growth, skills trends and hub cost estimates.",
                         [get_talent_supply, get_skill_trends, estimate_hub_cost], model)
    universe = _specialist("universe", "Peer company benchmarks and location profiles (seat cost, maturity, peers present).",
                           [get_peer_benchmark, get_location_profile], model)
    signals = _specialist("signals", "Market signals: layoffs, hiring surges, new hubs, poaching, leadership moves.",
                          [get_signals], model)
    braindesk = _specialist("braindesk", "Research corpus (RAG): job postings, analyst briefs, methodology notes.",
                            [search_corpus], model)

    planner = LlmAgent(
        name="planner", model=model, output_key="plan",
        instruction=RULES + "\nYou are the planner. Do not answer the question. Write a plan of 3 to 5 bullets: which specialists "
        "(talent_intelligence, universe, signals, braindesk) to ask, and exactly what to ask each. Cover demand, supply, cost and "
        "competitor signals where relevant. If the question is out of scope or outside the data, say so in one bullet.",
    )
    researcher = LlmAgent(
        name="researcher", model=model, output_key="findings",
        instruction=RULES + "\nYou are the researcher. Execute this plan by calling the specialist tools, several in one round where "
        "possible:\n{plan}\n\nThen write the findings as bullets, keeping every figure and doc_id exactly as returned. Note gaps.",
        tools=[AgentTool(talent), AgentTool(universe), AgentTool(signals), AgentTool(braindesk)],
    )
    writer = LlmAgent(
        name="writer", model=model, output_key="brief",
        instruction=RULES + "\nYou are the writer. Using only these findings, write a decision brief.\n\nFINDINGS:\n{findings}\n\n"
        "Use these headings: '#### Answer' (2-3 sentences), '#### Evidence' (bullets or a small table, with doc_id citations), "
        "'#### Risks and watch-outs', '#### Recommendation', '#### Confidence' (high, medium or low and why; mention the data is simulated). "
        "You may call render_chart once with figures from the findings.",
        tools=[render_chart],
    )
    return SequentialAgent(name="curie_deep", description="Curie deep research pipeline.", sub_agents=[planner, researcher, writer])
