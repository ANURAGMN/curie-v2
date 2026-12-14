### Start here: a 5-minute tour

Curie v2 is my version of Draup's Curie: an agent that answers hiring, location and skills questions from a talent data graph. It shows how it reached each answer and checks its own accuracy. **All data is simulated:** the companies are fictional and every figure is synthetic.

#### What to try, tab by tab

| Tab | What it shows | Try this |
|---|---|---|
| **Ask Curie** | The agent. *Quick answer* is one agent with 8 tools. *Deep Research* (sidebar) runs a planner, a researcher that calls 4 specialist agents, and a writer. | Click **Quick · Which company is hiring a Pricing Analyst in Kraków…**, then open **Agent trace** and **Sources** under the answer. Then try **Deep · Bengaluru or Warsaw…**, which takes about a minute and usually ends with a chart. |
| **Data graph** | The structured data the tools read: talent supply, skills, peer companies, signals. | Pick a role to see talent pools and salaries by city. |
| **Corpus & retrieval** | The RAG index over 108 job postings, analyst briefs and methodology notes. Hybrid search: keyword (BM25) plus Gemini embeddings. | Search "retention GenAI Bengaluru" to see what each method ranked before they were combined. |
| **GraphRAG** | The same data as a graph (176 nodes, 974 edges). Scores every piece of evidence on meaning, graph distance, recency and whether it links the question's entities, then shows each step and score. | Ask the Transitly competitor example, then open the score table under *How this answer was retrieved*. Click **Run retrieval eval** to compare the scoring against the previous method. |
| **Evals** | A 16-case test suite: retrieval, hallucination traps and out-of-scope refusals. | Click **Run eval**. It makes dozens of model calls, so run it once. |
| **Telemetry** | Every question is logged: error rate, empty answers, p50/p95 latency, tokens and cost per query, thumbs feedback. | Use the read-only **SQL console** presets, e.g. *Ungrounded answers*. |
| **How it works** | Architecture diagram and design choices. | |

#### How to read an answer

Each answer ends with a line like `quick · gemini-3.5-flash-lite · 2.6s · 4,559 tokens · ~$0.0019 · 4/4 figures grounded · 2 citations`.

- **Figures grounded:** each number in the answer is matched against the tool output it came from. A figure the model invented shows up as *unmatched*.
- **Citations:** each `[JD-0028]` or `[F3]` must point to a real source; a made-up ID is flagged.
- **Out of scope:** ask about something the data doesn't cover (e.g. Mumbai) and Curie should say so instead of guessing.

#### Good to know

- **Free-tier model.** The app runs on Gemini's free tier. The sidebar's **Model health** shows which models have quota left, and Curie switches to the next one on its own if a model is busy. If an answer is slow, retry or pick another model.
- **Session limit.** Each browser session can ask a limited number of questions (counter in the sidebar).
- **Telemetry resets** when Streamlit Cloud restarts the app.
- **Code:** [github.com/ANURAGMN/curie-v2](https://github.com/ANURAGMN/curie-v2). The `puppygraph/` folder runs the same graph on PuppyGraph locally.
