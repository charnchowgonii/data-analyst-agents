# Multi-agent data analyst

Ask questions about sales data in plain English. Five AI agents work together to answer:

| Agent | Job |
|---|---|
| **Planner** | Decides if the question can be answered, restates it precisely, and plans the metrics |
| **SQL agent** | Writes a SQLite query. If the query fails, it gets the error message back and retries |
| **Chart agent** | Picks a chart (bar / line / area / scatter / pie) as a JSON spec, and the app draws it |
| **Insight agent** | Writes a short answer using only numbers from the query result |
| **Validator** | Checks the SQL and the answer, using a different model. It can send the work back for one fix |

```
Question → Planner → SQL agent ⟲ retry on error → Chart agent → Insight agent → Validator
                         ↑                                          ↑               │
                         └──────── "query is wrong" ────────────────┴── "fix it" ───┘
```

It runs on **free OpenRouter models**. Each agent has a list of models to try in order, so if one is rate-limited or down, the next one takes over.

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env      # then open .env and paste your OpenRouter key
python create_db.py         # builds data/sample.db
streamlit run app.py
```

> If `pip install` fails with "The filename or extension is too long", the folder path is too deep for Windows. Move the project somewhere shorter, such as `C:\projects\data-analyst-agents`.

## Project layout

```
agents/          one file per agent (prompt + logic)
core/llm.py      OpenRouter client, model fallback, JSON parsing
core/db.py       read-only SQL execution with safety checks
orchestrator.py  passes work between agents, logs every step
app.py           Streamlit chat UI with a live agent timeline
config.yaml      which model each agent uses
create_db.py     synthetic e-commerce dataset (2024–2025)
tests/           offline tests with a fake LLM (no key needed)
logs/trace.jsonl every agent step, for debugging
```

## Safety

- Model-written SQL runs on a **read-only** connection. Only one `SELECT`/`WITH` statement is allowed, an authorizer blocks any write, and queries stop after 10 seconds.
- Model-written code is never executed. The chart agent returns a spec that the app checks against the real columns before drawing.
- Free models may log prompts, so use public or sample data only.

## Changing models

Edit `config.yaml`. Free models change often: see https://openrouter.ai/models and filter by price: free. To use a paid model, put its ID first in an agent's list.

## Tests

```powershell
python tests/test_offline.py
```

## Ideas to extend

- Let users upload their own CSV (load it into SQLite).
- Add a "data cleaning" agent that profiles columns before the SQL agent runs.
- Track the validator's pass rate per model, to see which free models work best for each role.
- Add memory so follow-up questions ("now only for 2024") reuse the last query.
