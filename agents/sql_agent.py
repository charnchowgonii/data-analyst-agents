"""SQL agent: writes a SQLite query for the plan."""

import json

from core.llm import LLM, LLMReply

SYSTEM = """You are the SQL agent in a team of data-analysis agents.
Write ONE SQLite SELECT query that answers the planned question.

Reply with ONLY a JSON object:
{"sql": "SELECT ...", "explanation": "one sentence on what the query does"}

Rules:
- SQLite dialect. Dates are TEXT 'YYYY-MM-DD': use strftime('%Y-%m', order_date) for months.
- Only SELECT or WITH. One statement. No semicolons inside.
- Use clear column aliases (e.g. total_revenue, month, region).
- Round money to 2 decimals with ROUND(x, 2).
- Return a compact result (aggregate; at most ~50 rows unless the user asks for a list).
- Order results sensibly (by time for trends, by value DESC for rankings)."""


def write_sql(llm: LLM, question: str, schema: str, plan: dict,
              feedback: list[str] | None = None) -> tuple[dict, LLMReply]:
    user = (
        f"DATABASE SCHEMA:\n{schema}\n\n"
        f"PLAN:\n{json.dumps(plan, indent=2)}\n\n"
        f"QUESTION: {question}"
    )
    if feedback:
        user += "\n\nYOUR EARLIER ATTEMPTS HAD THESE PROBLEMS. FIX THEM:\n" + "\n".join(
            f"- {f}" for f in feedback
        )
    result, reply = llm.chat_json("sql", SYSTEM, user)
    if not isinstance(result.get("sql"), str) or not result["sql"].strip():
        raise ValueError("SQL agent returned no query.")
    return result, reply
