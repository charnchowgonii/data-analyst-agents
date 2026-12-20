"""Planner agent: decides whether the question can be answered and how."""

from core.llm import LLM, LLMReply

SYSTEM = """You are the planning agent in a team of data-analysis agents.
You get a user's question and a SQLite database schema.
Decide if the question can be answered from this data, and plan the analysis.

Reply with ONLY a JSON object:
{
  "answerable": true or false,
  "reason": "if not answerable, explain why in one sentence; else empty",
  "restated_question": "the question made precise (time range, metric, grouping)",
  "steps": ["short step 1", "short step 2"],
  "metrics": ["how each metric is computed, e.g. revenue = quantity * unit_price * (1 - discount)"],
  "needs_chart": true or false,
  "chart_hint": "e.g. 'line chart of monthly revenue' or empty"
}
Rules:
- Use only tables and columns that exist in the schema.
- If the user asks about something not in the data, answerable is false.
- needs_chart is true for trends, comparisons across groups, or distributions;
  false for a single number or a yes/no answer."""


def plan(llm: LLM, question: str, schema: str, history: str = "") -> tuple[dict, LLMReply]:
    user = f"DATABASE SCHEMA:\n{schema}\n\n"
    if history:
        user += f"EARLIER CONVERSATION (for context):\n{history}\n\n"
    user += f"QUESTION: {question}"
    result, reply = llm.chat_json("planner", SYSTEM, user)
    result["answerable"] = _as_bool(result.get("answerable", True))
    result["needs_chart"] = _as_bool(result.get("needs_chart", False))
    for key in ("steps", "metrics"):
        value = result.get(key) or []
        result[key] = value if isinstance(value, list) else [value]
    result.setdefault("restated_question", question)
    return result, reply


def _as_bool(value) -> bool:
    """Models sometimes write booleans as strings ("false"), which are truthy in Python."""
    if isinstance(value, str):
        return value.strip().lower() in ("true", "yes", "1")
    return bool(value)
