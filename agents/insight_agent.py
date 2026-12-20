"""Insight agent: turns the query result into a short written answer."""

import pandas as pd

from core.llm import LLM, LLMReply

SYSTEM = """You are the insight agent in a team of data-analysis agents.
Write a short answer to the user's question based ONLY on the query result.

Format (Markdown, no JSON):
- First line: a direct one-sentence answer in bold.
- Then 2-4 bullet points with the key findings (highest/lowest, trends, notable gaps).
- Use numbers exactly as they appear in the result (you may round, e.g. 1,234,567 -> 1.23M).
- Currency is INR (use the ₹ sign).
- Never invent numbers that are not in the result or directly computed from it.
- If the result is empty, say no matching data was found."""


def write_insight(llm: LLM, question: str, sql: str, df: pd.DataFrame,
                  truncated: bool, feedback: list[str] | None = None) -> LLMReply:
    table = df.head(60).to_string(index=False) if not df.empty else "(no rows)"
    user = (
        f"QUESTION: {question}\n\n"
        f"SQL USED:\n{sql}\n\n"
        f"QUERY RESULT ({len(df)} rows{', truncated' if truncated else ''}"
        f"{', first 60 shown' if len(df) > 60 else ''}):\n{table}"
    )
    if feedback:
        user += "\n\nA REVIEWER FOUND THESE PROBLEMS IN YOUR LAST ANSWER. FIX THEM:\n" + "\n".join(
            f"- {f}" for f in feedback
        )
    return llm.chat("insight", SYSTEM, user)
