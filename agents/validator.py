"""Validator agent: checks the SQL and the written answer before the user sees them.

Two layers:
1. A code check (no LLM): every number in the answer is looked up in the query result.
2. An LLM review, using a different model from the SQL agent, that gets the code
   check's findings and decides pass / fail and who has to fix it.
"""

import json
import re

import numpy as np
import pandas as pd

from core.llm import LLM, LLMReply

SYSTEM = """You are the validator agent in a team of data-analysis agents.
Check the work of the other agents before it is shown to the user. Be strict but fair.

Check:
1. Does the SQL actually answer the question? (right tables, joins, filters, grouping, metric formula)
2. Is every number in the written answer supported by the query result?
   An automated check lists numbers it could NOT find in the result. Those may still be fine
   if correctly derived (sums, differences, percentages) - verify them.
3. Does the answer overclaim (causes, predictions) beyond what the data shows?

Reply with ONLY a JSON object:
{
  "verdict": "pass" or "fail",
  "fix_target": "none" | "sql" | "insight",
  "issues": ["specific problem 1", "..."],
  "confidence": "high" | "medium" | "low"
}
Use fix_target "sql" if the query itself is wrong, "insight" if only the written answer is wrong.
Minor wording issues are not a fail."""

_NUM_RE = re.compile(
    r"(?<![\w.])(?:₹|rs\.?\s*|inr\s*)?(-?\d[\d,]*(?:\.\d+)?)\s*(%|k|m|bn|b|l|lakh|lakhs|cr|crore|crores)?(?![\w])",
    re.IGNORECASE,
)
_SCALE = {"k": 1e3, "m": 1e6, "b": 1e9, "bn": 1e9, "l": 1e5, "lakh": 1e5, "lakhs": 1e5,
          "cr": 1e7, "crore": 1e7, "crores": 1e7}


def extract_numbers(text: str) -> list[tuple[str, float, bool]]:
    """Return (original text, value, is_percent) for numbers worth checking."""
    found = []
    for m in _NUM_RE.finditer(text):
        raw, suffix = m.group(1), (m.group(2) or "").lower()
        try:
            value = float(raw.replace(",", ""))
        except ValueError:
            continue
        is_pct = suffix == "%"
        value *= _SCALE.get(suffix, 1)
        # Skip years and small integers (ranks, counts like "top 5", months)
        if not suffix and value.is_integer() and (abs(value) <= 31 or 1900 <= value <= 2100):
            continue
        found.append((m.group(0).strip(), value, is_pct))
    return found


def number_check(answer: str, df: pd.DataFrame) -> dict:
    """Look up each number from the answer in the result table."""
    numeric = df.select_dtypes(include="number").to_numpy(dtype=float).ravel()
    numeric = numeric[~np.isnan(numeric)] if numeric.size else numeric
    checked, unmatched = [], []
    for raw, value, is_pct in extract_numbers(answer):
        candidates = [value] + ([value / 100] if is_pct else [])
        ok = any(
            numeric.size and np.any(np.abs(numeric - c) <= max(abs(c) * 0.015, 0.006))
            for c in candidates
        )
        checked.append(raw)
        if not ok:
            unmatched.append(raw)
    return {"checked": checked, "unmatched": unmatched}


def validate(llm: LLM, question: str, plan: dict, sql: str, df: pd.DataFrame,
             answer: str) -> tuple[dict, dict, LLMReply]:
    numbers = number_check(answer, df)
    table = df.head(60).to_string(index=False) if not df.empty else "(no rows)"
    user = (
        f"QUESTION: {question}\n\n"
        f"PLAN:\n{json.dumps(plan, indent=2)}\n\n"
        f"SQL:\n{sql}\n\n"
        f"QUERY RESULT ({len(df)} rows):\n{table}\n\n"
        f"WRITTEN ANSWER:\n{answer}\n\n"
        f"AUTOMATED NUMBER CHECK: checked {len(numbers['checked'])} numbers; "
        f"not found directly in the result: {numbers['unmatched'] or 'none'}"
    )
    review, reply = llm.chat_json("validator", SYSTEM, user)
    review["verdict"] = "pass" if str(review.get("verdict", "")).lower() == "pass" else "fail"
    if review.get("fix_target") not in ("none", "sql", "insight"):
        review["fix_target"] = "insight" if review["verdict"] == "fail" else "none"
    # Models sometimes return issues as one string or null; the orchestrator needs a list.
    issues = review.get("issues") or []
    if not isinstance(issues, list):
        issues = [issues]
    review["issues"] = [str(i) for i in issues if i]
    return review, numbers, reply
