"""Offline tests: no API key or network needed. A fake LLM returns scripted replies.

Run:  python -m pytest tests -q      (or: python tests/test_offline.py)
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from agents.chart_agent import build_chart, validate_spec
from agents.validator import extract_numbers, number_check
from core.db import SQLSafetyError, run_query
from core.llm import LLMReply, extract_json
from create_db import build as build_db
from orchestrator import Orchestrator

DB = ROOT / "data" / "test.db"


class FakeLLM:
    """Returns queued replies per agent, in order."""

    def __init__(self, script: dict[str, list[str]]):
        self.script = {k: list(v) for k, v in script.items()}
        self.calls: list[tuple[str, str]] = []
        self.log = lambda msg: None

    def chat(self, agent, system, user):
        self.calls.append((agent, user))
        return LLMReply(self.script[agent].pop(0), f"fake/{agent}", 0.01)

    def chat_json(self, agent, system, user):
        reply = self.chat(agent, system, user)
        return extract_json(reply.text), reply


PLAN = json.dumps({"answerable": True, "restated_question": "Revenue by region",
                   "steps": ["sum revenue per region"], "metrics": [],
                   "needs_chart": True, "chart_hint": "bar"})
GOOD_SQL = json.dumps({"sql": (
    "SELECT c.region, ROUND(SUM(oi.quantity * p.unit_price * (1 - oi.discount)), 2) AS revenue "
    "FROM order_items oi JOIN orders o ON o.order_id = oi.order_id "
    "JOIN customers c ON c.customer_id = o.customer_id "
    "JOIN products p ON p.product_id = oi.product_id "
    "WHERE o.status = 'delivered' GROUP BY c.region ORDER BY revenue DESC"),
    "explanation": "revenue per region"})
CHART = json.dumps({"type": "bar", "x": "region", "y": "revenue", "color": None,
                    "title": "Revenue by region", "horizontal": False})
PASS = json.dumps({"verdict": "pass", "fix_target": "none", "issues": [], "confidence": "high"})


def setup_module(module=None):
    build_db(DB)


def test_extract_json_variants():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('<think>hmm {x}</think> Sure! {"a": {"b": "}"}} done') == {"a": {"b": "}"}}


def test_sql_safety():
    df, _ = run_query(DB, "SELECT COUNT(*) AS n FROM orders;")
    assert df["n"][0] > 1000
    for bad in ["DELETE FROM orders", "SELECT 1; DROP TABLE orders",
                "UPDATE orders SET status='x'", "ATTACH DATABASE 'x.db' AS x"]:
        try:
            run_query(DB, bad)
            raise AssertionError(f"should have rejected: {bad}")
        except SQLSafetyError:
            pass
    # A WITH ... DELETE is blocked by the read-only connection/authorizer
    try:
        run_query(DB, "WITH x AS (SELECT 1) DELETE FROM orders")
        raise AssertionError("should have rejected WITH ... DELETE")
    except Exception as e:
        assert not isinstance(e, AssertionError)


def test_number_check():
    df = pd.DataFrame({"region": ["North", "South"], "revenue": [1234567.0, 98765.5]})
    nums = [n[0] for n in extract_numbers("North had ₹1.23M in 2025, top 2 regions, South ₹98,765.50")]
    assert "2025" not in " ".join(nums)
    check = number_check("North had ₹1.23M and South ₹98,765.50 but East ₹5,000", df)
    assert check["unmatched"] == ["₹5,000"], check


def test_chart_spec():
    df = pd.DataFrame({"month": ["2025-01", "2025-02"], "revenue": [10.0, 12.0]})
    spec = validate_spec({"type": "line", "x": "month", "y": "revenue", "color": "nope"}, df)
    assert spec["color"] is None
    build_chart(spec, df).to_dict()
    try:
        validate_spec({"type": "bar", "x": "month", "y": "missing"}, df)
        raise AssertionError("should reject unknown column")
    except ValueError:
        pass


def test_happy_path():
    llm = FakeLLM({
        "planner": [PLAN], "sql": [GOOD_SQL], "chart": [CHART],
        "insight": ["**North leads.**\n- Something"], "validator": [PASS],
    })
    res = Orchestrator(llm, DB, {"max_sql_attempts": 3, "max_revisions": 1}).run("revenue by region?")
    assert res.error is None, res.error
    assert len(res.df) == 4 and res.chart_spec["type"] == "bar"
    assert res.review["verdict"] == "pass"


def test_sql_retry_and_validator_revision():
    bad_sql = json.dumps({"sql": "SELECT nope FROM orders"})
    fail = json.dumps({"verdict": "fail", "fix_target": "insight",
                       "issues": ["Number X is wrong"], "confidence": "high"})
    llm = FakeLLM({
        "planner": [PLAN], "sql": [bad_sql, GOOD_SQL], "chart": [CHART],
        "insight": ["draft 1", "draft 2"], "validator": [fail, PASS],
    })
    res = Orchestrator(llm, DB, {"max_sql_attempts": 3, "max_revisions": 1}).run("revenue by region?")
    assert res.error is None, res.error
    assert res.answer == "draft 2"
    # The SQL error was fed back to the SQL agent, and the issue to the insight agent
    sql_calls = [u for a, u in llm.calls if a == "sql"]
    assert "no such column" in sql_calls[1]
    insight_calls = [u for a, u in llm.calls if a == "insight"]
    assert "Number X is wrong" in insight_calls[1]


def test_unanswerable():
    plan = json.dumps({"answerable": False, "reason": "No weather data."})
    llm = FakeLLM({"planner": [plan]})
    res = Orchestrator(llm, DB, {}).run("Will it rain?")
    assert "can't answer" in res.answer and res.sql is None


def test_messy_model_replies():
    """Replies with the wrong JSON types must not crash the pipeline."""
    # Planner says "false" as a string -> treated as not answerable
    llm = FakeLLM({"planner": [json.dumps({"answerable": "false", "reason": "No data."})]})
    res = Orchestrator(llm, DB, {}).run("q")
    assert res.error is None and "can't answer" in res.answer

    # SQL agent first returns no query, then a good one; validator gives issues as a string
    fail = json.dumps({"verdict": "fail", "fix_target": "sql", "issues": "wrong join"})
    llm = FakeLLM({
        "planner": [PLAN], "sql": [json.dumps({"explanation": "x"}), GOOD_SQL, GOOD_SQL],
        "chart": [CHART, CHART], "insight": ["a", "b"], "validator": [fail, PASS],
    })
    res = Orchestrator(llm, DB, {"max_sql_attempts": 3, "max_revisions": 1}).run("q")
    assert res.error is None, res.error
    assert res.answer == "b"


def test_semicolon_inside_string_literal():
    df, _ = run_query(DB, "SELECT 'a;b' AS x, '--not a comment' AS y")
    assert df["x"][0] == "a;b" and df["y"][0] == "--not a comment"
    try:
        run_query(DB, "SELECT 'x'; DROP TABLE orders")
        raise AssertionError("should have rejected two statements")
    except SQLSafetyError:
        pass


if __name__ == "__main__":
    setup_module()
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("all tests passed")
