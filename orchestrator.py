"""Orchestrator: passes work between the agents.

    Planner -> SQL agent (retries on errors) -> Chart agent -> Insight agent -> Validator
                   ^                                              ^             |
                   |______________ "sql is wrong" ________________|__ "fix" ____|

Every step is reported through `on_event` (for the UI) and written to logs/trace.jsonl.
"""

import json
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from agents.chart_agent import suggest_chart
from agents.insight_agent import write_insight
from agents.planner import plan as make_plan
from agents.sql_agent import write_sql
from agents.validator import validate
from core.db import SQLSafetyError, get_schema, run_query
from core.llm import LLM, AllModelsFailed

LOG_DIR = Path(__file__).parent / "logs"


@dataclass
class Event:
    agent: str            # planner / sql / chart / insight / validator / system
    phase: str            # start / done / error / log
    title: str
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunResult:
    question: str
    plan: dict | None = None
    sql: str | None = None
    sql_explanation: str | None = None
    df: pd.DataFrame | None = None
    truncated: bool = False
    chart_spec: dict | None = None
    answer: str | None = None
    review: dict | None = None
    number_check: dict | None = None
    error: str | None = None
    events: list[Event] = field(default_factory=list)
    seconds: float = 0.0


class Orchestrator:
    def __init__(self, llm: LLM, db_path: Path, config: dict):
        self.llm = llm
        self.db_path = Path(db_path)
        self.config = config
        self.schema = get_schema(self.db_path)
        LOG_DIR.mkdir(exist_ok=True)

    def run(self, question: str, history: str = "",
            on_event: Callable[[Event], None] | None = None) -> RunResult:
        result = RunResult(question=question)
        t_start = time.monotonic()

        def emit(agent, phase, title, **detail):
            ev = Event(agent, phase, title, detail)
            result.events.append(ev)
            self._log(question, ev)
            if on_event:
                on_event(ev)

        # Route model-fallback messages to the trace too
        self.llm.log = lambda msg: emit("system", "log", msg)

        try:
            self._pipeline(question, history, result, emit)
        except AllModelsFailed as e:
            result.error = (
                f"{e}\n\nFree models are often rate-limited or busy. "
                "Wait a minute and try again, or add other models in config.yaml."
            )
            emit("system", "error", "All models failed", message=str(e))
        except Exception as e:  # keep the UI alive and show what broke
            result.error = f"{type(e).__name__}: {e}"
            emit("system", "error", "Unexpected error", message=result.error)
        result.seconds = time.monotonic() - t_start
        return result

    def _pipeline(self, question, history, result: RunResult, emit):
        cfg = self.config

        # 1. Planner
        emit("planner", "start", "Planning the analysis")
        plan, reply = make_plan(self.llm, question, self.schema, history)
        result.plan = plan
        emit("planner", "done", "Plan ready", plan=plan, model=reply.model, seconds=reply.seconds)
        if not plan.get("answerable", True):
            result.answer = (
                "**I can't answer that from this dataset.** "
                + (plan.get("reason") or "The data doesn't contain that information.")
            )
            return
        q = plan.get("restated_question") or question

        sql_feedback: list[str] = []
        insight_feedback: list[str] = []
        revisions = 0
        redo_sql = True

        while True:
            if redo_sql:
                # 2. SQL agent, retrying with the error message when a query fails
                df = None
                for attempt in range(1, cfg.get("max_sql_attempts", 3) + 1):
                    emit("sql", "start", f"Writing SQL (attempt {attempt})")
                    try:
                        sql_out, reply = write_sql(self.llm, q, self.schema, plan, sql_feedback)
                    except ValueError as e:  # no JSON / no query in the reply: use up an attempt
                        sql_feedback.append(f"Your reply could not be used: {e} "
                                            'Reply with JSON like {"sql": "SELECT ...", "explanation": "..."}.')
                        emit("sql", "error", f"Unusable reply: {e}")
                        continue
                    sql = sql_out["sql"]
                    try:
                        df, truncated = run_query(self.db_path, sql)
                    except (SQLSafetyError, sqlite3.Error, pd.errors.DatabaseError) as e:
                        sql_feedback.append(f"This query failed with error '{e}':\n{sql}")
                        emit("sql", "error", f"Query failed: {e}", sql=sql, model=reply.model)
                        continue
                    emit("sql", "done", f"Query returned {len(df)} rows", sql=sql,
                         explanation=sql_out.get("explanation", ""), rows=len(df),
                         preview=df.head(10).to_dict("records"),
                         model=reply.model, seconds=reply.seconds)
                    break
                if df is None:
                    raise RuntimeError("The SQL agent could not write a working query. "
                                       "Try rephrasing the question.")
                result.sql, result.df, result.truncated = sql, df, truncated
                result.sql_explanation = sql_out.get("explanation", "")

                # 3. Chart agent (only when useful)
                result.chart_spec = None
                if plan.get("needs_chart") and len(df) > 1 and len(df.columns) >= 2:
                    emit("chart", "start", "Choosing a chart")
                    try:
                        spec, reply = suggest_chart(self.llm, q, df, plan.get("chart_hint", ""))
                        result.chart_spec = spec
                        emit("chart", "done", f"{spec['type'].title()} chart of {spec['y']} by {spec['x']}",
                             spec=spec, model=reply.model, seconds=reply.seconds)
                    except (ValueError, KeyError, json.JSONDecodeError) as e:
                        emit("chart", "error", f"Skipped chart: {e}")

            # 4. Insight agent
            emit("insight", "start", "Writing the answer")
            reply = write_insight(self.llm, q, result.sql, result.df, result.truncated,
                                  insight_feedback)
            result.answer = reply.text
            emit("insight", "done", "Answer drafted", answer=reply.text,
                 model=reply.model, seconds=reply.seconds)

            # 5. Validator
            emit("validator", "start", "Checking the work")
            review, numbers, reply = validate(self.llm, q, plan, result.sql, result.df, result.answer)
            result.review, result.number_check = review, numbers
            passed = review["verdict"] == "pass"
            emit("validator", "done" if passed else "error",
                 "Passed" if passed else f"Found problems ({review['fix_target']})",
                 review=review, numbers=numbers, model=reply.model, seconds=reply.seconds)

            if passed or revisions >= cfg.get("max_revisions", 1):
                return
            revisions += 1
            if review["fix_target"] == "sql":
                sql_feedback = [f"A reviewer rejected this query:\n{result.sql}"] + review["issues"]
                insight_feedback = []
                redo_sql = True
            else:
                insight_feedback = review["issues"]
                redo_sql = False
            emit("system", "log", f"Revision {revisions}: sending back to the "
                                  f"{'SQL' if redo_sql else 'insight'} agent")

    def _log(self, question: str, ev: Event):
        record = {"time": datetime.now().isoformat(timespec="seconds"), "question": question,
                  "agent": ev.agent, "phase": ev.phase, "title": ev.title, "detail": ev.detail}
        with open(LOG_DIR / "trace.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str, ensure_ascii=False) + "\n")
