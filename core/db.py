"""Read-only database access for the SQL agent.

Safety layers (model-written SQL is untrusted):
1. The database is opened in read-only mode.
2. Only a single SELECT / WITH statement is accepted.
3. A SQLite authorizer denies anything other than reading.
4. A progress handler stops queries that run too long.
"""

import re
import sqlite3
import time
from pathlib import Path

import pandas as pd

MAX_ROWS = 1000
QUERY_TIMEOUT_S = 10


class SQLSafetyError(ValueError):
    pass


def _connect(db_path: Path) -> sqlite3.Connection:
    uri = f"file:{Path(db_path).resolve().as_posix()}?mode=ro"
    return sqlite3.connect(uri, uri=True, check_same_thread=False)


def get_schema(db_path: Path) -> str:
    """Schema text (CREATE statements with comments) plus 3 sample rows per table."""
    con = _connect(db_path)
    try:
        parts = []
        tables = con.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='table' ORDER BY name"
        ).fetchall()
        for name, sql in tables:
            sample = pd.read_sql_query(f'SELECT * FROM "{name}" LIMIT 3', con)
            count = con.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
            parts.append(
                f"{sql.strip()}\n-- {count} rows. Sample:\n"
                f"{sample.to_string(index=False)}"
            )
        return "\n\n".join(parts)
    finally:
        con.close()


def clean_sql(sql: str) -> str:
    sql = sql.strip()
    sql = re.sub(r"^```(?:sql)?\s*|\s*```$", "", sql, flags=re.IGNORECASE).strip()
    sql = sql.rstrip(";").strip()
    # Remove string literals, quoted identifiers and comments before checking, so a ';'
    # or '--' inside a string (e.g. WHERE name LIKE '%;%') is not mistaken for SQL.
    no_comments = re.sub(r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"|--[^\n]*|/\*.*?\*/", " ",
                         sql, flags=re.DOTALL).strip()
    if ";" in no_comments:
        raise SQLSafetyError("Only one SQL statement is allowed.")
    if not re.match(r"^(select|with)\b", no_comments, flags=re.IGNORECASE):
        raise SQLSafetyError("Only SELECT queries are allowed.")
    return sql


_ALLOWED_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}
# Recursive CTEs report this action on some SQLite versions
if hasattr(sqlite3, "SQLITE_RECURSIVE"):
    _ALLOWED_ACTIONS.add(sqlite3.SQLITE_RECURSIVE)


def _authorizer(action, arg1, arg2, dbname, source):
    return sqlite3.SQLITE_OK if action in _ALLOWED_ACTIONS else sqlite3.SQLITE_DENY


def run_query(db_path: Path, sql: str) -> tuple[pd.DataFrame, bool]:
    """Run a validated read-only query. Returns (dataframe, truncated)."""
    sql = clean_sql(sql)
    con = _connect(db_path)
    try:
        con.set_authorizer(_authorizer)
        deadline = time.monotonic() + QUERY_TIMEOUT_S
        con.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
        cur = con.execute(sql)
        cols = [c[0] for c in cur.description or []]
        rows = cur.fetchmany(MAX_ROWS + 1)
        truncated = len(rows) > MAX_ROWS
        return pd.DataFrame(rows[:MAX_ROWS], columns=cols), truncated
    except sqlite3.OperationalError as e:
        if "interrupted" in str(e):
            raise SQLSafetyError(f"Query took longer than {QUERY_TIMEOUT_S}s and was stopped.")
        raise
    finally:
        con.close()
