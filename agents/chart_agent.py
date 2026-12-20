"""Chart agent: picks a chart for the query result.

It returns a small JSON chart spec instead of code, and the app draws it.
That avoids running model-written code on your machine, and free models
get a spec right far more often than they get plotting code right.
"""

import altair as alt
import pandas as pd

from core.llm import LLM, LLMReply

CHART_TYPES = {"bar", "line", "area", "scatter", "pie"}

SYSTEM = """You are the chart agent in a team of data-analysis agents.
Pick the best chart for a query result.

Reply with ONLY a JSON object:
{
  "type": "bar" | "line" | "area" | "scatter" | "pie",
  "x": "column name for the x axis (or the category for pie)",
  "y": "column name for the numeric value",
  "color": "optional column name to split series, or null",
  "title": "short chart title",
  "horizontal": true or false
}
Rules:
- Use ONLY column names from the given list, spelled exactly.
- line/area for time trends, bar for comparing categories, scatter for two numeric columns,
  pie only for shares of a whole with at most 6 categories.
- horizontal bars are good when category names are long."""


def suggest_chart(llm: LLM, question: str, df: pd.DataFrame,
                  hint: str = "") -> tuple[dict, LLMReply]:
    cols = {c: str(t) for c, t in df.dtypes.items()}
    user = (
        f"QUESTION: {question}\n"
        f"CHART HINT FROM PLANNER: {hint or 'none'}\n"
        f"COLUMNS AND TYPES: {cols}\n"
        f"FIRST ROWS:\n{df.head(8).to_string(index=False)}\n"
        f"TOTAL ROWS: {len(df)}"
    )
    spec, reply = llm.chat_json("chart", SYSTEM, user)
    return validate_spec(spec, df), reply


def validate_spec(spec: dict, df: pd.DataFrame) -> dict:
    """Check the spec against the dataframe; raise ValueError if it can't be drawn."""
    cols = list(df.columns)
    if spec.get("type") not in CHART_TYPES:
        raise ValueError(f"Unknown chart type {spec.get('type')!r}")
    for key in ("x", "y"):
        if spec.get(key) not in cols:
            raise ValueError(f"Chart column {spec.get(key)!r} is not in the result {cols}")
    if spec.get("color") not in cols:
        spec["color"] = None
    if not pd.api.types.is_numeric_dtype(df[spec["y"]]):
        raise ValueError(f"y column {spec['y']!r} is not numeric")
    return spec


def build_chart(spec: dict, df: pd.DataFrame) -> alt.Chart:
    x, y, color, kind = spec["x"], spec["y"], spec.get("color"), spec["type"]
    title = spec.get("title") or ""
    base = alt.Chart(df, title=title)

    if kind == "pie":
        chart = base.mark_arc().encode(
            theta=alt.Theta(f"{y}:Q"),
            color=alt.Color(f"{x}:N"),
            tooltip=[x, y],
        )
        return chart

    x_type = "T" if _looks_like_date(df[x]) else ("Q" if pd.api.types.is_numeric_dtype(df[x]) else "N")
    if kind == "scatter":
        mark = base.mark_circle(size=70)
    elif kind == "line":
        mark = base.mark_line(point=True)
    elif kind == "area":
        mark = base.mark_area(opacity=0.7)
    else:
        mark = base.mark_bar()

    if kind == "bar" and spec.get("horizontal"):
        enc = dict(y=alt.Y(f"{x}:N", sort="-x", title=x), x=alt.X(f"{y}:Q", title=y))
    else:
        sort = "-y" if kind == "bar" and x_type == "N" else None
        enc = dict(x=alt.X(f"{x}:{x_type}", sort=sort, title=x), y=alt.Y(f"{y}:Q", title=y))
    if color:
        enc["color"] = alt.Color(f"{color}:N")
    tooltip = [c for c in (x, y, color) if c]
    return mark.encode(**enc, tooltip=tooltip)


def _looks_like_date(s: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(s):
        return True
    if s.dtype != object or s.empty:
        return False
    sample = s.dropna().astype(str).head(10)
    return bool(len(sample)) and sample.str.match(r"^\d{4}-\d{2}(-\d{2})?$").all()
