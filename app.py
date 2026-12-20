"""Streamlit UI for the multi-agent data analyst.

Run:  streamlit run app.py
"""

import os
from pathlib import Path

import streamlit as st
import yaml
from dotenv import load_dotenv

from agents.chart_agent import build_chart
from core.llm import LLM
from create_db import DB_PATH, build as build_db
from orchestrator import Event, Orchestrator, RunResult

ROOT = Path(__file__).parent
load_dotenv(ROOT / ".env")

AGENTS = {
    "planner": (":material/route:", "Planner"),
    "sql": (":material/database:", "SQL agent"),
    "chart": (":material/bar_chart:", "Chart agent"),
    "insight": (":material/lightbulb:", "Insight agent"),
    "validator": (":material/verified:", "Validator"),
    "system": (":material/settings:", "System"),
}

SUGGESTIONS = {
    ":blue[:material/trending_up:] Monthly revenue trend": "What was the monthly revenue in 2025?",
    ":green[:material/map:] Best region": "Which region had the highest revenue, and how do the others compare?",
    ":orange[:material/category:] Category profit": "What is the profit by product category?",
    ":violet[:material/undo:] Return rate": "Which product has the highest return rate?",
}

st.set_page_config(page_title="Multi-agent data analyst", page_icon=":material/analytics:",
                   layout="wide")


@st.cache_data
def load_config() -> dict:
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_api_key() -> str | None:
    key = os.environ.get("OPENROUTER_API_KEY")
    if key:
        return key
    try:
        return st.secrets.get("OPENROUTER_API_KEY")
    except Exception:  # no secrets.toml
        return None


@st.cache_resource
def get_orchestrator(api_key: str) -> Orchestrator:
    if not DB_PATH.exists():
        build_db()
    config = load_config()
    return Orchestrator(LLM(config, api_key=api_key), DB_PATH, config)


def label_for(ev: Event) -> str:
    icon, name = AGENTS.get(ev.agent, AGENTS["system"])
    return f"{icon} **{name}** · {ev.title}"


def render_event_detail(ev: Event) -> None:
    d = ev.detail
    if ev.agent == "planner" and "plan" in d:
        p = d["plan"]
        st.markdown(f"**Question:** {p.get('restated_question', '')}")
        for step in p.get("steps", []):
            st.markdown(f"- {step}")
        if p.get("metrics"):
            st.caption("Metrics: " + "; ".join(p["metrics"]))
    elif ev.agent == "sql" and "sql" in d:
        st.code(d["sql"], language="sql")
        if d.get("explanation"):
            st.caption(d["explanation"])
    elif ev.agent == "chart" and "spec" in d:
        st.json(d["spec"], expanded=False)
    elif ev.agent == "insight" and "answer" in d:
        st.markdown(d["answer"])
    elif ev.agent == "validator" and "review" in d:
        r = d["review"]
        for issue in r.get("issues", []):
            st.markdown(f"- {issue}")
        n = d.get("numbers", {})
        st.caption(f"Code check: {len(n.get('checked', []))} numbers checked, "
                   f"not found directly in the result: {n.get('unmatched') or 'none'} · "
                   f"confidence: {r.get('confidence', '?')}")
    elif "message" in d:
        st.error(d["message"])
    if d.get("model"):
        secs = f" · {d['seconds']:.1f}s" if d.get("seconds") else ""
        st.caption(f"Model: `{d['model']}`{secs}")


def render_result(res: RunResult, key: str) -> None:
    """Final answer, chart, table and SQL for one run."""
    if res.error:
        st.error(res.error, icon=":material/error:")
        return
    if res.answer:
        st.markdown(res.answer)
    if res.review:
        with st.container(horizontal=True):
            if res.review["verdict"] == "pass":
                st.badge("Validated", icon=":material/verified:", color="green")
            else:
                st.badge("Validator has concerns", icon=":material/warning:", color="orange",
                         help="; ".join(res.review.get("issues", [])))
            st.badge(f"{res.seconds:.0f}s", icon=":material/timer:", color="gray")
    if res.chart_spec is not None and res.df is not None:
        try:
            st.altair_chart(build_chart(res.chart_spec, res.df), key=f"chart_{key}",
                            alt=res.chart_spec.get("title") or "Result chart")
        except Exception as e:
            st.caption(f"Could not draw the chart: {e}")
    if res.df is not None:
        with st.expander(f":material/table: Data ({len(res.df)} rows"
                         f"{', truncated' if res.truncated else ''})"):
            st.dataframe(res.df, hide_index=True, alt="Query result")
    if res.sql:
        with st.expander(":material/code: SQL"):
            st.code(res.sql, language="sql")


def replay_trace(res: RunResult) -> None:
    """Collapsed agent timeline for messages from history."""
    finished = [e for e in res.events if e.phase != "start"]
    if not finished:
        return
    with st.expander(f"Agent trace ({len(finished)} steps)", type="compact"):
        for ev in finished:
            with st.expander(label_for(ev), type="step"):
                render_event_detail(ev)


def history_text(messages: list[dict], max_turns: int = 2) -> str:
    """Short context of earlier turns so follow-up questions work."""
    lines = []
    pairs = [m for m in messages if m["role"] == "assistant"][-max_turns:]
    for m in pairs:
        res: RunResult = m["result"]
        answer_lines = (res.answer or "").strip().splitlines()
        first_line = answer_lines[0] if answer_lines else ""
        lines.append(f"Q: {res.question}\nA: {first_line}")
    return "\n".join(lines)


# ---------- Page ----------

if "messages" not in st.session_state:
    st.session_state.messages = []

config = load_config()
api_key = get_api_key()

with st.sidebar:
    st.header(":material/hub: Agents")
    for agent in ("planner", "sql", "chart", "insight", "validator"):
        icon, name = AGENTS[agent]
        models = config["agents"][agent]["models"]
        st.markdown(f"{icon} **{name}**")
        st.caption(" → ".join(f"`{m}`" for m in models))
    st.caption("Edit `config.yaml` to change models. Each agent falls back to the next model "
               "if one fails.")
    st.divider()
    st.subheader(":material/database: Dataset")
    st.caption("Synthetic e-commerce sales, 2024–2025: customers, products, orders, order_items.")
    if st.button("Clear chat", icon=":material/delete_sweep:"):
        st.session_state.messages = []
        st.session_state.pop("suggestion", None)
        st.rerun()

st.title(":material/analytics: Multi-agent data analyst")
st.caption("Ask a question about the sales data. Five agents plan, query, chart, explain, "
           "and check the answer.")

if not api_key:
    st.warning("Add your OpenRouter key to a `.env` file in this folder: "
               "`OPENROUTER_API_KEY=...` (see `.env.example`), then restart the app.",
               icon=":material/key:")
    st.stop()

orchestrator = get_orchestrator(api_key)

for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            replay_trace(msg["result"])
            render_result(msg["result"], key=str(i))

prompt = st.chat_input("Ask about revenue, products, regions, returns…", submit_mode="disable")

suggestion_slot = st.empty()
if not st.session_state.messages and not prompt:
    picked = suggestion_slot.pills("Try asking", list(SUGGESTIONS.keys()),
                                   label_visibility="collapsed", key="suggestion")
    if picked:
        prompt = SUGGESTIONS[picked]

if prompt:
    suggestion_slot.empty()
    history = history_text(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        outer = st.status(":shimmer[Agents are working]", type="compact", expanded=True)
        state = {"box": None}

        def on_event(ev: Event) -> None:
            with outer:
                if ev.phase == "start":
                    state["box"] = st.status(label_for(ev), type="step", expanded=False)
                    return
                if ev.phase == "log":
                    target = state["box"] or st.status(label_for(ev), type="step",
                                                       state="complete")
                    with target:
                        st.caption(ev.title)
                    return
                box = state["box"] or st.status(label_for(ev), type="step")
                with box:
                    render_event_detail(ev)
                box.update(label=label_for(ev),
                           state="complete" if ev.phase == "done" else "error")
                state["box"] = None

        result = orchestrator.run(prompt, history=history, on_event=on_event)
        steps = len([e for e in result.events if e.phase != "start"])
        outer.update(label=f"Agent trace ({steps} steps, {result.seconds:.0f}s)",
                     state="error" if result.error else "complete", expanded=False)
        render_result(result, key=str(len(st.session_state.messages)))

    st.session_state.messages.append({"role": "assistant", "result": result})
