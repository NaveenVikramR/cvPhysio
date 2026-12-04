"""Progress: the patient's sessions over time for the chosen exercise."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from src.feature_extraction import EXERCISES
from src import rules as rules_module
from src.feedback import rule_label
from src.tracking import load_history, rule_pass_rates
from ui.components import current_exercise, esc, hero, history_frame, kpi, nice_time, require_patient

TEAL = "#0F766E"


def physio_messages(history: list[dict], limit: int = 3) -> None:
    """The physio's replies to the most recent sessions, newest first."""
    replies = [s for s in reversed(history) if s.get("physio_reply")][:limit]
    for s in replies:
        st.markdown(f"<div class='cv-card'><h4>Message from your physio</h4>"
                    f"<div>{esc(s['physio_reply'])}</div>"
                    f"<div class='cv-muted'>About your session on {esc(nice_time(s.get('started_at')))}"
                    + (f" · you said: “{esc(s['patient_note'][:120])}”" if s.get("patient_note") else "")
                    + "</div></div>", unsafe_allow_html=True)


def render() -> None:
    pid = require_patient()
    exercise = current_exercise()
    hero(f"Progress: {EXERCISES[exercise]}", "How form and volume have changed across sessions.")
    history = [s for s in load_history(pid, exercise=exercise) if s.get("total_reps", 0) > 0]
    physio_messages(history)
    df = history_frame(history)
    if df.empty:
        st.info("No completed sessions with reps yet. Run a live session to start the history.")
        return

    first, last = df.iloc[0], df.iloc[-1]
    c1, c2, c3, c4 = st.columns(4)
    kpi(c1, len(df), "sessions")
    kpi(c2, int(df["reps"].sum()), "total reps")
    kpi(c3, f"{last['good form %']:.0f}%" if pd.notna(last["good form %"]) else "n/a", "good form, latest")
    if len(df) > 1 and pd.notna(first["good form %"]) and pd.notna(last["good form %"]):
        delta = last["good form %"] - first["good form %"]
        kpi(c4, f"{delta:+.0f} pts", "since first session")
    else:
        kpi(c4, "—", "since first session")

    st.markdown("#### Good-form rate per session")
    line = alt.Chart(df).mark_line(point=alt.OverlayMarkDef(size=70, filled=True, color=TEAL), color=TEAL, strokeWidth=2.5).encode(
        x=alt.X("session:O", title="Session", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("good form %:Q", title="Reps with good form (%)", scale=alt.Scale(domain=[0, 100])),
        tooltip=[alt.Tooltip("date:T", title="Date", format="%d %b %Y %H:%M"), "reps", "good",
                 alt.Tooltip("good form %:Q", format=".0f"), "scoring"])
    st.altair_chart(line.properties(height=260), width="stretch")

    rules = rules_module.validated_rules(exercise, rules_module.load_config(exercise))
    per_rule = pd.DataFrame([
        {"session": i, "rule": rule_label(rule), "pass %": pct}
        for i, s in enumerate(history, start=1)
        for rule, pct in rule_pass_rates(s, s.get("checked_rules") or rules).items() if pct is not None])
    if not per_rule.empty:
        st.markdown("#### Pass rate per rule")
        st.caption("Share of scored reps on which each rule passed. A rep counts as good form only when every "
                   "rule passed, so the good-form rate is never above the weakest rule.")
        rule_lines = alt.Chart(per_rule).mark_line(point=True, strokeWidth=2).encode(
            x=alt.X("session:O", title="Session", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("pass %:Q", title="Reps passing the rule (%)", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color("rule:N", title=None, scale=alt.Scale(scheme="tableau10")),
            tooltip=["session", "rule", alt.Tooltip("pass %:Q", format=".0f")])
        st.altair_chart(rule_lines.properties(height=240), width="stretch")

    st.markdown("#### Reps per session")
    long = df.melt(id_vars=["session"], value_vars=["good", "adjust", "not scored"], var_name="result",
                   value_name="count")
    long["stack_order"] = long["result"].map({"good": 0, "adjust": 1, "not scored": 2})  # good at the bottom
    bars = alt.Chart(long).mark_bar().encode(
        x=alt.X("session:O", title="Session", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("count:Q", title="Reps", stack=True, axis=alt.Axis(tickMinStep=1, format="d")),
        color=alt.Color("result:N", title=None,
                        scale=alt.Scale(domain=["good", "adjust", "not scored"],
                                        range=[TEAL, "#E4A853", "#B8C4C1"])),
        order=alt.Order("stack_order:Q"),
        tooltip=["session", "result", "count"])
    st.altair_chart(bars.properties(height=220), width="stretch")

    with st.expander("Session table"):
        table = df.assign(date=df["date"].map(lambda d: d.strftime("%d %b %Y %H:%M") if d is not None else ""))
        st.dataframe(table, hide_index=True, width="stretch")


render()
