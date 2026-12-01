"""Therapist dashboard: every patient at a glance, then one patient's
fault breakdown, sessions, reference and notes."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from src import rules as rules_module
from src.feature_extraction import EXERCISES
from src.feedback import rule_label
from src.tracking import list_patients, load_history, load_patient, save_patient
from ui.components import chip, esc, hero, history_frame, kpi, load_reference_for, nice_time

TEAL = "#0F766E"


def overview_table(patients: list[dict]) -> pd.DataFrame:
    rows = []
    for p in patients:
        history = [s for s in load_history(p["id"]) if s.get("total_reps", 0) > 0]
        last = history[-1] if history else {}
        rows.append({
            "Patient": p.get("name") or p["id"],
            "ID": p["id"],
            "Sessions": len(history),
            "Last session": nice_time(last.get("started_at")) if last else "—",
            "Last good form %": last.get("accuracy_pct"),
            **{f"Reference: {EXERCISES[e]}": "yes" if load_reference_for(p["id"], e) else "no" for e in EXERCISES},
        })
    return pd.DataFrame(rows)


def fault_breakdown(pid: str, exercise: str, config: dict) -> None:
    history = [s for s in load_history(pid, exercise=exercise) if s.get("total_reps", 0) > 0]
    if not history:
        st.info("No sessions for this exercise yet.")
        return
    df = history_frame(history)
    scored = int((df["good"] + df["adjust"]).sum())
    c1, c2, c3 = st.columns(3)
    kpi(c1, len(df), "sessions")
    kpi(c2, int(df["reps"].sum()), "reps")
    kpi(c3, f"{100 * df['good'].sum() / scored:.0f}%" if scored else "n/a", "good form, all sessions")

    counts = {}
    for s in history:
        for rule, n in (s.get("failed_rule_counts") or {}).items():
            counts[rule] = counts.get(rule, 0) + n
    st.markdown("#### Most frequent faults")
    if not counts:
        st.caption("No rule failures logged (sessions before per-rule logging only record pass/fail).")
    else:
        experimental = rules_module.experimental_rules(config)
        fdf = pd.DataFrame([{"rule": rule_label(r) + (" (experimental)" if r in experimental else ""),
                             "reps": n, "share": n / scored if scored else 0} for r, n in counts.items()])
        chart = alt.Chart(fdf).mark_bar(color=TEAL).encode(
            x=alt.X("reps:Q", title=f"Reps failing this rule (of {scored} scored)",
                    axis=alt.Axis(tickMinStep=1, format="d")),  # whole reps, no 0.1 ticks
            y=alt.Y("rule:N", sort="-x", title=None),
            tooltip=["rule", "reps", alt.Tooltip("share:Q", format=".0%")])
        st.altair_chart(chart.properties(height=40 * len(fdf) + 30), width="stretch")

    st.markdown("#### Sessions")
    table = df.assign(date=df["date"].map(lambda d: d.strftime("%d %b %Y %H:%M") if d is not None else ""))
    st.dataframe(table, hide_index=True, width="stretch")


def render() -> None:
    hero("Therapist dashboard", "All patients at a glance; open one to see what they struggle with.")
    patients = list_patients()
    if not patients:
        st.info("No patients yet. Add one on Home.")
        return
    st.dataframe(overview_table(patients), hide_index=True, width="stretch",
                 column_config={"Last good form %": st.column_config.ProgressColumn(
                     "Last good form %", min_value=0, max_value=100, format="%.0f%%")})

    ids = [p["id"] for p in patients]
    default = ids.index(st.session_state.get("patient_id")) if st.session_state.get("patient_id") in ids else 0
    pid = st.selectbox("Open patient", ids, index=default,
                       format_func=lambda i: next(p.get("name") or i for p in patients if p["id"] == i))
    profile = load_patient(pid) or {"id": pid, "name": pid, "notes": ""}

    tabs = st.tabs([EXERCISES[e] for e in EXERCISES] + ["Notes"])
    for tab, exercise in zip(tabs, EXERCISES):
        with tab:
            config = rules_module.load_config(exercise)
            ref = load_reference_for(pid, exercise)
            exp = rules_module.experimental_rules(config)
            st.markdown((chip("Personalised reference", "ok") if ref else chip("No reference: standard thresholds",
                                                                               "warn"))
                        + (chip("Experimental (not scored): " + ", ".join(rule_label(r) for r in sorted(exp)), "off")
                           if exp else ""), unsafe_allow_html=True)
            if ref:
                m = ref["medians"]
                st.caption(f"Reference from {ref.get('k_reps')} reps, {nice_time(ref.get('created'))}: "
                           + (f"arc {m.get('angle_range', 0):.0f}°, " if exercise == "shoulder_rotation"
                              else f"peak {m['peak_angle']:.0f}°, elbow {m['elbow_min']:.0f}°, ")
                           + f"trunk {m['trunk_max']:.0f}°, rep {m['tempo_s']:.1f} s.")
            fault_breakdown(pid, exercise, config)
    with tabs[-1]:
        with st.form("notes"):
            name = st.text_input("Display name", value=profile.get("name") or pid)
            notes = st.text_area("Clinical notes", value=profile.get("notes", ""), height=160)
            if st.form_submit_button("Save", type="primary"):
                save_patient({**profile, "name": name.strip() or pid, "notes": notes.strip()})
                st.success("Saved.")
        st.markdown(f"<div class='cv-muted'>Thresholds are developer placeholders or derived from the REHAB24-6 "
                    f"benchmark; none has been set by a physiotherapist. Patient {esc(pid)}.</div>",
                    unsafe_allow_html=True)


render()
