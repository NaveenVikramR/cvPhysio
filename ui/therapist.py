"""Therapist dashboard: every patient at a glance, then one patient's
fault breakdown, sessions, reference and notes."""

from __future__ import annotations

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from src import rules as rules_module
from src.feature_extraction import EXERCISES
from src.feedback import rule_label
from src.tracking import (NOTE_MAX_CHARS, PAIN_FLAG_THRESHOLD, high_pain, list_patients, load_history, load_patient,
                          pain_rising, save_patient, save_physio_reply)
from ui.components import chip, esc, hero, history_frame, kpi, load_reference_for, nice_time

TEAL = "#0F766E"
PAIN_CAPTION = (f"Pain flag: above {PAIN_FLAG_THRESHOLD}/10, or rising over the last three rated sessions. "
                "Provisional, not clinical: the cut-off follows a common physiotherapy convention (0-2 safe, "
                "2-5 acceptable, above 5 high risk), not a validated threshold.")


def pain_flag_text(history: list[dict]) -> str:
    """'' or a short flag for the overview: latest rating above the
    threshold and/or rising over the last three rated sessions."""
    rated = [s for s in history if s.get("pain_0_10") is not None]
    flags = []
    if rated and high_pain(rated[-1]):
        flags.append(f"high ({rated[-1]['pain_0_10']}/10)")
    if (rise := pain_rising(history)) is not None:
        flags.append("rising " + " → ".join(map(str, rise)))
    return ", ".join(flags)


def _ref_state(pid: str, exercise: str) -> str:
    ref = load_reference_for(pid, exercise)
    if ref is None:
        return "no"
    return "yes" if rules_module.reference_is_current(ref) else "out of date"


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
            "Pain flag": pain_flag_text(history) or "—",
            "Unreplied notes": sum(1 for s in history if s.get("patient_note") and not s.get("physio_reply")),
            **{f"Reference: {EXERCISES[e]}": _ref_state(p["id"], e) for e in EXERCISES},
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

    # Pool the sessions that logged per-rule results (older logs only have pass/fail).
    logged = [s for s in history if "failed_rule_counts" in s]
    pooled_scored = sum((s.get("passed_reps") or 0) + (s.get("failed_reps") or 0) for s in logged)
    counts = {}
    for s in logged:
        for rule, n in s["failed_rule_counts"].items():
            counts[rule] = counts.get(rule, 0) + n
    rules = rules_module.validated_rules(exercise, config)
    st.markdown("#### Pass rate per rule")
    if not logged or not pooled_scored:
        st.caption("No per-rule results logged yet (older sessions only record pass/fail).")
    else:
        rdf = pd.DataFrame([{"rule": rule_label(r), "pass %": 100 * (pooled_scored - counts.get(r, 0)) / pooled_scored,
                             "failed reps": counts.get(r, 0)} for r in rules])
        base = alt.Chart(rdf).encode(y=alt.Y("rule:N", sort=alt.EncodingSortField("pass %", order="ascending"),
                                             title=None))
        bars = base.mark_bar(color=TEAL).encode(
            x=alt.X("pass %:Q", title=f"Reps passing the rule (% of {pooled_scored} scored, all sessions)",
                    scale=alt.Scale(domain=[0, 100])),
            tooltip=["rule", alt.Tooltip("pass %:Q", format=".0f"), "failed reps"])
        labels = base.mark_text(align="left", dx=4, color="#10231F").encode(
            x="pass %:Q", text=alt.Text("pass %:Q", format=".0f"))
        st.altair_chart((bars + labels).properties(height=40 * len(rdf) + 30), width="stretch")
        st.caption("Weakest rule at the top. Good form counts a rep only when every rule passed. "
                   + ("Experimental rules are not scored." if rules_module.experimental_rules(config) else ""))

    st.markdown("#### Sessions")
    table = df.assign(date=df["date"].map(lambda d: d.strftime("%d %b %Y %H:%M") if d is not None else ""),
                      pain=[s.get("pain_0_10") for s in history],
                      note=["yes" if s.get("patient_note") else "" for s in history])
    st.dataframe(table, hide_index=True, width="stretch")
    checkins(history, exercise)


def checkins(history: list[dict], exercise: str, limit: int = 10) -> None:
    """Patient check-ins (pain, difficulty, note) per session, newest first,
    each with a reply box. Stored in that session's summary JSON."""
    st.markdown("#### Check-ins and replies")
    if (rise := pain_rising(history)) is not None:
        st.warning("Pain has risen over the last three rated sessions: " + " → ".join(f"{p}/10" for p in rise))
    shown = [s for s in reversed(history) if "summary_file" in s][:limit]
    if not any(s.get("note_at") for s in shown):
        st.caption("No check-ins yet. Patients can rate pain and leave a note after each session.")
    for s in shown:
        pain = s.get("pain_0_10")
        title = nice_time(s.get("started_at"))
        title += f" · pain {pain}/10" if pain is not None else (" · pain not rated" if s.get("note_at") else "")
        if s.get("difficulty"):
            title += f" · {s['difficulty']}"
        if s.get("patient_note"):
            title += " · note"
        if high_pain(s):
            title = ":red[:material/warning: " + title + "]"
        with st.expander(title, expanded=bool(s.get("patient_note")) and not s.get("physio_reply")):
            if s.get("patient_note"):
                st.markdown(f"**Patient:** {esc(s['patient_note'])}")
            elif s.get("note_at"):
                st.caption("Check-in without a note.")
            else:
                st.caption("No check-in for this session.")
            if s.get("physio_reply"):
                st.markdown(f"**Your reply** ({nice_time(s.get('reply_at'))}): {esc(s['physio_reply'])}")
            key = Path(s["summary_file"]).name
            with st.form(f"reply_{exercise}_{key}"):
                reply = st.text_area("Reply to patient", value=s.get("physio_reply", ""), max_chars=NOTE_MAX_CHARS,
                                     key=f"reply_text_{key}")
                if st.form_submit_button("Save reply"):
                    try:
                        save_physio_reply(s["summary_file"], reply)
                    except (OSError, ValueError) as exc:
                        st.error(f"Could not save the reply: {exc}")
                    else:
                        st.rerun()
    st.caption(PAIN_CAPTION)


def render() -> None:
    hero("Therapist dashboard", "All patients at a glance; open one to see what they struggle with.")
    patients = list_patients()
    if not patients:
        st.info("No patients yet. Add one on Home.")
        return
    st.dataframe(overview_table(patients), hide_index=True, width="stretch",
                 column_config={"Last good form %": st.column_config.ProgressColumn(
                     "Last good form %", min_value=0, max_value=100, format="%.0f%%")})
    st.caption(PAIN_CAPTION)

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
            state = _ref_state(pid, exercise)
            ref_chip = {"yes": chip("Personalised reference", "ok"),
                        "out of date": chip("Reference out of date: re-record", "warn"),
                        "no": chip("No reference: standard thresholds", "warn")}[state]
            st.markdown(ref_chip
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
