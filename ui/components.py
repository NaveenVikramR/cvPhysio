"""Shared UI pieces for the Streamlit pages: styling, the current
patient/exercise context, and small HTML cards. Rendering only -- all
pose, scoring and logging logic lives in src/ (module 6 renders what
modules 1-5 produce)."""

from __future__ import annotations

import html
import uuid
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from src import rules as rules_module
from src.feature_extraction import EXERCISES
from src.feedback import rule_label
from src.tracking import list_patients, rule_pass_rates

REFERENCE_DIR = rules_module.REFERENCE_DIR

EXERCISE_BLURB = {
    "shoulder_abduction": "Raise the straight arm out to the side and lower it again.",
    "shoulder_rotation": "Upper arm out at shoulder height, elbow bent 90°; rotate the forearm up and down.",
}

CSS = """
<style>
.block-container {padding-top: 2.2rem; max-width: 1200px;}
.cv-hero h1 {font-size: 2.0rem; margin-bottom: .2rem;}
.cv-hero p {color: #3d5a54; font-size: 1.05rem; margin-top: 0;}
.cv-card {background: #FFFFFF; border: 1px solid #D5E3E0; border-radius: 14px; padding: 1rem 1.2rem;
          margin-bottom: .8rem; box-shadow: 0 1px 2px rgba(16,35,31,.04);}
.cv-card h4 {margin: 0 0 .35rem 0; font-size: 1.0rem; color: #10231F;}
.cv-muted {color: #5b7570; font-size: .9rem;}
.cv-kpi {background: #FFFFFF; border: 1px solid #D5E3E0; border-radius: 14px; padding: .8rem 1rem;}
.cv-kpi .v {font-size: 2.0rem; font-weight: 700; color: #10231F; line-height: 1.1;}
.cv-kpi .l {font-size: .82rem; color: #5b7570; text-transform: uppercase; letter-spacing: .04em;}
.cv-big {font-size: 4.2rem; font-weight: 800; line-height: 1; color: #0F766E;}
.cv-verdict {border-radius: 14px; padding: 1rem 1.2rem; margin: .4rem 0 .8rem 0; border: 1px solid;}
.cv-verdict.pass {background: #ECFDF5; border-color: #A7F3D0;}
.cv-verdict.fail {background: #FEF2F2; border-color: #FECACA;}
.cv-verdict.na {background: #FFFBEB; border-color: #FDE68A;}
.cv-verdict .t {font-size: 1.35rem; font-weight: 700;}
.cv-verdict ul {margin: .4rem 0 0 1.1rem; padding: 0;}
.cv-chip {display: inline-block; padding: .18rem .65rem; border-radius: 999px; font-size: .8rem;
          font-weight: 600; margin-right: .35rem;}
.cv-chip.ok {background: #D1FAE5; color: #065F46;}
.cv-chip.warn {background: #FEF3C7; color: #92400E;}
.cv-chip.info {background: #E0F2FE; color: #075985;}
.cv-chip.off {background: #E5E7EB; color: #374151;}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


# Video size on the Live session and Record reference pages. Display only:
# capture, scoring, logging and rep detection are the same in every view.
VIEW_STANDARD, VIEW_LARGE, VIEW_FULL = "Standard", "Large", "Full screen"
VIEW_OPTIONS = (VIEW_STANDARD, VIEW_LARGE, VIEW_FULL)
VIEW_STATE_KEY = "video_view"  # shared by both pages

_WIDE_CSS = """
<style>
.block-container {max-width: none;}
[data-testid="stImage"] img {max-height: 78vh; width: auto !important; margin: 0 auto; display: block;}
</style>
"""
_FULL_CSS = """
<style>
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="stHeader"],
[data-testid="stToolbar"], [data-testid="stDecoration"] {display: none !important;}
.cv-hero {display: none;}
.block-container {padding: .8rem 1.2rem 0 1.2rem; max-width: none;}
[data-testid="stImage"] img {max-height: calc(100vh - 190px);}
</style>
"""


def view_control(col, page_key: str, disabled: bool = False) -> str:
    """The Standard | Large | Full screen picker, drawn in `col`. The choice
    is kept in session_state[VIEW_STATE_KEY], so both pages share it. It is
    disabled while a session runs: any widget change reruns the page, and a
    rerun would end the running session and start a new one."""
    current = st.session_state.get(VIEW_STATE_KEY, VIEW_STANDARD)
    picked = col.segmented_control("View", VIEW_OPTIONS, default=current, key=f"{page_key}_view",
                                   disabled=disabled,
                                   help="Video size. Full screen hides the sidebar; press F11 as well for the "
                                        "browser's own full screen. Stop the session to change it.")
    mode = picked or current  # clicking the selected option again deselects it: keep the old view
    st.session_state[VIEW_STATE_KEY] = mode
    if mode == VIEW_FULL:
        st.markdown(_WIDE_CSS + _FULL_CSS, unsafe_allow_html=True)
    elif mode == VIEW_LARGE:
        st.markdown(_WIDE_CSS, unsafe_allow_html=True)
    return mode


def video_layout(mode: str, below: list[float], top=None):
    """(frame slot, side containers). Standard: video left, one side column
    on the right (every side container is that column, so slots stack in
    the order the caller creates them). Large / Full screen: the video takes
    the full width and the side containers are a row of columns below it,
    sized by `below`. In Full screen the video and that row go in `top` (a
    container the page reserved under its title, which full screen hides),
    so the picture starts at the top of the window instead of below the
    setup controls."""
    if mode == VIEW_STANDARD:
        video_col, side_col = st.columns([3, 2], gap="large")
        return video_col.empty(), [side_col] * len(below)
    area = top if (mode == VIEW_FULL and top is not None) else st.container()
    with area:
        frame_slot = st.empty()
        side = list(st.columns(below, gap="medium"))
    return frame_slot, side


def esc(text) -> str:
    return html.escape(str(text))


def hero(title: str, subtitle: str) -> None:
    st.markdown(f"<div class='cv-hero'><h1>{esc(title)}</h1><p>{esc(subtitle)}</p></div>",
                unsafe_allow_html=True)


def kpi(col, value, label: str) -> None:
    col.markdown(f"<div class='cv-kpi'><div class='v'>{esc(value)}</div><div class='l'>{esc(label)}</div></div>",
                 unsafe_allow_html=True)


def chip(text: str, kind: str = "info") -> str:
    return f"<span class='cv-chip {kind}'>{esc(text)}</span>"


def card(title: str, body_html: str) -> None:
    st.markdown(f"<div class='cv-card'><h4>{esc(title)}</h4>{body_html}</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Context: which patient and exercise every page works on. Chosen in the
# sidebar (or on Home) and kept in st.session_state.
# ---------------------------------------------------------------------------

def is_guest() -> bool:
    return bool(st.session_state.get("guest"))


def sidebar_context() -> None:
    if is_guest():
        # A remote visitor never sees the host's patients: one throwaway id
        # per browser session (still logged on the host under it).
        if "guest_id" not in st.session_state:
            st.session_state.guest_id = f"guest-{uuid.uuid4().hex[:8]}"
        st.session_state.patient_id = st.session_state.guest_id
        with st.sidebar:
            st.markdown("### cvPhysio")
            st.caption("AI rehabilitation coach · guest mode")
            st.info(f"You're trying cvPhysio as **{st.session_state.guest_id}**. Upload a video of yourself; "
                    "nothing from other users is shown.")
            st.selectbox("Exercise", list(EXERCISES), key="exercise", format_func=lambda e: EXERCISES[e])
        return
    patients = list_patients()
    ids = [p["id"] for p in patients]
    names = {p["id"]: p.get("name") or p["id"] for p in patients}
    pending = st.session_state.pop("pending_patient_id", None)  # set by Home's "Add patient"
    if pending in ids:
        st.session_state.patient_id = pending
    if st.session_state.get("patient_id") not in ids:
        st.session_state.patient_id = ids[0] if ids else None
    with st.sidebar:
        st.markdown("### cvPhysio")
        st.caption("AI rehabilitation coach")
        if ids:
            st.selectbox("Patient", ids, key="patient_id", format_func=lambda i: f"{names[i]} ({i})")
        else:
            st.info("No patients yet. Add one on Home.")
        st.selectbox("Exercise", list(EXERCISES), key="exercise", format_func=lambda e: EXERCISES[e])


def current_patient_id() -> str | None:
    return st.session_state.get("patient_id")


def current_exercise() -> str:
    return st.session_state.get("exercise", "shoulder_abduction")


def require_patient() -> str:
    pid = current_patient_id()
    if pid is None:
        st.warning("Add or choose a patient on the Home page first.")
        st.stop()
    return pid


def reference_path(pid: str, exercise: str) -> Path:
    return REFERENCE_DIR / f"{pid}_{exercise}.json"


def load_reference_for(pid: str, exercise: str) -> dict | None:
    path = reference_path(pid, exercise)
    if not path.exists():
        return None
    try:
        return rules_module.load_reference(path)
    except (OSError, ValueError):
        return None


def nice_time(iso: str | None) -> str:
    if not iso:
        return "unknown"
    try:
        return datetime.fromisoformat(iso).astimezone().strftime("%d %b %Y, %H:%M")
    except ValueError:
        return iso


def verdict_html(rep_no: int, verdict: dict, result: dict, cues: dict) -> str:
    """Card for one scored rep. verdict = rules.reliable_verdict(), result =
    the full score_rep() result (for measured values)."""
    from src.feedback import rule_detail

    status = verdict["status"]
    if status == "pass":
        head, cls = f"Rep {rep_no}: good form", "pass"
        body = "<div class='cv-muted'>Every checked rule is within range.</div>"
    elif status == "fail":
        head, cls = f"Rep {rep_no}: needs adjustment", "fail"
        items = "".join(
            f"<li><b>{esc(rule_label(r))}</b>: {esc(rule_detail(r, result['rules'][r]))}"
            f"<br><span class='cv-muted'>{esc(cues.get(r, ''))}</span></li>"
            for r in verdict["failed_rules"])
        body = f"<ul>{items}</ul>"
    else:
        head, cls = f"Rep {rep_no}: not scored", "na"
        body = (f"<div class='cv-muted'>Only {result['valid_fraction']:.0%} of the rep was clearly visible "
                "(needs 70%). Keep your whole arm in view.</div>")
    if verdict.get("experimental_failed"):
        names = ", ".join(rule_label(r) for r in verdict["experimental_failed"])
        body += (f"<div class='cv-muted' style='margin-top:.5rem'>Experimental checks (not used for the "
                 f"verdict): {esc(names)} out of range.</div>")
    return f"<div class='cv-verdict {cls}'><div class='t'>{esc(head)}</div>{body}</div>"


def history_frame(history: list[dict]) -> pd.DataFrame:
    rows = []
    for i, s in enumerate(history, start=1):
        started = s.get("started_at")
        rows.append({
            "session": i,
            "date": datetime.fromisoformat(started).astimezone() if started else None,
            "reps": s.get("total_reps", 0),
            "good": s.get("passed_reps", 0),
            "adjust": s.get("failed_reps", 0),
            "not scored": s.get("insufficient_data_reps", 0),
            "good form %": s.get("accuracy_pct"),
            "scoring": s.get("scoring_mode", "absolute"),
            "input": s.get("input", "webcam"),  # logs from before replays existed were all webcam
        })
    return pd.DataFrame(rows)


def rule_breakdown(summary: dict, rules: list[str] | None = None, heading: str = "Form by rule") -> None:
    """Per-rule pass rate for one summary (or a pooled one): each rule's %
    of scored reps it passed, weakest first, so one failing rule doesn't
    hide that the others are fine. Good form % counts a rep only when every
    rule passed, so it is never higher than the weakest rule here."""
    rates = rule_pass_rates(summary, rules)
    scored = (summary.get("passed_reps") or 0) + (summary.get("failed_reps") or 0)
    if not rates or not scored:
        return
    st.markdown(f"**{heading}**")
    counts = summary.get("failed_rule_counts") or {}
    for rule, pct in sorted(rates.items(), key=lambda kv: (kv[1] is None, kv[1])):
        if pct is None:
            continue
        ok = scored - counts.get(rule, 0)
        st.progress(pct / 100, text=f"{rule_label(rule)}: {pct:.0f}% of reps OK ({ok} of {scored})")
    weakest = min((kv for kv in rates.items() if kv[1] is not None), key=lambda kv: kv[1])
    if weakest[1] < 100:
        st.markdown(f"<div class='cv-muted'>Focus next on <b>{esc(rule_label(weakest[0]))}</b>.</div>",
                    unsafe_allow_html=True)
    else:
        st.success("Every rule passed on every scored rep. Well done.")

