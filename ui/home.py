"""Home: choose or add a patient, see where they stand on each exercise,
and check the camera framing before starting."""

from __future__ import annotations

import time

import streamlit as st
from streamlit.errors import StreamlitPageNotFoundError

from src import rules as rules_module
from src.feature_extraction import EXERCISES
from src.pose_estimation import open_webcam
from src.tracking import list_patients, load_history, load_patient, patient_id_from, save_patient
from ui.camera import draw_framing_preview, framing_for_frame
from ui.components import (EXERCISE_BLURB, card, chip, current_exercise, current_patient_id, esc, hero,
                           load_reference_for, nice_time)


def _new_patient_form() -> None:
    with st.form("new_patient", clear_on_submit=True):
        c1, c2 = st.columns(2)
        raw_id = c1.text_input("Patient ID", placeholder="e.g. p014", help="Used in file names: letters, digits, - or _.")
        name = c2.text_input("Display name", placeholder="e.g. Asha R.")
        notes = st.text_area("Clinical notes (optional)", placeholder="Condition, affected side, restrictions...")
        if st.form_submit_button("Add patient", type="primary"):
            try:
                pid = patient_id_from(raw_id)
            except ValueError as exc:
                st.error(str(exc))
                return
            if load_patient(pid) is not None:
                st.error(f"A patient with ID '{pid}' already exists.")
                return
            save_patient({"id": pid, "name": name.strip() or pid, "notes": notes.strip()})
            st.session_state.pending_patient_id = pid  # applied by sidebar_context() before its selectbox exists
            st.rerun()


def _exercise_status(pid: str, exercise: str) -> None:
    ref = load_reference_for(pid, exercise)
    history = [s for s in load_history(pid, exercise=exercise) if s.get("total_reps", 0) > 0]
    if ref and not rules_module.reference_is_current(ref):
        chips = chip("Reference out of date: re-record", "warn")
    else:
        chips = chip("Personalised reference", "ok") if ref else chip("No reference yet", "warn")
    last = history[-1] if history else None
    if last:
        rate = last.get("accuracy_pct")
        chips += chip(f"{len(history)} session{'s' if len(history) != 1 else ''}", "info")
        detail = (f"Last session {esc(nice_time(last.get('started_at')))}: {last.get('total_reps', 0)} reps, "
                  f"{'n/a' if rate is None else f'{rate:.0f}%'} good form.")
    else:
        detail = "No sessions yet."
    if ref:
        detail += f"<br>Reference recorded {esc(nice_time(ref.get('created')))} from {ref.get('k_reps')} reps."
    else:
        detail += "<br>Record 3 correct reps with the therapist so scoring adapts to this patient."
    card(EXERCISES[exercise], f"<div class='cv-muted'>{esc(EXERCISE_BLURB[exercise])}</div>"
                              f"<div style='margin:.5rem 0'>{chips}</div><div>{detail}</div>")


def _camera_check(exercise: str) -> None:
    st.markdown("#### Camera check")
    st.caption("Stand where you will exercise and face the camera (side-on views are not supported), with "
               "your whole upper body and both arms in view. Takes about 3 seconds.")
    if not st.button("Check camera and framing", icon=":material/videocam:"):
        return
    try:
        capture = open_webcam()
    except RuntimeError as exc:
        st.error(f"Could not open the camera: {exc}. Close other apps using it and try again.")
        return
    slot = st.empty()
    framing = normalized = frame = None
    try:
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            ok, frame = capture.read()
            if not ok:
                st.error("The camera opened but returned no image.")
                return
            framing, normalized = framing_for_frame(frame, exercise)
            slot.image(draw_framing_preview(frame, normalized, framing), channels="BGR")
    finally:
        capture.release()
    h, w = frame.shape[:2]
    if framing.ready and not framing.out_of_frame:
        st.success(f"Framing looks good ({w}x{h}). You're ready to start.")
    else:
        st.warning(framing.message)


def render() -> None:
    hero("Welcome to cvPhysio", "Webcam coaching for shoulder rehabilitation: live rep counting, form feedback "
                                "and progress tracking for patients and their physiotherapist.")
    patients = list_patients()
    pid = current_patient_id()

    left, right = st.columns([3, 2], gap="large")
    with left:
        if pid is None:
            st.info("Start by adding the first patient.")
        else:
            profile = load_patient(pid) or {"id": pid, "name": pid}
            st.markdown(f"### {esc(profile.get('name') or pid)}")
            meta = f"Patient ID {esc(pid)}"
            if profile.get("created"):
                meta += f" · added {esc(nice_time(profile['created']))}"
            st.markdown(f"<div class='cv-muted'>{meta}</div>", unsafe_allow_html=True)
            if profile.get("notes"):
                st.markdown(f"<div class='cv-card'>{esc(profile['notes'])}</div>", unsafe_allow_html=True)
            for exercise in EXERCISES:
                _exercise_status(pid, exercise)
            st.markdown("#### Next step")
            links = [("ui/reference.py", "Record reference", ":material/fiber_manual_record:"),
                     ("ui/session.py", "Start session", ":material/play_circle:"),
                     ("ui/progress.py", "View progress", ":material/trending_up:")]
            for col, (target, label, icon) in zip(st.columns(3), links):
                try:
                    col.page_link(target, label=label, icon=icon)
                except StreamlitPageNotFoundError:  # page run outside app.py's navigation (tests)
                    col.markdown(label)
    with right:
        with st.expander("Add a new patient", expanded=not patients):
            _new_patient_form()
        _camera_check(current_exercise())


render()
