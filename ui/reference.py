"""Record reference: the patient performs K correct reps (usually with
the therapist watching); their medians become the per-patient reference
that reference-relative scoring compares every later rep against."""

from __future__ import annotations

import streamlit as st

from src import pose_estimation
from src import rules as rules_module
from src.feature_extraction import EXERCISES
from src.feedback import draw_overlay
from src.pipeline import Session, build_smoother
from ui.overlay import draw_pose_overlay
from ui.sources import WEBCAM, FrameClock, open_source, source_picker
from ui.components import (chip, current_exercise, hero, kpi, load_reference_for, nice_time, require_patient,
                           video_layout, view_control)


def _show_reference(ref: dict, exercise: str) -> None:
    m = ref["medians"]
    st.markdown(chip("Reference on file", "ok") + chip(f"recorded {nice_time(ref.get('created'))}", "info")
                + chip(f"{ref.get('k_reps')} reps", "info"), unsafe_allow_html=True)
    cols = st.columns(4)
    if exercise == "shoulder_rotation":
        kpi(cols[0], f"{m.get('angle_range', float('nan')):.0f}°", "rotation arc")
        kpi(cols[1], f"{m.get('elbow_dev_max', float('nan')):.0f}°", "elbow drift from 90°")
    else:
        kpi(cols[0], f"{m['peak_angle']:.0f}°", "peak arm angle")
        kpi(cols[1], f"{m['elbow_min']:.0f}°", "elbow (straightest)")
    kpi(cols[2], f"{m['trunk_max']:.0f}°", "max trunk lean")
    kpi(cols[3], f"{m['tempo_s']:.1f} s", "rep duration")


def render() -> None:
    pid = require_patient()
    exercise = current_exercise()
    hero(f"Record reference: {EXERCISES[exercise]}",
         "The patient does a few correct reps while the therapist watches. Later sessions are scored against "
         "this patient's own movement, which tolerates individual range and camera position.")
    video_top = st.container()  # the video's place in Full screen (see video_layout)

    existing = load_reference_for(pid, exercise)
    if existing:
        _show_reference(existing, exercise)
        if not rules_module.reference_is_current(existing):
            st.warning("Recorded before the trunk-lean measurement changed: please record it again. "
                       "Until then, sessions ignore it and use standard thresholds.")
        st.caption("Recording again replaces this reference.")

    recording = st.session_state.get("reference_recording", False)
    source = source_picker("reference_source", disabled=recording, guest=st.session_state.get("guest", False))
    m1, m2 = st.columns([1.2, 2.6])
    mirror = m1.toggle("Mirror view", value=not st.session_state.get("guest", False) and (source is None or source.kind == WEBCAM),
                       key="reference_mirror",
                       help="Flip the picture like a mirror. Display only; the reference is unaffected.")
    view = view_control(m2, "reference", disabled=recording)
    c1, c2, c3 = st.columns([1.2, 1.4, 1.2])
    k = int(c1.number_input("Reps to capture", min_value=2, max_value=10, value=rules_module.DEFAULT_REFERENCE_K,
                            disabled=recording))
    if c2.button("Start recording", type="primary", disabled=recording or source is None, icon=":material/fiber_manual_record:"):
        st.session_state.reference_recording = True
        st.session_state.pop("reference_saved", None)
        st.session_state.pop("reference_note", None)
        st.rerun()
    if c3.button("Cancel", disabled=not recording, icon=":material/close:"):
        st.session_state.reference_recording = False
        st.rerun()

    if not recording:
        if st.session_state.get("reference_saved"):
            st.success(st.session_state.reference_saved)
        if st.session_state.get("reference_note"):
            st.warning(st.session_state.reference_note)
        return

    frame_slot, (status_col,) = video_layout(view, [1], top=video_top)
    status_slot = status_col.empty()
    if source is None:
        st.session_state.reference_recording = False
        st.rerun()
    try:
        capture, fps, live = open_source(source)
    except RuntimeError as exc:
        st.session_state.reference_recording = False
        st.error(f"Could not open the {'camera' if source.kind == WEBCAM else 'clip'}: {exc}")
        st.stop()
    clock = FrameClock(fps, live)
    pose_estimation.reset_tracking()
    session = Session(exercise)
    session.start()
    smoother = build_smoother()
    space = pose_estimation.load_config().get("landmark_space", "world")
    required_roles = rules_module.required_joint_roles(exercise)
    collected = []
    try:
        while st.session_state.get("reference_recording") and len(collected) < k:
            ok, frame = capture.read()
            if not ok:
                if live:
                    st.error("Lost the camera feed.")
                else:
                    st.session_state.reference_note = (f"The clip ended after {len(collected)} of {k} reps, "
                                                       "so nothing was saved. Choose a longer clip or fewer reps.")
                break
            normalized, world = pose_estimation.get_pose_landmarks_pair(frame)
            landmarks = world if space == "world" else normalized
            event, payload, visible, _failed = session.process_frame(landmarks, smoother, clock.next(),
                                                                     required_roles)
            if event == "rep_complete":
                collected.append({key: payload[key] for key in ("angle_deg", "elbow_angle_deg", "trunk_lean_deg")})
            detector = session.detector
            if detector is not None and detector.state == "CALIBRATING":
                message = detector.calibration_hint() or "Hold still in the start position..."
            elif landmarks is None or not visible:
                message = "Step into view: whole upper body and the working arm visible."
            else:
                message = f"Captured {len(collected)} of {k} reps"
            status_slot.markdown(f"<div class='cv-card'><div class='cv-muted'>Reference reps</div>"
                                 f"<div class='cv-big'>{len(collected)}<span style='font-size:1.6rem;"
                                 f"color:#5b7570'> / {k}</span></div><div>{message}</div></div>",
                                 unsafe_allow_html=True)
            shown = draw_pose_overlay(frame, normalized, exercise, session.parallel.get("last"), {}, mirror=mirror)
            frame_slot.image(draw_overlay(shown, message, None), channels="BGR", width="stretch")
    finally:
        cancelled = not st.session_state.get("reference_recording")
        held = session.stop()  # rotation: a finished rep still held back for its possible other half
        if held is not None and not cancelled and len(collected) < k:
            collected.append({key: held[key] for key in ("angle_deg", "elbow_angle_deg", "trunk_lean_deg")})
            if len(collected) >= k:
                st.session_state.pop("reference_note", None)  # the clip didn't end short after all
        capture.release()
        st.session_state.reference_recording = False

    if len(collected) >= k:
        reference = rules_module.build_reference(f"{pid}_{exercise}", exercise, collected, clock.rate(),
                                                 elbow_target_deg=rules_module.elbow_target_for(
                                                     rules_module.load_config(exercise)))
        rules_module.save_reference(reference)  # data/references/<pid>_<exercise>.json == reference_path()
        st.session_state.reference_saved = (f"Saved a {k}-rep reference. Sessions for this patient and exercise "
                                            "now use personalised scoring.")
    st.rerun()


render()
