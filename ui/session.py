"""Live session: webcam coaching with a rep counter, a verdict card per
rep, spoken cues, and a saved session log. Scoring is reference-relative
when the patient has a reference for this exercise, absolute otherwise.
Classifier scoring (--scorer classifier) stays available for comparison."""

from __future__ import annotations

from collections import Counter

import cv2
import pandas as pd
import streamlit as st

from src import pose_estimation
from src import rules as rules_module
from src.classifier import is_within_correct_range
from src.feature_extraction import EXERCISES, extract_rep_features
from src.feedback import SpeechFeedback, draw_overlay, message_for_result, rule_label
from src.pipeline import Session, build_smoother, load_classifier_for_live_use
from src.statuses import RuleStatus
from src.tracking import (DIFFICULTY_LEVELS, NOTE_MAX_CHARS, DiscardRecord, RepRecord, SessionTracker,
                          save_session_feedback)
from ui.overlay import draw_pose_overlay, rule_colours
from ui.sources import WEBCAM, FrameClock, open_source, source_picker
from ui.components import (chip, current_exercise, hero, rule_breakdown, kpi, load_reference_for, require_patient,
                           verdict_html, video_layout, view_control)

CLASSIFIER_WARNING = ("Classifier scoring was trained on UI-PRMD Kinect recordings, not webcam video, and is "
                      "biased on live reps. Use it for comparison only.")


@st.cache_resource
def speech_engine() -> SpeechFeedback | None:
    try:
        return SpeechFeedback()
    except Exception:  # no TTS driver: the session still works, silently
        return None


def say(text: str) -> None:
    engine = speech_engine()
    if engine is not None and st.session_state.get("voice_on", True):
        engine.speak(text)


def _status_chip(session: Session, landmarks, visible) -> str:
    detector = session.detector
    if landmarks is None:
        return chip("No person detected", "warn")
    if not visible:
        return chip("Arm not clearly visible", "warn")
    if detector is not None and detector.state == "CALIBRATING":
        hint = detector.calibration_hint()
        return chip(hint or "Hold still in the start position...", "info")
    if detector is not None and detector.state == "MOVING":
        return chip("Rep in progress", "info")
    return chip("Ready for the next rep", "ok")


def _summary_view(summary: dict) -> None:
    st.markdown("### Session complete")
    c1, c2, c3, c4 = st.columns(4)
    kpi(c1, summary["total_reps"], "reps")
    kpi(c2, f"{summary['accuracy_pct']:.0f}%" if summary.get("accuracy_pct") is not None else "n/a",
        "good form (every rule passed)")
    kpi(c3, summary["failed_reps"], "need adjustment")
    kpi(c4, summary["insufficient_data_reps"], "not scored")
    rule_breakdown(summary)
    source = summary.get("input", "webcam")
    replay = (f" Input: replay of {source.removeprefix('replay:')}, labelled as such in the history."
              if source.startswith("replay:") else "")
    st.caption(f"Saved to the patient's history ({summary.get('scoring_mode', 'absolute')} scoring).{replay}")
    if summary.get("summary_file"):
        _checkin_form(summary["summary_file"])


def _checkin_form(summary_file: str) -> None:
    """Optional end-of-session check-in, saved into this session's record
    for the physio. Display and storage only; scoring is not affected."""
    st.markdown("#### How did that feel?")
    if st.session_state.get("checkin_sent") == summary_file:
        st.success("Sent to your physio. They'll see it on their dashboard.")
        return
    with st.form("checkin"):
        pain = st.select_slider("Pain right now (0 = none, 10 = worst imaginable)",
                                options=["Skip"] + list(range(11)), value="Skip")
        difficulty = st.segmented_control("Difficulty", DIFFICULTY_LEVELS, default=None)
        note = st.text_area("Note for your physio (optional)", max_chars=NOTE_MAX_CHARS,
                            placeholder="e.g. a twinge at the top of the movement on rep 4")
        if st.form_submit_button("Send to my physio", type="primary", icon=":material/send:"):
            try:
                save_session_feedback(summary_file, pain=None if pain == "Skip" else int(pain),
                                      difficulty=difficulty, note=note)
            except (OSError, ValueError) as exc:
                st.error(f"Could not save the note: {exc}")
                return
            st.session_state.checkin_sent = summary_file
            st.rerun()
    st.caption("Optional. Stop the exercise and tell your physio if pain is sharp or keeps rising.")


def render(scorer: str) -> None:
    pid = require_patient()
    exercise = current_exercise()
    hero(f"Live session: {EXERCISES[exercise]}", "Face the camera, hold the start position still for a "
                                                "moment, then do your reps at a steady pace.")
    video_top = st.container()  # the video's place in Full screen (see video_layout)

    rules_config = classifier = correct_ranges = None
    reference = None
    if scorer == "classifier":
        st.warning(CLASSIFIER_WARNING)
        try:
            classifier, correct_ranges = load_classifier_for_live_use(exercise)
        except RuntimeError as exc:
            st.error(str(exc))
            st.stop()
        mode_chip = chip("Classifier scoring", "warn")
    else:
        rules_config = rules_module.load_config(exercise)
        reference = load_reference_for(pid, exercise)
        if reference is not None and not rules_module.reference_is_current(reference):
            st.warning("This patient's reference was recorded before the trunk-lean measurement changed, so it "
                       "isn't used. Record it again on the Record reference page; until then sessions use "
                       "standard thresholds.")
            reference = None
        if reference is not None:
            rules_config = dict(rules_config, mode="reference_relative")
            mode_chip = chip("Personalised to this patient's reference", "ok")
        else:
            mode_chip = chip("Standard thresholds (no reference yet)", "warn")
    experimental = rules_module.experimental_rules(rules_config) if rules_config else set()
    chips = mode_chip + (chip("Experimental: " + ", ".join(rule_label(r) for r in sorted(experimental)), "off")
                         if experimental else "")
    st.markdown(chips, unsafe_allow_html=True)

    running = st.session_state.get("session_running", False)
    guest = st.session_state.get("guest", False)
    source = source_picker("session_source", disabled=running, guest=guest)
    if guest:
        st.caption("Spoken feedback plays on the host computer, not on your device, so it's off here; "
                   "the verdict cards show the same feedback.")
    c1, c2, c3, c4 = st.columns([1.2, 1.2, 1.4, 1.2])
    target = c1.number_input("Target reps", min_value=1, max_value=50, value=10, disabled=running)
    c2.toggle("Voice feedback", value=not guest, key="voice_on", disabled=guest)
    o1, o2, o3 = st.columns([1.2, 1.2, 2.6])
    view = view_control(o3, "session", disabled=running)
    show_skeleton = o1.toggle("Show skeleton and angles", value=True, key="show_skeleton")
    mirror = o2.toggle("Mirror view", value=not guest and (source is None or source.kind == WEBCAM), key="mirror_view",
                       help="Flip the picture like a mirror. Display only; scoring is unaffected.")
    if c3.button("Start session", type="primary", disabled=running or source is None, icon=":material/play_arrow:"):
        st.session_state.session_running = True
        st.session_state.pop("last_session_summary", None)
        st.rerun()
    if c4.button("Stop", disabled=not running, icon=":material/stop:"):
        st.session_state.session_running = False
        st.rerun()

    if not running:
        if "last_session_summary" in st.session_state:
            _summary_view(st.session_state.last_session_summary)
        elif reference is None and scorer != "classifier":
            st.info("Tip: record a reference first (Record reference page) so scoring adapts to this patient.")
        return

    frame_slot, (count_col, status_col, verdict_col) = video_layout(view, [1, 1, 2], top=video_top)
    with count_col:
        counter_slot = st.empty()
        progress_slot = st.empty()
    with status_col:
        status_slot = st.empty()
    with verdict_col:
        verdict_slot = st.empty()

    if source is None:  # "Recorded clip" chosen but the clip was cleared mid-run
        st.session_state.session_running = False
        st.rerun()
    try:
        capture, fps, live = open_source(source)
    except RuntimeError as exc:
        st.session_state.session_running = False
        st.error(f"Could not open the {'camera' if source.kind == WEBCAM else 'clip'}: {exc}")
        st.stop()
    if not live:
        status_slot.markdown(chip(f"Replaying {source.display_name}", "info"), unsafe_allow_html=True)

    camera_info = {"width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                   "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)), "fps": round(fps, 2)}
    tracker = SessionTracker(user_id=pid, exercise=exercise, camera_info=camera_info,
                             scoring_mode=(rules_config or {}).get("mode", "absolute") if rules_config else "classifier",
                             reference_name=reference["name"] if reference else None,
                             input_source=source.label,
                             checked_rules=rules_module.validated_rules(exercise, rules_config) if rules_config else None)
    clock = FrameClock(fps, live)
    pose_estimation.reset_tracking()  # a new session is a new video: no tracking state from earlier use
    session = Session(exercise)
    session.start()
    smoother = build_smoother()
    required_roles = rules_module.required_joint_roles(exercise) if rules_config else None
    cooldown = rules_module.CueCooldown(rules_config["cue_cooldown_s"]["value"]) if rules_config else None
    reps = good = 0
    last_status = None
    last_result = None  # the last scored rep, for the overlay's joint colours
    space = pose_estimation.load_config().get("landmark_space", "world")
    rule_ids = rules_module.RULE_IDS_BY_EXERCISE[exercise] if rules_config else []
    overlay_text, overlay_ok = "Hold still in the start position", None

    def draw_counter():
        counter_slot.markdown(f"<div class='cv-card'><div class='cv-muted'>Reps</div>"
                              f"<div class='cv-big'>{reps}<span style='font-size:1.6rem;color:#5b7570'> / {target}"
                              f"</span></div><div class='cv-muted'>{good} with good form</div></div>",
                              unsafe_allow_html=True)
        progress_slot.progress(min(1.0, reps / target))

    def handle_rep(payload, show: bool = True) -> None:
        """Score and log one completed rep. show=False when called from
        the finally block (a rep Session.stop() was still holding back):
        log and count it, but don't draw or speak, since the page may be
        switching away."""
        nonlocal reps, good, last_result, overlay_text, overlay_ok
        reps += 1
        side = Counter(payload["side"]).most_common(1)[0][0]
        if rules_config is not None:
            rep = {k: payload[k] for k in ("angle_deg", "elbow_angle_deg", "trunk_lean_deg", "valid_fraction")}
            result = rules_module.score_rep(rep, rules_config, clock.rate(), reference=reference)
            verdict = rules_module.reliable_verdict(result, rules_config)
            last_result = result
            good += verdict["status"] == RuleStatus.PASS.value
            tracker.add_rep(RepRecord(exercise=exercise, side=side, angle_deg=max(rep["angle_deg"]),
                                      status=verdict["status"], confidence=None,
                                      failed_rules=";".join(verdict["failed_rules"])))
            if show:
                verdict_slot.markdown(verdict_html(reps, verdict, result, rules_config["cues"]),
                                      unsafe_allow_html=True)
            if verdict["status"] == RuleStatus.FAIL.value:
                cues = cooldown.cues_to_speak(verdict["failed_rules"], rules_config["cues"])
                if show:
                    say(" ".join(cues) if cues else f"Rep {reps}.")
                overlay_text, overlay_ok = f"Rep {reps}: adjust - {rule_label(verdict['failed_rules'][0])}", False
            elif verdict["status"] == RuleStatus.PASS.value:
                if show:
                    say(f"Rep {reps}, good.")
                overlay_text, overlay_ok = f"Rep {reps}: good form", True
            else:
                if result["cue"] and cooldown.should_fire(RuleStatus.INSUFFICIENT_DATA.value):
                    cooldown.record(RuleStatus.INSUFFICIENT_DATA.value)
                    if show:
                        say(result["cue"])
                overlay_text, overlay_ok = f"Rep {reps}: not scored", None
        else:
            agg = extract_rep_features(pd.DataFrame({"angle_deg": payload["angle_deg"]}))
            result = classifier.predict(agg) if classifier else None
            if result:
                good += bool(result["is_correct"])
                tracker.add_rep(RepRecord(exercise=exercise, side=side, angle_deg=agg["angle_max_deg"],
                                          status=(RuleStatus.PASS if result["is_correct"] else RuleStatus.FAIL).value,
                                          confidence=result["confidence"]))
                note = "" if not correct_ranges or is_within_correct_range(agg, correct_ranges) else \
                    " (outside the range seen in training)"
                if show:
                    verdict_slot.info(f"Rep {reps}: {message_for_result(result)}{note}")
            else:
                if show:
                    verdict_slot.info(f"Rep {reps} counted. No trained model, so form is not scored.")
            overlay_text, overlay_ok = f"Rep {reps}", None
            if show:
                say(f"Rep {reps}.")
        if show:
            draw_counter()

    draw_counter()
    say("Hold still in the start position, then begin.")
    try:
        while st.session_state.get("session_running") and reps < target:
            ok, frame = capture.read()
            if not ok:
                if live:
                    st.error("Lost the camera feed.")
                break  # a replay simply ended: save and summarise like Stop
            t = clock.next()
            normalized, world = pose_estimation.get_pose_landmarks_pair(frame)  # one inference, both spaces
            landmarks = world if space == "world" else normalized  # what get_pose_landmarks() would return
            event, payload, visible, failed = session.process_frame(landmarks, smoother, t, required_roles)
            if event == "rep_complete":
                handle_rep(payload)
            elif event == "rep_discarded":
                tracker.add_discard(DiscardRecord(exercise=exercise, reason_code=payload["reason_code"],
                                                  message=payload["message"]))

            status = _status_chip(session, landmarks, visible)
            if not live:
                status = chip(f"Replaying {source.display_name}", "info") + status
            if status != last_status:
                status_slot.markdown(status, unsafe_allow_html=True)
                last_status = status
            if landmarks is not None and not visible:
                text, ok_flag = message_for_result(None, failed), None
            else:
                text, ok_flag = overlay_text, overlay_ok
            if show_skeleton:
                shown = draw_pose_overlay(frame, normalized, exercise, session.parallel.get("last"),
                                          rule_colours(rule_ids, last_result, experimental), mirror=mirror)
            else:
                shown = cv2.flip(frame, 1) if mirror else frame
            frame_slot.image(draw_overlay(shown, text, ok_flag), channels="BGR", width="stretch")
    finally:
        # Runs on Stop, on reaching the target, on a page switch (Streamlit
        # interrupts this run), and on errors. A rep still in progress is
        # dropped, never scored. The log is always written.
        held = session.stop()  # rotation: a finished rep still held back to see if its other half followed
        if held is not None:
            handle_rep(held, show=False)
        capture.release()
        log_path = tracker.save()
        st.session_state.last_session_summary = dict(tracker.summary(),
                                                     summary_file=str(log_path.with_suffix(".summary.json")))
        st.session_state.pop("checkin_sent", None)
        st.session_state.session_running = False
    if reps >= target:
        say(f"Session complete. {good} of {reps} reps with good form.")
    st.rerun()


render(st.session_state.get("scorer", "rules"))
