"""Streamlit UI: wires pose_estimation -> feature_extraction -> classifier
-> feedback -> tracking into a live webcam session.

Classification happens once per completed repetition, not once per frame --
RepDetector below detects rep boundaries automatically from the live angle
signal, since the trained models (src/classifier.py's FEATURE_COLUMNS) need
a whole rep's worth of frames aggregated via feature_extraction.extract_rep_
features(), not a single frame's angle_deg.
"""

import argparse
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

from src import clip_qc, clip_recorder
from src import rules as rules_module
from src.classifier import is_within_correct_range
from src.feature_extraction import EXERCISES, MIN_VISIBILITY, extract_rep_features, select_side
from src.feedback import (
    LANDMARK_LABELS,
    SpeechFeedback,
    draw_overlay,
    message_for_result,
    message_for_rules_result,
)
from src.pipeline import (
    MODELS_DIR,
    Session,
    build_smoother,
    load_classifier_for_live_use,
)
from src.pose_estimation import get_pose_landmarks, get_pose_landmarks_pair, open_webcam
from src.statuses import RuleStatus
from src.tracking import DiscardRecord, RepRecord, SessionTracker

CLASSIFIER_WARNING = (
    "WARNING: --scorer classifier was trained on UI-PRMD Kinect recordings, "
    "not webcam video, and is not calibrated for webcam input "
    "(see scripts/diagnose_misclassification.py). Treat its output with caution."
)


def parse_args():
    parser = argparse.ArgumentParser(description="cvPhysio rehab coach")
    parser.add_argument("--scorer", choices=["rules", "classifier"], default="rules")
    parser.add_argument("--video", type=str, default=None,
                         help="Path to a video file to score headlessly instead of launching the Streamlit webcam UI.")
    parser.add_argument("--exercise", choices=list(EXERCISES), default="shoulder_abduction")
    parser.add_argument("--span", type=int, nargs=2, default=None, metavar=("START", "END"),
                         help="Frame indices [START, END] (inclusive), only with --video: equivalent to "
                              "pressing Start at frame START and Stop right after frame END. Frames "
                              "outside the span are ignored by the rep detector (src.pipeline.Session). "
                              "Omit to score the whole clip (Start before frame 0, never Stop) -- the "
                              "pre-this-flag behavior.")
    parser.add_argument("--reference", type=str, default=None,
                         help="Path to a Reference JSON (src.rules.load_reference()) to score against in "
                              "'reference_relative' mode. Ignored if the active rules config's mode isn't "
                              "'reference_relative'; if that mode is active but this is omitted, score_rep() "
                              "falls back to absolute thresholds and reports a one-line warning per rep.")
    return parser.parse_args(sys.argv[1:])


def run_headless(video_path: str, exercise: str, scorer: str, span: tuple[int, int] | None = None,
                  reference_path: str | None = None) -> None:
    """--video path: score a video file frame-by-frame with no Streamlit
    UI, printing per-rep results to stdout. Used for verification against
    real recorded clips (no webcam available in that context).

    `span`, if given, is (start_frame, end_frame) inclusive: Session.
    start() is called exactly at frame_idx == start_frame, Session.
    stop() right after processing frame_idx == end_frame -- frames
    outside that span are ignored by the rep detector entirely. If
    omitted, Session.start() is called before frame 0 and never
    stopped, which is exactly the pre-this-flag behavior (every frame
    reaches the rep detector)."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Could not open video: {video_path}")
        return
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    config = None
    classifier = None
    correct_feature_ranges = None
    required_roles = None
    if scorer == "rules":
        try:
            config = rules_module.load_config(exercise)
        except FileNotFoundError as exc:
            print(str(exc))
            cap.release()
            return
        required_roles = rules_module.required_joint_roles(exercise)
    else:
        if reference_path:
            print("WARNING: --reference is only used with --scorer rules; ignored with --scorer classifier.")
        print(CLASSIFIER_WARNING)
        try:
            classifier, correct_feature_ranges = load_classifier_for_live_use(exercise)
        except RuntimeError as exc:
            print(str(exc))
            cap.release()
            return
        if classifier is None:
            print(f"No trained model at {MODELS_DIR / f'{exercise}.pkl'} -- cannot score with --scorer classifier.")
            cap.release()
            return

    reference = None
    if scorer == "rules" and reference_path:
        reference = rules_module.load_reference(reference_path)
        print(f"Reference: {reference_path} (name={reference['name']}, k_reps={reference['k_reps']})")

    session = Session(exercise)
    smoother = build_smoother()
    cue_cooldown = rules_module.CueCooldown(config["cue_cooldown_s"]["value"]) if scorer == "rules" else None
    rep_count = 0
    frame_idx = 0
    last_hint_printed = None
    if span is None:
        session.start()  # Start before frame 0, never Stop -- identical to the pre-this-flag behavior
    print(f"Scoring {video_path} (exercise={exercise}, scorer={scorer}, fps={fps:.2f}, smoothing={'on' if smoother else 'off'}"
          f"{f', span={span}' if span else ''})")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = frame_idx / fps
        if span is not None and frame_idx == span[0]:
            session.start()
        landmarks = get_pose_landmarks(frame)
        event, payload, _visible, _failed = session.process_frame(landmarks, smoother, t, required_roles)
        if span is not None and frame_idx == span[1]:
            session.stop()
        frame_idx += 1

        if session.detector is not None and session.detector.state == "CALIBRATING":
            hint = session.detector.calibration_hint()
            if hint and hint != last_hint_printed:
                print(f"  (calibration stalled at t={t:.1f}s: {hint})")
                last_hint_printed = hint
        else:
            last_hint_printed = None

        if event == "rep_complete":
            rep_count += 1
            if scorer == "rules":
                rep = {
                    "angle_deg": payload["angle_deg"],
                    "elbow_angle_deg": payload["elbow_angle_deg"],
                    "trunk_lean_deg": payload["trunk_lean_deg"],
                    "valid_fraction": payload["valid_fraction"],
                }
                result = rules_module.score_rep(rep, config, fps, reference=reference)
                print(f"Rep {rep_count}: {result['status'].upper()}  failed_rules={result['failed_rules']}  "
                      f"valid_fraction={result['valid_fraction']:.2f}")
                for rule_id, r in result["rules"].items():
                    print(f"    {rule_id}: measured={r['measured']:.1f}  "
                          f"allowed=[{r['allowed'][0]:.1f}, {r['allowed'][1]:.1f}]  passed={r['passed']}")
                print(f"    message: {message_for_rules_result(result)}")
                if result["warning"]:
                    print(f"    warning: {result['warning']}")
                cues = cue_cooldown.cues_to_speak(result["failed_rules"], config["cues"], now=t) if result["status"] == RuleStatus.FAIL.value else []
                if result["status"] == RuleStatus.INSUFFICIENT_DATA.value and result["cue"] and cue_cooldown.should_fire(RuleStatus.INSUFFICIENT_DATA.value, now=t):
                    cues = [result["cue"]]
                    cue_cooldown.record(RuleStatus.INSUFFICIENT_DATA.value, now=t)
                if cues:
                    print(f"    cues: {cues}")
            else:
                agg = extract_rep_features(pd.DataFrame({"angle_deg": payload["angle_deg"]}))
                result = classifier.predict(agg) if classifier else None
                if result:
                    note = ""
                    if correct_feature_ranges and not is_within_correct_range(agg, correct_feature_ranges):
                        note = "  (outside training-correct range)"
                    print(f"Rep {rep_count}: classifier is_correct={result['is_correct']}  "
                          f"confidence={result['confidence']:.2f}{note}")
                else:
                    print(f"Rep {rep_count}: no trained model available.")
        elif event == "rep_discarded":
            print(f"  (rep discarded: {payload['reason_code']} -- {payload['message']})")

    cap.release()
    if rep_count == 0:
        print("No completed reps detected in this clip.")


WATCHED_FOR_FRAMING = [13, 14, 15, 16]  # both elbows and wrists: warn if either leaves the frame
PREVIEW_WIDTH = 640
# After Start, recording begins once framing has passed continuously for
# this long -- so someone recording themselves can press Start at the
# laptop and then walk back into position.
ARM_HOLD_S = 1.0


def release_clip_recorder() -> None:
    """Close the record-mode camera (if open) so another mode can use it."""
    recorder = st.session_state.pop("clip_recorder", None)
    if recorder is not None:
        result = recorder.close()
        if result is not None:  # left the mode mid-take: don't keep a half clip
            Path(result.path).unlink(missing_ok=True)
        st.session_state.pop("clip_take", None)
    st.session_state.pop("clip_armed", None)


QC_ICON = {clip_qc.VERDICT_OK: "✅", clip_qc.VERDICT_CHECK: "⚠️", clip_qc.VERDICT_RERECORD: "🔁"}
REPO_ROOT = Path(__file__).resolve().parent


def start_clip_check(take: dict, result) -> None:
    """Run scripts/check_clip.py on the just-saved clip in a separate
    process (its own MediaPipe model, so it can't collide with the live
    preview's). The result lands in <clip>.qc.json; the record loop polls
    for it."""
    clip = Path(take["path"])
    clip_qc.qc_path_for(clip).unlink(missing_ok=True)
    cmd = [sys.executable, str(REPO_ROOT / "scripts" / "check_clip.py"), str(clip),
           "--exercise", take["exercise"], "--role", take["shot"].role, "--intended", take["shot"].intended,
           "--expected-reps", str(take["shot"].reps), "--header-fps", str(result.header_fps),
           "--dropped-frames", str(result.dropped_frames)]
    if result.measured_fps:
        cmd += ["--measured-fps", str(result.measured_fps)]
    log = open(clip.with_name(clip.name + ".qc.log"), "w")
    proc = subprocess.Popen(cmd, cwd=REPO_ROOT, stdout=log, stderr=subprocess.STDOUT)
    log.close()  # the child keeps its own handle
    st.session_state.setdefault("clip_checks", {})[clip.as_posix()] = {
        "proc": proc, "exercise": take["exercise"], "shot_key": take["shot"].key, "announced": False}
    st.session_state.clip_last_checked = clip.as_posix()


def clip_check_state(clip: Path):
    """("pending", None) | ("done", result dict) | ("failed", None) | (None, None)."""
    job = st.session_state.get("clip_checks", {}).get(Path(clip).as_posix())
    if job is not None and job["proc"].poll() is None:
        return "pending", None
    result = clip_qc.load_result(clip)
    if result is not None:
        return "done", result
    if job is not None:
        return "failed", None
    return None, None


def show_check_result(clip: Path, heading: str) -> None:
    state, result = clip_check_state(clip)
    if state == "pending":
        st.info(f"{heading}: checking `{Path(clip).name}`... (runs in the background; you can carry on)")
    elif state == "failed":
        st.error(f"{heading}: the check for `{Path(clip).name}` didn't finish. See "
                 f"`{Path(clip).name}.qc.log` next to the clip.")
    elif state == "done":
        verdict = result["verdict"]
        lines = [f"**{heading}: {QC_ICON[verdict]} {verdict.upper()}** (`{Path(clip).name}`)"]
        lines += [f"- Re-record because: {p}" for p in result["problems"]]
        lines += [f"- Check: {w}" for w in result["warnings"]]
        lines += [f"- {f}" for f in result["facts"]]
        {clip_qc.VERDICT_OK: st.success, clip_qc.VERDICT_CHECK: st.warning,
         clip_qc.VERDICT_RERECORD: st.error}[verdict]("\n".join(lines))


def finished_checks_to_announce():
    """Checks that finished since the last announcement: [(clip, job, result)]."""
    out = []
    for clip, job in st.session_state.get("clip_checks", {}).items():
        if not job["announced"] and job["proc"].poll() is not None:
            job["announced"] = True
            out.append((clip, job, clip_qc.load_result(clip)))
    return out


def framing_for_frame(frame, exercise: str):
    """Run pose once on `frame` and check framing on the image-space
    landmarks: the active side's landmarks the exercise's rules need
    must clear the 0.5 visibility gate and be inside the image; any
    elbow/wrist leaving the image is a warning."""
    normalized, _world = get_pose_landmarks_pair(frame)
    required = []
    if normalized is not None:
        side = select_side(normalized)
        required = sorted(side[role] for role in rules_module.required_joint_roles(exercise))
    result = clip_recorder.check_framing(normalized, required, WATCHED_FOR_FRAMING, labels=LANDMARK_LABELS,
                                         min_visibility=MIN_VISIBILITY)
    return result, normalized


def draw_framing_preview(frame, normalized, framing, recording_s: float | None):
    """Downscaled preview copy with landmark dots and status text. The
    recorded file never sees this; it gets the raw frames."""
    h, w = frame.shape[:2]
    scale = PREVIEW_WIDTH / w
    preview = cv2.resize(frame, (PREVIEW_WIDTH, int(h * scale)))
    ph, pw = preview.shape[:2]
    if normalized is not None:
        for i in (11, 12, 13, 14, 15, 16, 23, 24):
            x, y, _z, vis = normalized[i]
            bad = vis < MIN_VISIBILITY or i in framing.out_of_frame or i in framing.low_visibility
            cv2.circle(preview, (int(x * pw), int(y * ph)), 5, (0, 0, 220) if bad else (0, 200, 0), -1)
    if recording_s is not None:
        cv2.circle(preview, (pw - 90, 25), 9, (0, 0, 230), -1)
        cv2.putText(preview, f"REC {recording_s:4.0f}s", (pw - 75, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 230), 2, cv2.LINE_AA)
    return draw_overlay(preview, "Framing OK" if framing.ready and not framing.out_of_frame
                        else "Check framing", True if framing.ready and not framing.out_of_frame else None)


def record_clips_ui(exercise: str, subject_raw: str) -> None:
    """'Record evaluation clips' mode: walks through clip_recorder's shot
    list for `exercise`, records raw camera frames to data/recordings/
    <subject>/<protocol filename>.mp4 and upserts data/own_manifest.csv."""
    st.subheader("Record evaluation clips")
    st.caption("Guided shot list from docs/recording_protocol.md. Each clip is saved as raw camera "
               "frames (no overlay) under data/recordings/<subject>/ and gets a row in "
               "data/own_manifest.csv for scripts/evaluate_own_clips.py. Record everything for one "
               "subject in one sitting, same spot and lighting.")
    try:
        subject = clip_recorder.sanitize_subject(subject_raw)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    st.write(f"Subject id: **{subject}** (from the User ID field above)")
    setup_notes = st.text_input(
        "Setup notes for this sitting (camera, distance, lighting, clothing)",
        key="clip_setup_notes", placeholder="e.g. laptop webcam, 2.0 m, overhead light, dark t-shirt short sleeves")

    shots = clip_recorder.shot_list(exercise)
    take = st.session_state.get("clip_take")  # the take being recorded right now, if any
    armed = st.session_state.get("clip_armed")  # Start pressed, waiting for framing to pass
    recording = take is not None
    busy = recording or armed is not None
    done = clip_recorder.recorded_shot_keys(exercise, subject)

    # Current shot: remembered per exercise; starts at the first not-yet-recorded one.
    idx_key = f"clip_idx_{exercise}_{subject}"
    if idx_key not in st.session_state:
        st.session_state[idx_key] = next((i for i, s in enumerate(shots) if s.key not in done), 0)

    st.progress(len(done & {s.key for s in shots}) / len(shots),
                text=f"{len(done & {s.key for s in shots})}/{len(shots)} clips recorded for {EXERCISES[exercise]}")
    def status_icon(s) -> str:
        if s.key not in done:
            return "⬜"
        state, result = clip_check_state(clip_recorder.clip_path(exercise, subject, s))
        return {"pending": "⏳", "failed": "❓"}.get(state, QC_ICON[result["verdict"]] if result else "☑️")

    labels = [f"{status_icon(s)} {i + 1}. {s.role} / {s.intended} ({s.reps} reps)"
              for i, s in enumerate(shots)]
    chosen = st.radio("Shot list (click to jump to a clip). ✅ check passed, ⚠️ look at the warning, "
                      "🔁 record again, ⏳ checking", labels, index=st.session_state[idx_key],
                      disabled=busy)
    st.session_state[idx_key] = labels.index(chosen)

    nav1, nav2, _ = st.columns([1, 1, 3])
    if nav1.button("◀ Previous", disabled=busy or st.session_state[idx_key] == 0):
        st.session_state[idx_key] -= 1
        st.rerun()
    if nav2.button("Skip ▶", disabled=busy or st.session_state[idx_key] == len(shots) - 1):
        st.session_state[idx_key] += 1
        st.rerun()

    pending = take or armed
    shot = pending["shot"] if pending else shots[st.session_state[idx_key]]
    path = pending["path"] if pending else clip_recorder.clip_path(exercise, subject, shot)
    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        c1.metric("Role", shot.role)
        c2.metric("Intended label", shot.intended)
        c3.metric("Reps", shot.reps)
        st.markdown(f"**How to do it:** {shot.instruction}")
        if shot.expected_rule:
            st.caption(f"Expected to fail the `{shot.expected_rule}` rule.")
        st.caption(f"File: `{path.as_posix()}`")
        if shot.key in done and not busy:
            st.info("Already recorded. Recording again replaces the file and its manifest row.")
            show_check_result(path, "Check for this clip")

    last_checked = st.session_state.get("clip_last_checked")
    if last_checked and Path(last_checked) != path and Path(last_checked).exists():
        show_check_result(Path(last_checked), "Last saved clip")

    # --- camera ---------------------------------------------------------
    recorder = st.session_state.get("clip_recorder")
    cam1, cam2 = st.columns(2)
    if cam1.button("Open camera", disabled=recorder is not None):
        try:
            capture, info = clip_recorder.open_recording_camera()
        except RuntimeError as exc:
            st.error(f"Could not open the camera: {exc}")
            st.stop()
        recorder = clip_recorder.ClipRecorder(capture)
        recorder.start()
        recorder.wait_for_frames(30, timeout_s=10.0)  # ~1 s of frames for a first fps reading
        st.session_state.clip_recorder = recorder
        st.session_state.clip_camera_info = info
    if cam2.button("Close camera", disabled=recorder is None or busy):
        release_clip_recorder()
        recorder = None

    if recorder is None:
        st.info("Open the camera to see the preview and framing check.")
        return
    if recorder.error and not recording:
        st.error(f"{recorder.error} Close and reopen the camera.")
        return

    frame, _ = recorder.latest()
    if frame is not None:
        fh, fw = frame.shape[:2]
        fps_now = recorder.measured_fps()
        st.caption(f"Camera format: {fw}x{fh}, measured {fps_now:.1f} fps"
                   if fps_now else f"Camera format: {fw}x{fh}, fps not measured yet")
        warning = clip_recorder.format_warning(fw, fh, fps_now)
        if warning:
            st.warning(warning)

    # --- record controls ------------------------------------------------
    r1, r2, r3 = st.columns(3)
    start_clicked = r1.button("⏺ Start recording", type="primary", disabled=busy)
    stop_clicked = r2.button("⏹ Stop and save", disabled=not recording)
    discard_clicked = r3.button("Cancel / discard take", disabled=not busy)
    st.caption(f"Start arms the take: recording begins by itself once the framing check has passed for "
               f"{ARM_HOLD_S:.0f} s, with a spoken cue, so you can press Start and then walk into position. "
               "After the last rep, hold still at rest for a moment before walking back to press Stop.")

    if start_clicked:
        st.session_state.clip_armed = {"shot": shot, "path": path, "exercise": exercise,
                                       "subject": subject, "ok_since": None}
        st.rerun()  # redraw with the armed-state buttons

    if stop_clicked and recording:
        result = recorder.stop_recording()
        st.session_state.pop("clip_take")
        notes = "; ".join(part for part in [
            setup_notes.strip(), result.summary(),
            f"recorded {time.strftime('%Y-%m-%d %H:%M:%S')}",
        ] if part)
        clip_recorder.upsert_manifest_row(
            clip_recorder.manifest_row(take["exercise"], take["subject"], take["shot"], take["path"], notes))
        start_clip_check(take, result)
        msgs = [f"Saved `{result.path.as_posix()}`: {result.summary()}. Manifest row written; "
                "the quality check is running."]
        if result.fps_mismatch:
            msgs.append(f"WARNING: frames arrived at {result.measured_fps:.2f} fps but the file header says "
                        f"{result.header_fps:.2f} fps, so it will play back at the wrong speed. Re-record it.")
        if result.dropped_frames:
            msgs.append(f"WARNING: {result.dropped_frames} frames were dropped (the disk writer fell behind). "
                        "Re-record it.")
        st.session_state.clip_last_result = msgs
        # Move on to the next clip that still needs recording.
        done = clip_recorder.recorded_shot_keys(exercise, subject)
        current = st.session_state[idx_key]
        order = list(range(current + 1, len(shots))) + list(range(0, current + 1))
        st.session_state[idx_key] = next((i for i in order if shots[i].key not in done), current)
        st.rerun()

    if discard_clicked and busy:
        if recording:
            recorder.discard_recording()
            st.session_state.pop("clip_take")
            st.session_state.clip_last_result = ["Take discarded; nothing saved and the manifest is unchanged."]
        else:
            st.session_state.pop("clip_armed")
            st.session_state.clip_last_result = ["Start cancelled; nothing was recorded."]
        st.rerun()

    for msg in st.session_state.pop("clip_last_result", []):
        (st.warning if msg.startswith("WARNING") else st.success)(msg)
    if len(done & {s.key for s in shots}) == len(shots):
        st.success(f"All {len(shots)} {EXERCISES[exercise]} clips are recorded for {subject}. Run "
                   f"`python scripts/evaluate_own_clips.py --exercise {exercise} --subject {subject}`.")

    # --- live preview + framing check (runs until the next button click) -
    frame_slot = st.empty()
    status_slot = st.empty()
    last_idx = -1
    last_poll = 0.0
    while True:
        if recorder.error:
            status_slot.error(f"{recorder.error} The take in progress will be saved up to this point "
                              "when you press Stop." if recording else recorder.error)
            break
        frame, idx = recorder.latest()
        if frame is None or idx == last_idx:
            time.sleep(0.005)
            continue
        if time.monotonic() - last_poll > 0.5:  # announce finished clip checks
            last_poll = time.monotonic()
            finished = finished_checks_to_announce()
            if finished:
                if "clip_speech" not in st.session_state:
                    st.session_state.clip_speech = SpeechFeedback()
                for clip, job, result in finished:
                    if result is None:
                        continue
                    st.session_state.clip_speech.speak(result["spoken"])
                    # Bad clip of this exercise: jump back to it (unless mid-take).
                    if (result["verdict"] == clip_qc.VERDICT_RERECORD and not busy
                            and job["exercise"] == exercise):
                        st.session_state[idx_key] = [s.key for s in shots].index(job["shot_key"])
                st.rerun()
        last_idx = idx
        framing, normalized = framing_for_frame(frame, exercise)
        now = time.monotonic()
        if armed is not None:
            if not framing.ready:
                armed["ok_since"] = None
            elif armed["ok_since"] is None:
                armed["ok_since"] = now
            elif now - armed["ok_since"] >= ARM_HOLD_S:
                header_fps = recorder.start_recording(path)
                st.session_state.clip_take = {**armed, "started": now, "header_fps": header_fps}
                st.session_state.pop("clip_armed")
                if "clip_speech" not in st.session_state:
                    st.session_state.clip_speech = SpeechFeedback()
                st.session_state.clip_speech.speak(f"Recording. Do {shot.reps} reps.")
                st.rerun()  # redraw with the recording-state buttons
        elapsed = now - take["started"] if recording else None
        frame_slot.image(draw_framing_preview(frame, normalized, framing, elapsed), channels="BGR")
        if recording:
            prefix = f"Recording {shot.role}/{shot.intended}: do {shot.reps} reps, then press Stop. "
        elif armed is not None:
            prefix = "Armed: recording starts once the framing check has passed for 1 s. "
        else:
            prefix = ""
        if framing.ready and not framing.out_of_frame:
            status_slot.success(prefix + "Framing OK: required landmarks visible and in frame.")
        elif framing.ready:
            status_slot.warning(prefix + framing.message)
        else:
            status_slot.error(prefix + framing.message)


if __name__ == "__main__":
    ARGS = parse_args()

    if ARGS.video:
        run_headless(ARGS.video, ARGS.exercise, ARGS.scorer, tuple(ARGS.span) if ARGS.span else None, ARGS.reference)
        raise SystemExit(0)

    st.set_page_config(page_title="cvPhysio", layout="centered")
    st.title("cvPhysio — AI Rehabilitation Coach")

    exercise_label = st.selectbox("Exercise", list(EXERCISES.values()))
    exercise = next(key for key, label in EXERCISES.items() if label == exercise_label)
    user_id = st.text_input("User ID", value="demo")
    ui_mode = st.radio("Mode", ["Score a session", "Record reference", "Record evaluation clips"])

    if ui_mode != "Record evaluation clips":
        release_clip_recorder()  # free the camera the record mode may still hold

    if ui_mode == "Record evaluation clips":
        record_clips_ui(exercise, user_id)

    elif ui_mode == "Score a session":
        classifier = None
        correct_feature_ranges = None
        rules_config = None
        if ARGS.scorer == "classifier":
            st.warning(CLASSIFIER_WARNING)
            try:
                classifier, correct_feature_ranges = load_classifier_for_live_use(exercise)
            except RuntimeError as exc:
                st.error(str(exc))
                st.stop()
            if classifier is None:
                st.warning(f"No trained model at {MODELS_DIR / f'{exercise}.pkl'} — showing pose and angle only, no correctness label.")
        else:
            try:
                rules_config = rules_module.load_config(exercise)
            except FileNotFoundError as exc:
                st.error(str(exc))
                st.stop()

        # Per-patient reference, chosen at session start (before Start is
        # pressed) -- only meaningful for --scorer rules, and only takes
        # effect if rules_config["mode"] == "reference_relative"; score_rep()
        # itself ignores it otherwise, so picking one is always safe.
        reference = None
        if ARGS.scorer == "rules":
            reference_dir = Path("data/references")
            reference_files = sorted(reference_dir.glob("*.json")) if reference_dir.exists() else []
            reference_choice = st.selectbox("Patient reference (optional)", ["None"] + [f.stem for f in reference_files])
            if reference_choice != "None":
                reference = rules_module.load_reference(reference_dir / f"{reference_choice}.json")
                st.info(f"Using reference '{reference_choice}' (k_reps={reference['k_reps']}, "
                        f"config mode={rules_config.get('mode', 'absolute')!r})")

        if "running" not in st.session_state:
            st.session_state.running = False

        col1, col2 = st.columns(2)
        if col1.button("Start session"):
            st.session_state.running = True
        if col2.button("Stop session"):
            st.session_state.running = False

        frame_slot = st.empty()
        status_slot = st.empty()

        if st.session_state.running:
            try:
                capture = open_webcam()
            except RuntimeError as exc:
                st.error(f"Could not open the camera: {exc}")
                st.session_state.running = False
                st.stop()
            fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
            camera_info = {
                "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                "fps": round(fps, 2),
            }
            tracker = SessionTracker(user_id=user_id, exercise=exercise, camera_info=camera_info)
            session = Session(exercise)
            session.start()  # "Start session" button already gated entry into this block -- begin calibrating now
            smoother = build_smoother()
            required_roles = rules_module.required_joint_roles(exercise) if rules_config else None
            speech = SpeechFeedback()
            cue_cooldown = rules_module.CueCooldown(rules_config["cue_cooldown_s"]["value"]) if rules_config else None
            rep_count = 0
            last_message = "Ready — begin your repetition."
            last_is_correct = None
            try:
                while st.session_state.running:
                    ok, frame = capture.read()
                    if not ok:
                        st.error("Could not read from camera.")
                        break

                    landmarks = get_pose_landmarks(frame)
                    t = time.monotonic()  # live webcam: real arrival time, not an assumed fixed rate
                    event, payload, visible, failed = session.process_frame(landmarks, smoother, t, required_roles)

                    if event == "rep_complete":
                        rep_count += 1
                        if ARGS.scorer == "rules":
                            rep = {
                                "angle_deg": payload["angle_deg"],
                                "elbow_angle_deg": payload["elbow_angle_deg"],
                                "trunk_lean_deg": payload["trunk_lean_deg"],
                                "valid_fraction": payload["valid_fraction"],
                            }
                            result = rules_module.score_rep(rep, rules_config, fps, reference=reference)
                            side_value = Counter(payload["side"]).most_common(1)[0][0]
                            tracker.add_rep(RepRecord(
                                exercise=exercise,
                                side=side_value,
                                angle_deg=max(rep["angle_deg"]),
                                status=result["status"],
                                confidence=None,
                            ))
                            last_message = f"Rep {rep_count}: {message_for_rules_result(result)}"
                            if result["warning"]:
                                st.warning(result["warning"])
                            last_is_correct = {
                                RuleStatus.PASS.value: True, RuleStatus.FAIL.value: False, RuleStatus.INSUFFICIENT_DATA.value: None,
                            }[result["status"]]
                            cues = cue_cooldown.cues_to_speak(result["failed_rules"], rules_config["cues"]) if result["status"] == RuleStatus.FAIL.value else []
                            if result["status"] == RuleStatus.INSUFFICIENT_DATA.value and result["cue"] and cue_cooldown.should_fire(RuleStatus.INSUFFICIENT_DATA.value):
                                cues = [result["cue"]]
                                cue_cooldown.record(RuleStatus.INSUFFICIENT_DATA.value)
                            for cue in cues:
                                speech.speak(cue)
                            if not cues:
                                speech.speak(last_message)
                        else:
                            rep_frames = pd.DataFrame({"angle_deg": payload["angle_deg"]})
                            agg = extract_rep_features(rep_frames)
                            result = classifier.predict(agg) if classifier else None
                            side_value = Counter(payload["side"]).most_common(1)[0][0]
                            if classifier and result:
                                tracker.add_rep(RepRecord(
                                    exercise=exercise,
                                    side=side_value,
                                    angle_deg=agg["angle_max_deg"],
                                    status=(RuleStatus.PASS if result["is_correct"] else RuleStatus.FAIL).value,
                                    confidence=result["confidence"],
                                ))
                                last_message = f"Rep {rep_count}: {message_for_result(result, None)}"
                                if correct_feature_ranges and not is_within_correct_range(agg, correct_feature_ranges):
                                    last_message += (
                                        " (Note: this rep's motion was outside the range seen in training "
                                        "data labeled correct — treat this result with extra caution.)"
                                    )
                                last_is_correct = result["is_correct"]
                            else:
                                last_message = f"Rep {rep_count} complete — no trained model, correctness not shown."
                                last_is_correct = None
                            speech.speak(last_message)  # spoken cue once per completed rep, not per frame
                    elif event == "rep_discarded":
                        tracker.add_discard(DiscardRecord(
                            exercise=exercise, reason_code=payload["reason_code"], message=payload["message"],
                        ))
                        st.warning(payload["message"])

                    stall_hint = (
                        session.detector.calibration_hint()
                        if session.detector is not None and session.detector.state == "CALIBRATING" else None
                    )
                    if stall_hint:
                        # Stable, actionable hint once stuck calibrating -- takes
                        # priority over the flickery per-frame low-visibility message.
                        message, overlay_is_correct = stall_hint, None
                    elif landmarks is None:
                        message, overlay_is_correct = "No person detected.", None
                    elif not visible:
                        message, overlay_is_correct = message_for_result(None, failed), None
                    elif session.detector is not None and session.detector.state == "CALIBRATING":
                        message, overlay_is_correct = "Calibrating rest position — please hold still...", None
                    elif session.detector is not None and session.detector.state == "MOVING":
                        message, overlay_is_correct = "Repetition in progress...", None
                    else:  # RESTING
                        message, overlay_is_correct = last_message, last_is_correct

                    status_slot.write(message)
                    annotated = draw_overlay(frame, message, overlay_is_correct)
                    frame_slot.image(annotated, channels="BGR")
            finally:
                session.stop()  # loop exited (camera failure, or "Stop session" interrupting this script run) --
                # any rep still MOVING at this moment is simply never completed: its buffered frames live only
                # on session.detector, which is about to go out of scope, so it's discarded by construction,
                # never scored, never written anywhere.
                capture.release()
                tracker.save()  # always, even a totally empty session -- writes a header-only CSV, never a 0-byte file
                st.json(tracker.summary())

    else:  # ui_mode == "Record reference"
        st.subheader("Record a reference")
        st.caption("Captures K repetitions (Start -> K reps -> saved) and stores their median "
                   "peak angle/elbow minimum/trunk-lean maximum/tempo as a named Reference "
                   "(data/references/<name>.json), for 'reference_relative' scoring mode.")
        reference_name = st.text_input("Reference name", value=f"{user_id}_{exercise}")
        k_reps = int(st.number_input("Number of reference reps (K)", min_value=1, max_value=10,
                                      value=rules_module.DEFAULT_REFERENCE_K, step=1))

        if "recording_reference" not in st.session_state:
            st.session_state.recording_reference = False
        col1, col2 = st.columns(2)
        if col1.button("Start recording"):
            st.session_state.recording_reference = True
        if col2.button("Stop recording"):
            st.session_state.recording_reference = False

        frame_slot = st.empty()
        status_slot = st.empty()

        if st.session_state.recording_reference:
            try:
                capture = open_webcam()
            except RuntimeError as exc:
                st.error(f"Could not open the camera: {exc}")
                st.session_state.recording_reference = False
                st.stop()
            fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
            session = Session(exercise)
            session.start()
            smoother = build_smoother()
            required_roles = rules_module.required_joint_roles(exercise)
            collected_reps = []
            try:
                while st.session_state.recording_reference and len(collected_reps) < k_reps:
                    ok, frame = capture.read()
                    if not ok:
                        st.error("Could not read from camera.")
                        break

                    landmarks = get_pose_landmarks(frame)
                    t = time.monotonic()
                    event, payload, visible, failed = session.process_frame(landmarks, smoother, t, required_roles)

                    if event == "rep_complete":
                        collected_reps.append({
                            "angle_deg": payload["angle_deg"], "elbow_angle_deg": payload["elbow_angle_deg"],
                            "trunk_lean_deg": payload["trunk_lean_deg"],
                        })
                        status_slot.write(f"Captured rep {len(collected_reps)}/{k_reps}")
                    elif event == "rep_discarded":
                        st.warning(payload["message"])

                    stall_hint = (
                        session.detector.calibration_hint()
                        if session.detector is not None and session.detector.state == "CALIBRATING" else None
                    )
                    if stall_hint:
                        message = stall_hint
                    elif session.detector is not None and session.detector.state == "CALIBRATING":
                        message = "Calibrating rest position — please hold still..."
                    else:
                        message = f"Captured {len(collected_reps)}/{k_reps} reference reps -- keep going..."

                    annotated = draw_overlay(frame, message, None)
                    frame_slot.image(annotated, channels="BGR")
            finally:
                session.stop()
                capture.release()

            if len(collected_reps) >= k_reps:
                st.session_state.recording_reference = False
                try:
                    elbow_target = rules_module.elbow_target_for(rules_module.load_config(exercise))
                except FileNotFoundError:
                    elbow_target = rules_module.DEFAULT_ELBOW_TARGET_DEG
                reference = rules_module.build_reference(reference_name, exercise, collected_reps, fps,
                                                         elbow_target_deg=elbow_target)
                saved_path = rules_module.save_reference(reference)
                st.success(f"Saved reference '{reference_name}' ({len(collected_reps)} reps) to {saved_path}")
                st.json(reference["medians"])
