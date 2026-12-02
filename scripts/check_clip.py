"""Recording-quality check for ONE saved evaluation clip.

    python scripts/check_clip.py data/recordings/s01/abd_eval_correct_01.mp4 \
        --exercise shoulder_abduction --role eval --intended correct --expected-reps 10

Runs the clip once through the same live pipeline the evaluator uses
(src.pipeline.Session + RepDetector, confidence gate on the exercise's
required landmarks), gathers recording-quality statistics, and passes
them to src.clip_qc.assess(). Writes the result as JSON next to the
clip (<clip>.qc.json, or --out) and prints it.

app.py's "Record evaluation clips" mode starts this in a separate
process right after each Stop and save, so it never shares the live
preview's MediaPipe model and the UI stays responsive. It never runs
the rules scorer (see src/clip_qc.py for why).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import clip_qc, clip_recorder  # noqa: E402
from src import rules as rules_module  # noqa: E402


def gather_stats(video_path: Path, exercise: str) -> dict:
    from src import pose_estimation
    from src.pipeline import Session, build_smoother

    pose_estimation.reset_tracking()  # fresh tracking state per video (see pose_estimation.reset_tracking)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"n_frames": 0}
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stats = {"video_fps": fps, "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
             "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), "n_frames": 0,
             "frames_with_pose": 0, "frames_visible": 0, "calibrated": False,
             "calibration_hint": None, "reps": [], "discards": [], "rest_deg": None}
    required_roles = rules_module.required_joint_roles(exercise)
    session = Session(exercise)
    session.start()
    smoother = build_smoother()
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        landmarks = pose_estimation.get_pose_landmarks(frame)
        event, payload, visible, _failed = session.process_frame(landmarks, smoother, idx / fps, required_roles)
        stats["frames_with_pose"] += landmarks is not None
        stats["frames_visible"] += bool(visible)
        if session.detector.state != "CALIBRATING":
            stats["calibrated"] = True
            if stats["rest_deg"] is None and session.detector.baseline is not None:
                stats["rest_deg"] = float(session.detector.baseline)  # the still start position's angle
        elif stats["calibration_hint"] is None:
            stats["calibration_hint"] = session.detector.calibration_hint()
        if event == "rep_complete":
            stats["reps"].append({"valid_fraction": payload["valid_fraction"], "end_frame": idx})
        elif event == "rep_discarded":
            stats["discards"].append({"reason_code": payload["reason_code"], "frame": idx})
        idx += 1
    held = session.stop()  # a rep src.pipeline.HalfRepMerger was still holding at the clip's end
    if held is not None:
        stats["reps"].append({"valid_fraction": held["valid_fraction"], "end_frame": idx - 1})
    cap.release()
    stats["n_frames"] = idx
    return stats


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("clip", type=Path)
    p.add_argument("--exercise", required=True, choices=list(rules_module.RULE_IDS_BY_EXERCISE))
    p.add_argument("--role", required=True)
    p.add_argument("--intended", required=True)
    p.add_argument("--expected-reps", type=int, required=True)
    p.add_argument("--header-fps", type=float, default=None)
    p.add_argument("--measured-fps", type=float, default=None)
    p.add_argument("--dropped-frames", type=int, default=None)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)

    started = time.perf_counter()
    stats = gather_stats(args.clip, args.exercise)
    stats.update({"header_fps": args.header_fps, "measured_fps": args.measured_fps,
                  "dropped_frames": args.dropped_frames})
    min_valid = rules_module.load_config(args.exercise)["min_valid_fraction"]["value"]
    reference_rest = None
    if args.role != "reference":  # compare the start position with this subject's reference clip
        ref_shot = next(s for s in clip_recorder.shot_list(args.exercise) if s.role == "reference")
        ref_result = clip_qc.load_result(Path(args.clip).with_name(clip_recorder.clip_filename(args.exercise, ref_shot)))
        reference_rest = (ref_result or {}).get("stats", {}).get("rest_deg")
    result = clip_qc.assess(stats, args.role, args.intended, args.expected_reps, min_valid,
                            reference_rest_deg=reference_rest)
    result.update({"clip": Path(args.clip).as_posix(), "exercise": args.exercise, "role": args.role,
                   "intended": args.intended, "expected_reps": args.expected_reps,
                   "spoken": clip_qc.spoken_summary(result), "stats": stats,
                   "check_seconds": round(time.perf_counter() - started, 1)})
    out = args.out or clip_qc.qc_path_for(args.clip)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(result, indent=2))
    tmp.replace(out)  # the app polls for this file; never let it see a half-written one
    print(json.dumps({k: result[k] for k in ("verdict", "problems", "warnings", "facts")}, indent=2))
    return result


if __name__ == "__main__":
    main()
