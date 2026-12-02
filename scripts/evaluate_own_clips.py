"""Evaluation harness for the project's OWN recorded clips (see docs/
recording_protocol.md), not REHAB24-6. One exercise per run:

    python scripts/evaluate_own_clips.py --exercise shoulder_abduction --subject s01
    python scripts/evaluate_own_clips.py --exercise shoulder_rotation --subject s01

Rows are taken from data/own_manifest.csv where the `exercise` column
matches (or, for rows without one, the clip filename's abd_/rot_
prefix). --subject picks one subject's rows; it is required when the
manifest holds more than one subject, since a reference only applies to
the person it was recorded from.
 Unlike the REHAB24 scripts,
there is no external rep-boundary annotation for these clips -- rep
detection uses the SAME live src.pipeline.Session/RepDetector pipeline
app.py uses, run once per clip (never twice -- the detected reps are
reused for both scoring modes below).

1. Builds a Reference (src.rules.build_reference()) from the
   `role == "reference"` clip's first 3 detected reps (the
   "therapist" recording).
2. Derives reference_relative tolerances from the `role ==
   "calibration"` clip(s)' detected reps, via the SAME one-sided-
   deviation-from-the-reference-median method scripts/derive_
   reference_tolerances.py uses on REHAB24 data (prints n reps, warns
   if n < 30 -- a single 8-rep calibration clip will always warn).
3. Evaluates every `role == "eval"` clip ONCE (one rep-detection pass
   per clip) against BOTH the demo config (config/exercises/
   <exercise>.json, absolute mode) and the derived reference_relative
   config, reusing the same detected reps for both.

Tempo is computed with each video's own frame rate (its header fps),
never the processing throughput.

NEVER changes any threshold file itself -- config/exercises/
<exercise>.json is only read, and the derived reference_
relative config lives only in memory / in this run's own output file.

Metrics (Wilson 95% CI on every rate): false-fail rate on correct
eval reps; per fault type, the share flagged by ANY rule and by the
EXPECTED rule (src.clip_recorder.fault_to_rule(): abduction
fault_lowarm->peak_angle, fault_trunk->trunk_lean, fault_elbow->
elbow_straight, fault_fast->tempo; rotation fault_smallarc->
rotation_range, fault_elbow->elbow_bent, fault_trunk->trunk_lean,
fault_fast->tempo); which rules fire wrongly on correct reps;
insufficient_data rate; average processing FPS across eval clips.

Output: results/own_clips_eval_<exercise>[_<subject>].md and .csv
(one row per scored rep), both starting with commit hash, dirty flag,
landmark_space, config paths, manifest hash, and date.

IMPORTANT: this script's main() requires real recorded video files
listed in data/own_manifest.csv (role=reference/calibration/eval) --
it was built and unit-tested on synthetic/placeholder data only (see
tests/test_evaluate_own_clips.py), and has deliberately NOT been run
against data/own_manifest.csv's own EXAMPLE_ placeholder rows, which
point at video files that do not exist.
"""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
from collections import Counter
from datetime import date
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import clip_recorder
from src import rules as rules_module

MANIFEST_PATH = Path("data/own_manifest.csv")
RESULTS_DIR = Path("results")
DEFAULT_EXERCISE = "shoulder_abduction"
EXERCISES = tuple(clip_recorder.SHOT_LISTS)
N_REFERENCE_REPS = 3
MIN_N_WARNING = 30
# Kept for backward compatibility: the abduction mapping.
FAULT_TO_RULE = clip_recorder.fault_to_rule(DEFAULT_EXERCISE)
CLIP_PREFIX_TO_EXERCISE = {prefix: ex for ex, prefix in clip_recorder.EXERCISE_PREFIX.items()}

# Per exercise: summary feature (src.rules.rep_summary_features) -> the
# reference_relative tolerance key it sets.
TOLERANCE_FEATURES = {
    "shoulder_abduction": {
        "peak_angle": "tol_peak_deg", "elbow_min": "tol_elbow_deg",
        "trunk_max": "tol_trunk_deg", "tempo_s": "tol_tempo_frac",
    },
    "shoulder_rotation": {
        "angle_range": "tol_range_deg", "elbow_dev_max": "tol_elbow_dev_deg",
        "trunk_max": "tol_trunk_deg", "tempo_s": "tol_tempo_frac",
    },
}


def git_provenance() -> tuple[str, bool]:
    """(commit_hash, is_dirty) -- same helper as every other results-
    producing script in this project (duplicated, not imported, so this
    harness has no dependency on scripts/benchmark_rehab24.py's REHAB24-
    specific module state)."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, check=True,
        ).stdout
        return commit, bool(status.strip())
    except Exception:
        return "unknown", True


def manifest_hash(path: Path) -> str:
    if not path.exists():
        return "no-manifest"
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def read_manifest(path: Path) -> list[dict]:
    """Returns [] if the manifest doesn't exist yet -- same "nothing to
    evaluate" convention as scripts/evaluate_rules.py's read_manifest()."""
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def row_exercise(row: dict) -> str | None:
    """The row's `exercise` column, or (older rows without one) the
    exercise its clip filename's abd_/rot_ prefix names."""
    if row.get("exercise"):
        return row["exercise"]
    prefix = Path(row.get("clip", "")).name.split("_", 1)[0]
    return CLIP_PREFIX_TO_EXERCISE.get(prefix)


def select_rows(rows: list[dict], exercise: str, subject: str | None) -> list[dict]:
    """This exercise's rows, narrowed to `subject` if given. Raises
    ValueError if no subject is given and the rows span several."""
    rows = [r for r in rows if row_exercise(r) == exercise]
    if subject is not None:
        return [r for r in rows if r.get("subject", "") == subject]
    subjects = sorted({r.get("subject", "") for r in rows})
    if len(subjects) > 1:
        raise ValueError(f"Manifest has {exercise} rows for several subjects {subjects}; "
                         "pick one with --subject.")
    return rows


# ---------------------------------------------------------------------------
# Pure, synthetic-data-testable logic (no video, no MediaPipe below this line
# until process_clip_reps())
# ---------------------------------------------------------------------------

def wilson_interval(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score interval for a proportion k/n. (nan, nan) if n==0."""
    if n == 0:
        return float("nan"), float("nan")
    phat = k / n
    denom = 1 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    margin = (z * ((phat * (1 - phat) / n + z * z / (4 * n * n)) ** 0.5)) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def rate_with_ci(k: int, n: int) -> str:
    if n == 0:
        return "N/A (n=0)"
    lo, hi = wilson_interval(k, n)
    return f"{k}/{n} ({k / n:.1%}, 95% CI [{lo:.1%}, {hi:.1%}])"


def one_sided_deviation(feature: str, measured: dict, ref_medians: dict) -> float:
    """One-sided deviation in the direction src.rules' reference_relative
    bound penalizes: peak_angle/elbow_min (abduction) and angle_range
    (rotation arc) only for falling BELOW the reference (lower-bound-only
    rules); trunk_max and elbow_dev_max (rotation elbow drift from 90
    deg) only for rising ABOVE it (upper-bound-only rules); tempo_s is a
    two-sided fractional deviation. Abduction formulas match scripts/
    derive_reference_tolerances.py."""
    if feature in ("peak_angle", "elbow_min", "angle_range"):
        return max(0.0, ref_medians[feature] - measured[feature])
    if feature in ("trunk_max", "elbow_dev_max"):
        return max(0.0, measured[feature] - ref_medians[feature])
    if feature == "tempo_s":
        return abs(measured[feature] - ref_medians[feature]) / ref_medians[feature]
    raise ValueError(f"Unknown feature {feature!r}")


def derive_tolerances(calibration_reps: list[dict], fps: float, reference_medians: dict,
                      exercise: str = DEFAULT_EXERCISE,
                      elbow_target_deg: float = rules_module.DEFAULT_ELBOW_TARGET_DEG) -> dict:
    """calibration_reps: a list of rep dicts, each {"angle_deg": [...],
    "elbow_angle_deg": [...], "trunk_lean_deg": [...]} (one per detected
    calibration rep). Returns {<tol key>: value, ..., "raw_p95": {...},
    "n"} with the tolerance keys for `exercise` (TOLERANCE_FEATURES:
    abduction tol_peak_deg/tol_elbow_deg/tol_trunk_deg/tol_tempo_frac,
    rotation tol_range_deg/tol_elbow_dev_deg/tol_trunk_deg/
    tol_tempo_frac) -- p95 of the one-sided deviation from
    reference_medians, pooled over all calibration_reps, raised to
    src.rules.TOLERANCE_FLOORS where lower. Values are None if n == 0.
    """
    features = TOLERANCE_FEATURES[exercise]
    deviations = {feature: [] for feature in features}
    for rep in calibration_reps:
        feat = rules_module.rep_summary_features(rep, fps, elbow_target_deg)
        for feature in deviations:
            deviations[feature].append(one_sided_deviation(feature, feat, reference_medians))
    n = len(calibration_reps)
    raw = {tol_key: (float(np.percentile(deviations[feature], 95)) if n else None)
           for feature, tol_key in features.items()}
    # Same floors as scripts/derive_reference_tolerances.py (src.rules.
    # TOLERANCE_FLOORS); the unfloored p95s are kept under "raw_p95".
    result = {key: rules_module.apply_tolerance_floor(key, value) for key, value in raw.items()}
    result["raw_p95"] = raw
    result["n"] = n
    return result


def reference_relative_config(demo_config: dict, tolerances: dict, exercise: str, today: str,
                              commit: str) -> dict:
    """The demo config switched to reference_relative mode, with the
    derived tolerances in place of its placeholder tol_* values."""
    config = json.loads(json.dumps(demo_config))  # deep copy
    config.update({
        "exercise": exercise, "mode": "reference_relative",
        "derived_from": "own recorded calibration clip(s)",
        "n_calibration_reps": tolerances["n"], "date": today, "commit": commit,
    })
    for tol_key in TOLERANCE_FEATURES[exercise].values():
        config[tol_key] = {"value": tolerances[tol_key], "status": "derived",
                           "raw_p95": tolerances["raw_p95"][tol_key]}
    return config


def rep_count_metrics(detected: int, expected: int) -> dict:
    return {
        "detected": detected, "expected": expected, "exact_match": detected == expected,
        "within_1": abs(detected - expected) <= 1, "signed_error": detected - expected,
    }


def false_fail_rate(correct_results: list[dict]) -> tuple[int, int]:
    """correct_results: score_rep() result dicts for correct-intended
    reps. Returns (k, n) = (reps scored fail, reps actually scorable --
    insufficient_data reps excluded from the denominator, same
    convention as scripts/evaluate_rules.py)."""
    scorable = [r for r in correct_results if r["status"] != "insufficient_data"]
    k = sum(1 for r in scorable if r["status"] == "fail")
    return k, len(scorable)


def fault_detection_rates(results_by_intended: dict[str, list[dict]],
                          exercise: str = DEFAULT_EXERCISE) -> dict:
    """results_by_intended: {"fault_lowarm": [score_rep() result, ...], ...}.
    For each of `exercise`'s fault types: (k, n) flagged by ANY rule
    (status=="fail"), and (k, n) flagged specifically by that fault's
    EXPECTED rule (clip_recorder.fault_to_rule(exercise)) --
    insufficient_data reps excluded from n in both.
    """
    out = {}
    for fault, rule_id in clip_recorder.fault_to_rule(exercise).items():
        reps = results_by_intended.get(fault, [])
        scorable = [r for r in reps if r["status"] != "insufficient_data"]
        n = len(scorable)
        k_any = sum(1 for r in scorable if r["status"] == "fail")
        k_expected = sum(1 for r in scorable if rule_id in r["failed_rules"])
        out[fault] = {"rule_id": rule_id, "any": (k_any, n), "expected_rule": (k_expected, n)}
    return out


def wrong_rules_on_correct(correct_results: list[dict]) -> Counter:
    """Which rule(s) fire on a CORRECT rep that got scored fail --
    i.e. false-fail reasons, not failures on fault clips."""
    counts = Counter()
    for r in correct_results:
        if r["status"] == "fail":
            counts.update(r["failed_rules"])
    return counts


def insufficient_data_rate(all_results: list[dict]) -> tuple[int, int]:
    k = sum(1 for r in all_results if r["status"] == "insufficient_data")
    return k, len(all_results)


# ---------------------------------------------------------------------------
# Video-processing glue -- real MediaPipe, real video decode. NOT exercised
# by this script's own tests (see module docstring); only called from
# main(), which this task's instructions say not to run yet.
# ---------------------------------------------------------------------------

def process_clip_reps(video_path: Path, exercise: str) -> tuple[list[dict], float, float]:
    """Runs the WHOLE clip through Session+RepDetector exactly once
    (Start before frame 0, never Stop -- the same default app.py's
    run_headless() uses with no --span). Returns (detected_reps,
    fps_measured, video_fps): detected_reps is a list of {"angle_deg",
    "elbow_angle_deg", "trunk_lean_deg", "valid_fraction"} dicts, one
    per rep_complete event, in detection order; fps_measured is frames
    processed / wall-clock seconds (the same live-throughput
    measurement scripts/benchmark_rehab24.py's part_e_fps uses -- a
    real decode+inference speed, deliberately not a cached figure);
    video_fps is the clip's own header frame rate, the one tempo must be
    computed with.
    """
    # Imported here so the pure functions above (and their tests) don't
    # need the MediaPipe model loaded.
    from src import pose_estimation
    from src.pipeline import Session, build_smoother

    pose_estimation.reset_tracking()  # fresh tracking state per video (see pose_estimation.reset_tracking)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps_meta = cap.get(cv2.CAP_PROP_FPS) or 30.0
    required_roles = rules_module.required_joint_roles(exercise)
    session = Session(exercise)
    session.start()
    smoother = build_smoother()
    detected_reps = []
    frame_idx = 0
    n_frames = 0
    start_t = time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = frame_idx / fps_meta
        frame_idx += 1
        landmarks = pose_estimation.get_pose_landmarks(frame)
        event, payload, _visible, _failed = session.process_frame(landmarks, smoother, t, required_roles)
        if event == "rep_complete":
            detected_reps.append({
                "angle_deg": payload["angle_deg"], "elbow_angle_deg": payload["elbow_angle_deg"],
                "trunk_lean_deg": payload["trunk_lean_deg"], "valid_fraction": payload["valid_fraction"],
            })
        n_frames += 1
    held = session.stop()  # a rep src.pipeline.HalfRepMerger was still holding at the clip's end
    if held is not None:
        detected_reps.append({
            "angle_deg": held["angle_deg"], "elbow_angle_deg": held["elbow_angle_deg"],
            "trunk_lean_deg": held["trunk_lean_deg"], "valid_fraction": held["valid_fraction"],
        })
    elapsed = time.perf_counter() - start_t
    cap.release()
    fps_measured = n_frames / elapsed if elapsed > 0 else float("nan")
    return detected_reps, fps_measured, fps_meta


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate the rules scorer on our own recorded clips.")
    parser.add_argument("--exercise", choices=EXERCISES, default=DEFAULT_EXERCISE)
    parser.add_argument("--subject", default=None,
                        help="Only this subject's rows (required if the manifest has several subjects).")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    exercise = args.exercise
    demo_config_path = rules_module.CONFIG_DIR / f"{exercise}.json"
    commit, dirty = git_provenance()
    from src import pose_estimation
    landmark_space = pose_estimation.load_config().get("landmark_space", "world")
    today = date.today().isoformat()
    man_hash = manifest_hash(args.manifest)
    print(f"Provenance: commit={commit}  dirty={dirty}  landmark_space={landmark_space}  "
          f"pose_model={pose_estimation.MODEL_VARIANT}  manifest_hash={man_hash}  date={today}  exercise={exercise}  subject={args.subject}")

    all_rows = read_manifest(args.manifest)
    if not all_rows:
        print(f"No manifest found at {args.manifest} -- nothing to evaluate.")
        return
    try:
        rows = select_rows(all_rows, exercise, args.subject)
    except ValueError as exc:
        print(str(exc))
        return
    if not rows:
        print(f"No {exercise} rows{f' for subject {args.subject}' if args.subject else ''} in "
              f"{args.manifest} -- nothing to evaluate.")
        return

    # Recording-quality check results from the record mode (src.clip_qc), if any.
    from src import clip_qc
    for r in rows:
        qc = clip_qc.load_result(r["clip"])
        if qc is None:
            print(f"  note: no quality check result for {r['clip']}")
        elif qc["verdict"] == clip_qc.VERDICT_RERECORD:
            print(f"  WARNING: {r['clip']} failed its quality check (re-record): {'; '.join(qc['problems'])}")

    reference_rows = [r for r in rows if r["role"] == "reference"]
    calibration_rows = [r for r in rows if r["role"] == "calibration"]
    eval_rows = [r for r in rows if r["role"] == "eval"]
    if not reference_rows:
        print("No role=reference clip in the manifest -- cannot build a Reference. Nothing to evaluate.")
        return

    demo_config = json.loads(demo_config_path.read_text())
    elbow_target = rules_module.elbow_target_for(demo_config)

    print(f"\n[1/3] Building reference from {reference_rows[0]['clip']}...")
    ref_detected, _fps, ref_video_fps = process_clip_reps(Path(reference_rows[0]["clip"]), exercise)
    if len(ref_detected) < N_REFERENCE_REPS:
        print(f"Only {len(ref_detected)} reps detected in the reference clip -- need >= {N_REFERENCE_REPS}. Aborting.")
        return
    reference_reps = ref_detected[:N_REFERENCE_REPS]
    reference = rules_module.build_reference("own_clips", exercise, reference_reps, ref_video_fps,
                                             elbow_target_deg=elbow_target)
    print(f"  Reference medians (video fps {ref_video_fps:.2f}): {reference['medians']}")

    print(f"\n[2/3] Deriving tolerances from {len(calibration_rows)} calibration clip(s)...")
    tolerances_parts = []
    for row in calibration_rows:
        detected, _fps, video_fps = process_clip_reps(Path(row["clip"]), exercise)
        tolerances_parts.append((detected, video_fps))
    # derive_tolerances() takes one fps for all pooled reps. Clips from
    # one sitting share a camera and so a frame rate; warn if not.
    calibration_reps = [rep for detected, _ in tolerances_parts for rep in detected]
    calib_fps_values = sorted({round(f, 3) for _, f in tolerances_parts})
    if len(calib_fps_values) > 1:
        print(f"  WARNING: calibration clips have different frame rates {calib_fps_values}; "
              "tempo tolerances use the first.")
    calib_fps = tolerances_parts[0][1] if tolerances_parts else ref_video_fps
    tolerances = derive_tolerances(calibration_reps, calib_fps, reference["medians"], exercise, elbow_target)
    print(f"  n calibration reps: {tolerances['n']}  tolerances: {tolerances}")
    if tolerances["n"] < MIN_N_WARNING:
        print(f"  WARNING: n={tolerances['n']} < {MIN_N_WARNING} -- these tolerances are derived from very few reps.")
    if tolerances["n"] == 0:
        print("  No calibration reps -- cannot build the reference_relative config. Aborting.")
        return

    reference_config = reference_relative_config(demo_config, tolerances, exercise, today, commit)

    print(f"\n[3/3] Evaluating {len(eval_rows)} eval clip(s) against both configs...")
    csv_rows = []
    per_clip_summary = []
    demo_by_intended, reference_by_intended = {}, {}
    fps_measurements = []
    for row in eval_rows:
        video_path = Path(row["clip"])
        detected_reps, fps_measured, video_fps = process_clip_reps(video_path, exercise)
        fps_measurements.append(fps_measured)
        expected_reps = int(row["expected_reps"])
        rc = rep_count_metrics(len(detected_reps), expected_reps)
        per_clip_summary.append({"clip": row["clip"], "intended": row["intended"], **rc})
        print(f"  {row['clip']} (intended={row['intended']}): detected={rc['detected']} "
              f"expected={rc['expected']} exact_match={rc['exact_match']} "
              f"video_fps={video_fps:.2f} processing_fps={fps_measured:.1f}")

        for rep_idx, rep in enumerate(detected_reps, 1):
            demo_result = rules_module.score_rep(rep, demo_config, video_fps)
            reference_result = rules_module.score_rep(rep, reference_config, video_fps, reference=reference)
            demo_by_intended.setdefault(row["intended"], []).append(demo_result)
            reference_by_intended.setdefault(row["intended"], []).append(reference_result)
            csv_rows.append({
                "clip": row["clip"], "intended": row["intended"], "rep_index": rep_idx,
                "demo_status": demo_result["status"], "demo_failed_rules": ";".join(demo_result["failed_rules"]),
                "reference_status": reference_result["status"],
                "reference_failed_rules": ";".join(reference_result["failed_rules"]),
            })

    avg_fps = float(np.mean(fps_measurements)) if fps_measurements else float("nan")

    def mode_report(by_intended: dict) -> list[str]:
        lines = []
        correct = by_intended.get("correct", [])
        k_ff, n_ff = false_fail_rate(correct)
        lines.append(f"- false-fail rate (correct reps): {rate_with_ci(k_ff, n_ff)}")
        wrong = wrong_rules_on_correct(correct)
        lines.append(f"- which rules fire wrongly on correct reps: {dict(wrong)}")
        fault_rates = fault_detection_rates(by_intended, exercise)
        for fault, r in fault_rates.items():
            lines.append(f"- {fault} (expected rule: {r['rule_id']}): any-rule={rate_with_ci(*r['any'])}  "
                          f"expected-rule={rate_with_ci(*r['expected_rule'])}")
        all_results = [r for reps in by_intended.values() for r in reps]
        k_ins, n_ins = insufficient_data_rate(all_results)
        lines.append(f"- insufficient_data rate (all eval reps): {rate_with_ci(k_ins, n_ins)}")
        return lines

    tol_summary = ", ".join(f"{k}={tolerances[k]:.3g} (raw p95 {tolerances['raw_p95'][k]:.3g})"
                            for k in TOLERANCE_FEATURES[exercise].values())
    lines = [
        f"# Own-clips evaluation: {exercise}\n",
        f"_commit: `{commit}` (working tree {'dirty' if dirty else 'clean'})_\n",
        f"_landmark_space: `{landmark_space}`  pose_model: `{pose_estimation.MODEL_VARIANT}`  "
        f"subject: `{args.subject or 'all'}`_\n",
        f"_configs: demo=`{demo_config_path}`  reference_relative=derived in this run_\n",
        f"_manifest_hash: `{man_hash}`  date: {today}_\n",
        f"\nDerived tolerances (n={tolerances['n']} calibration reps): {tol_summary}\n",
        "\n## Per-clip rep count\n",
        "| clip | intended | detected | expected | exact_match | within +/-1 | signed_error |",
        "|---|---|---|---|---|---|---|",
    ]
    for s in per_clip_summary:
        lines.append(f"| {s['clip']} | {s['intended']} | {s['detected']} | {s['expected']} | "
                      f"{s['exact_match']} | {s['within_1']} | {s['signed_error']:+d} |")

    lines.append(f"\n## Average processing FPS across eval clips: {avg_fps:.1f}\n")

    lines.append("\n## Demo config (absolute)\n")
    lines.extend(mode_report(demo_by_intended))
    lines.append("\n## Reference_relative config (derived from calibration clips)\n")
    lines.extend(mode_report(reference_by_intended))

    stem = f"own_clips_eval_{exercise}" + (f"_{args.subject}" if args.subject else "")
    RESULTS_DIR.mkdir(exist_ok=True)
    md_path = RESULTS_DIR / f"{stem}.md"
    md_path.write_text("\n".join(lines))
    csv_path = RESULTS_DIR / f"{stem}.csv"
    if csv_rows:
        with csv_path.open("w", newline="") as f:
            f.write(f"# commit: {commit}\n# dirty: {dirty}\n# landmark_space: {landmark_space}\n"
                     f"# exercise: {exercise}\n# subject: {args.subject or 'all'}\n"
                     f"# demo_config: {demo_config_path}\n# reference_config: derived_in_this_run\n"
                     f"# manifest_hash: {man_hash}\n# date: {today}\n")
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)
    print(f"\nWrote {md_path}" + (f" and {csv_path}" if csv_rows else ""))


if __name__ == "__main__":
    main()
