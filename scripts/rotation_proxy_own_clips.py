"""Measurement only: on our OWN rot_* clips (data/own_manifest.csv),
does the depth-free proxy

    rotation_proxy_deg = asin((wrist_x - elbow_x) / forearm_len_2d)

count reps and separate fault_smallarc from correct reps better than
src.feature_extraction.compute_shoulder_rotation_angle() (which needs
MediaPipe's unreliable monocular depth)? The proxy is the image-plane
angle of the forearm from vertical (scripts/rotation_proxy_experiment.py
introduced the un-asin'd ratio); asin puts it in degrees so the same
RepDetector thresholds (REST_BAND_DEG, MIN_REP_RANGE_DEG) apply.

Signals compared, all from the SAME cached landmarks
(scripts/landmark_cache.py; run once without --rescore-only to build):
  current     compute_shoulder_rotation_angle(), config/pose.json's space
  proxy_px    proxy from normalized landmarks scaled to PIXELS (x*W, y*H)
              -- normalized x/y are divided by different frame sides, so
              unscaled they would distort the 2D forearm length
  proxy_world proxy from world landmarks' x/y (z ignored)

For each signal:
  a) rep count per eval clip when RepDetector is driven by that signal
     (same confidence gate as the live pipeline: check_confidence for
     shoulder_rotation, visibility >= 0.5);
  b) per-rep range (max-min) for correct vs fault_smallarc reps, each
     signal segmented by its OWN RepDetector pass;
  c) a segmentation-free arc: p95-p5 of the signal over each whole clip
     (only gated frames), so a bad rep detector can't hide a good signal.

Changes nothing on disk except printing; wires nothing into the app.
"""

import argparse
import csv
import math
import statistics
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import landmark_cache  # noqa: E402
from src.feature_extraction import check_confidence, compute_shoulder_rotation_angle, select_side  # noqa: E402
from src.pipeline import RepDetector  # noqa: E402
from src.pose_estimation import load_config  # noqa: E402

EXERCISE = "shoulder_rotation"
SIGNALS = ("current", "proxy_px", "proxy_world")


def proxy_deg(elbow_xy, wrist_xy) -> float:
    dx = wrist_xy[0] - elbow_xy[0]
    dy = wrist_xy[1] - elbow_xy[1]
    length = math.hypot(dx, dy)
    if length == 0:
        return float("nan")
    return math.degrees(math.asin(max(-1.0, min(1.0, dx / length))))


def clip_signals(cache: dict, space: str) -> dict[str, list[float | None]]:
    """Per frame: each signal's value, or None if the frame fails the
    live confidence gate (or no pose / NaN)."""
    w, h = cache["width"], cache["height"]
    out = {name: [] for name in SIGNALS}
    for i in range(cache["frame_count"]):
        lm = landmark_cache.landmarks_at(cache, i, space)
        if lm is None:
            for name in SIGNALS:
                out[name].append(None)
            continue
        side = select_side(lm)
        ok, _failed = check_confidence(lm, side, EXERCISE)
        if not ok:
            for name in SIGNALS:
                out[name].append(None)
            continue
        norm = cache["normalized"][i]
        world = cache["world"][i]
        e, wr = side["elbow"], side["wrist"]
        vals = {
            "current": compute_shoulder_rotation_angle(lm),
            "proxy_px": proxy_deg((norm[e][0] * w, norm[e][1] * h), (norm[wr][0] * w, norm[wr][1] * h)),
            "proxy_world": proxy_deg(world[e][:2], world[wr][:2]),
        }
        for name, v in vals.items():
            out[name].append(None if v is None or math.isnan(v) else float(v))
    return out


def segment(series: list[float | None]) -> list[list[float]]:
    detector = RepDetector()
    reps = []
    for v in series:
        event, payload = detector.update(v is not None, v, "RIGHT")
        if event == "rep_complete":
            reps.append(payload["angle_deg"])
    return reps


def summary(values: list[float]) -> str:
    if not values:
        return "n=0"
    arr = np.asarray(values)
    return (f"n={len(arr):2d} min={arr.min():6.1f} median={np.median(arr):6.1f} "
            f"max={arr.max():6.1f}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, default=Path("data/own_manifest.csv"))
    parser.add_argument("--subject", default="demo")
    args = parser.parse_args(argv)

    space = load_config().get("landmark_space", "world")
    rows = [r for r in csv.DictReader(args.manifest.open())
            if r["exercise"] == EXERCISE and r["subject"] == args.subject]
    print(f"landmark_space={space}  subject={args.subject}  clips={len(rows)}")

    per_clip = []
    for r in rows:
        cache = landmark_cache.get_or_build(Path(r["clip"]), rescore_only=True)
        sig = clip_signals(cache, space)
        per_clip.append((r, sig))

    for name in SIGNALS:
        print(f"\n=== {name} ===")
        print("a) rep count (detected/expected) per clip:")
        correct_ranges, smallarc_ranges = [], []
        exact = 0
        n_eval = 0
        for r, sig in per_clip:
            reps = segment(sig[name])
            ranges = [max(x) - min(x) for x in reps]
            if r["role"] == "eval":
                n_eval += 1
                exact += len(reps) == int(r["expected_reps"])
            if r["intended"] == "correct":
                correct_ranges += ranges
            elif r["intended"] == "fault_smallarc":
                smallarc_ranges += ranges
            valid = [v for v in sig[name] if v is not None]
            arc = float(np.percentile(valid, 95) - np.percentile(valid, 5)) if valid else float("nan")
            print(f"   {r['role']:11s} {r['intended']:15s} {len(reps):2d}/{r['expected_reps']:>2s}  "
                  f"rep ranges={[round(x) for x in ranges]}  clip p95-p5 arc={arc:.1f}")
        print(f"   eval clips with exact count: {exact}/{n_eval}")
        print("b) per-rep range:")
        print(f"   correct (all roles): {summary(correct_ranges)}")
        print(f"   fault_smallarc     : {summary(smallarc_ranges)}")
        if correct_ranges and smallarc_ranges:
            overlap = max(smallarc_ranges) >= min(correct_ranges)
            print(f"   separable by a single threshold: {not overlap} "
                  f"(smallarc max {max(smallarc_ranges):.1f} vs correct min {min(correct_ranges):.1f})")


if __name__ == "__main__":
    main()
