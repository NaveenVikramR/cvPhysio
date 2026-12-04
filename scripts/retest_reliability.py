"""Test-retest repeatability of the abduction features: the same subject's
CORRECT reps in two recording sessions (manifest subjects `demo`, 1 Dec,
and `demo2`, 2 Dec).

    python scripts/retest_reliability.py

(Named retest_reliability, not test_retest, so pytest doesn't collect it.)

Reps come from the same live pipeline evaluate_own_clips.py uses
(process_clip_reps: Session + RepDetector, confidence gate, tracking reset
per clip); features from src.rules.rep_summary_features -- exactly what
the scorer checks. Per feature: each session's mean and SD, the
between-session shift of means, the pooled within-session SD, the shift
in units of that SD, the minimal detectable change
MDC95 = 1.96 * sqrt(2) * SD_within, and the reference_relative tolerance
the live config allows, for comparison.

Writes results/retest_reliability_shoulder_abduction.md with the usual
provenance line (commit, clean/dirty, pose model). One subject only: this
is measurement repeatability for that person across two days, not a
population reliability estimate.
"""

import csv
import math
import statistics
import subprocess
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

EXERCISE = "shoulder_abduction"
SESSIONS = ("demo", "demo2")
MANIFEST = Path("data/own_manifest.csv")
REPORT = Path("results") / f"retest_reliability_{EXERCISE}.md"
FEATURES = [("peak_angle", "deg", "tol_peak_deg"), ("elbow_min", "deg", "tol_elbow_deg"),
            ("trunk_max", "deg", "tol_trunk_deg"), ("tempo_s", "s", "tol_tempo_frac")]


def git_provenance() -> tuple[str, bool]:
    """(commit_hash, is_dirty), as in the other results-producing scripts."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                check=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True,
                                check=True).stdout
        return commit, bool(status.strip())
    except Exception:
        return "unknown", True


def retest_stats(a: list[float], b: list[float]) -> dict:
    """Session means/SDs, shift of means (b - a), pooled within-session SD,
    shift / SD and MDC95 = 1.96 * sqrt(2) * SD_within."""
    if len(a) < 2 or len(b) < 2:
        raise ValueError("need at least 2 reps per session")
    ma, mb = statistics.fmean(a), statistics.fmean(b)
    sa, sb = statistics.stdev(a), statistics.stdev(b)
    sw = math.sqrt(((len(a) - 1) * sa ** 2 + (len(b) - 1) * sb ** 2) / (len(a) + len(b) - 2))
    return {"mean_a": ma, "sd_a": sa, "mean_b": mb, "sd_b": sb, "shift": mb - ma, "sd_within": sw,
            "shift_sd": (mb - ma) / sw if sw else float("nan"), "mdc95": 1.96 * math.sqrt(2) * sw}


def correct_clips(manifest: Path = MANIFEST) -> list[dict]:
    with manifest.open(newline="") as f:
        return [r for r in csv.DictReader(f)
                if r["exercise"] == EXERCISE and r["subject"] in SESSIONS and r["intended"] == "correct"]


def main() -> int:
    from evaluate_own_clips import process_clip_reps  # noqa: E402  (scripts/ on the path below)
    from src import pose_estimation, rules

    commit, dirty = git_provenance()
    head = (f"commit {commit[:7]} ({'dirty' if dirty else 'clean'})  pose_model={pose_estimation.MODEL_VARIANT}  "
            f"date={date.today().isoformat()}")
    print(head)
    config = rules.load_config(EXERCISE)
    feats = {s: [] for s in SESSIONS}
    clip_lines = []
    for r in correct_clips():
        clip = Path(r["clip"])
        if not clip.exists():
            clip_lines.append(f"| {r['subject']} | {clip.name} | missing | {r['expected_reps']} |")
            continue
        reps, _fps_proc, video_fps = process_clip_reps(clip, EXERCISE)
        clip_lines.append(f"| {r['subject']} | {clip.name} | {len(reps)} | {r['expected_reps']} |")
        print(f"  {r['subject']:6s} {clip.name:36s} {len(reps):2d} reps (expected {r['expected_reps']})")
        feats[r["subject"]] += [rules.rep_summary_features(rep, video_fps) for rep in reps]

    n = {s: len(feats[s]) for s in SESSIONS}
    table = ["| feature | demo mean (SD) | demo2 mean (SD) | shift | within-session SD | shift / SD | MDC95 "
             "| live tolerance |", "|---|---|---|---|---|---|---|---|"]
    for key, unit, tol_key in FEATURES:
        a = [f[key] for f in feats["demo"]]
        b = [f[key] for f in feats["demo2"]]
        s = retest_stats(a, b)
        tol = config[tol_key]["value"]
        tol_txt = (f"{tol:g} x ref ({tol * statistics.fmean(a + b):.2f} {unit})" if tol_key == "tol_tempo_frac"
                   else f"{tol:g} {unit}")
        table.append(f"| {key} ({unit}) | {s['mean_a']:.2f} ({s['sd_a']:.2f}) | {s['mean_b']:.2f} ({s['sd_b']:.2f}) "
                     f"| {s['shift']:+.2f} | {s['sd_within']:.2f} | {s['shift_sd']:+.2f} | {s['mdc95']:.2f} "
                     f"| {tol_txt} |")
    print(f"\ncorrect reps: demo n={n['demo']}, demo2 n={n['demo2']}\n")
    print("\n".join(table))

    lines = [f"# Test-retest repeatability: {EXERCISE}", "",
             f"_commit: `{commit}` (working tree {'dirty' if dirty else 'clean'})_", "",
             f"_pose_model: `{pose_estimation.MODEL_VARIANT}`  date: {date.today().isoformat()}  "
             "produced by scripts/retest_reliability.py_", "",
             "One subject, correct reps only, two recording sessions (`demo`, `demo2`). Measurement "
             "repeatability for this person across days, not a population reliability estimate.", "",
             "## Clips", "", "| session | clip | reps detected | expected |", "|---|---|---|---|", *clip_lines, "",
             f"## Features (demo n={n['demo']}, demo2 n={n['demo2']} reps)", "", *table, "",
             "MDC95 = 1.96 x sqrt(2) x within-session SD: the smallest between-session change that exceeds "
             "measurement noise with 95% confidence.", ""]
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote {REPORT}")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.exit(main())
