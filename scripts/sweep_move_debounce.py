"""Sweep src.pipeline.MOVE_DEBOUNCE_FRAMES and report rep counts, from
the landmark cache only (scripts/landmark_cache.py -- never runs
MediaPipe; build the cache first with evaluate_own_clips.py-equivalent
clips via landmark_cache.get_or_build, or benchmark_rehab24.py):

  - own clips (data/own_manifest.csv), both exercises: detected/expected
    per clip, through src.pipeline.Session exactly as the live app;
  - REHAB24-6 front view: benchmark_rehab24.part_a_rep_detection(), the
    same Session-gated, span-restricted count the benchmark reports.

    python scripts/sweep_move_debounce.py --n 1,2,3,5,8,12
"""

import argparse
import contextlib
import csv
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import landmark_cache  # noqa: E402
from src import pipeline, rules as rules_module  # noqa: E402
from src.pose_estimation import load_config  # noqa: E402


def own_clip_count(clip: str, exercise: str, space: str) -> int:
    cache = landmark_cache.get_or_build(Path(clip), rescore_only=True)
    roles = rules_module.required_joint_roles(exercise)
    session = pipeline.Session(exercise)
    session.start()
    n = 0
    for i in range(cache["frame_count"]):
        lm = landmark_cache.landmarks_at(cache, i, space)
        event, _p, _v, _f = session.process_frame(lm, None, i / cache["fps"], roles)
        n += event == "rep_complete"
    return n


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", default="1,2,3,5,8,12")
    parser.add_argument("--manifest", type=Path, default=Path("data/own_manifest.csv"))
    args = parser.parse_args(argv)
    ns = [int(x) for x in args.n.split(",")]
    space = load_config().get("landmark_space", "world")

    import benchmark_rehab24 as bench
    bench.RESCORE_ONLY = True
    r24, _split = bench.load_manifest_and_split()
    front = r24[r24["view"] == "front"][["video_id", "camera"]].drop_duplicates()
    r24_front = r24.merge(front, on=["video_id", "camera"])

    rows = list(csv.DictReader(args.manifest.open()))
    for n in ns:
        pipeline.MOVE_DEBOUNCE_FRAMES = n
        print(f"\nMOVE_DEBOUNCE_FRAMES={n}")
        for exercise in ("shoulder_rotation", "shoulder_abduction"):
            parts = []
            for r in rows:
                if r["exercise"] != exercise:
                    continue
                det = own_clip_count(r["clip"], exercise, space)
                parts.append(f"{r['role'][:3]}/{r['intended']}={det}/{r['expected_reps']}")
            print(f"  {exercise}: " + "  ".join(parts))
        with contextlib.redirect_stdout(io.StringIO()):
            df = bench.part_a_rep_detection(r24_front)
        print(f"  rehab24 front: exact {int(df.exact_match.sum())}/{len(df)}  "
              f"mean signed_error {df.signed_error.mean():+.2f}  "
              + " ".join(f"{v}={d}/{a}" for v, d, a in zip(df.video_id, df.detected_reps, df.annotated_reps)))


if __name__ == "__main__":
    main()
