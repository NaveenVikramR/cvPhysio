"""Does feeding the same camera frame twice change rep counting?

The first phone test processed 44 frames/s from a camera asked for 30, so some
frames may have been processed twice. RepDetector's limits are in frames, not
seconds. This replays cached motion-capture-dataset landmarks (calibration
subjects only) at 30 frames/s, then at a faster loop that repeats the latest
frame, and compares rep counts with the labelled reps.

    python -m scripts.web_frame_rate_check
"""

import json
from collections import Counter

import pandas as pd

from scripts import landmark_cache
from scripts.tune_rep_detector import load_recordings
from src.feature_extraction import load_angle_correction
from src.pipeline import Session
from src.rules import required_joint_roles

LOOP_RATES = (30.0, 44.2, 60.0)


def replay(cache: dict, start: int, end: int, loop_fps: float) -> tuple[int, Counter]:
    session = Session("shoulder_abduction", side="auto", correction=load_angle_correction())
    session.start()
    roles = required_joint_roles()
    reps, discards = 0, Counter()
    for tick in range(int((end - start) / cache["fps"] * loop_fps)):
        t = tick / loop_fps
        frame = start + int(t * cache["fps"] + 1e-6)
        event, payload, *_ = session.process_frame(
            landmark_cache.landmarks_at(cache, frame, "world"), None, t, roles)
        reps += event == "rep_complete"
        if event == "rep_discarded":
            discards[str(payload["reason_code"])] += 1
    return reps, discards


def main() -> None:
    manifest = pd.read_csv("data/rehab24_manifest.csv")
    split = json.load(open("data/rehab24_subject_split.json"))
    rows = []
    for rec in load_recordings(manifest, set(split["calibration_subjects"])):
        start, end = rec["span"]
        end = min(end, rec["cache"]["frame_count"] - 1)
        for loop_fps in LOOP_RATES:
            reps, discards = replay(rec["cache"], start, end, loop_fps)
            rows.append({"view": rec["view"], "recording": rec["id"], "labelled": rec["annotated"], "loop_fps": loop_fps,
                         "counted": reps, "discarded": sum(discards.values()), "reasons": dict(discards)})
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table["error"] = (table["counted"] - table["labelled"]).abs()
    print(table.groupby("loop_fps").agg(total_count_error=("error", "sum"), counted=("counted", "sum"),
                                        labelled=("labelled", "sum"), discarded=("discarded", "sum"),
                                        exact=("error", lambda e: int((e == 0).sum()))))


if __name__ == "__main__":
    main()
