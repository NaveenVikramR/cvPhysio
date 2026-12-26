"""Chooses the browser version's rest-angle setting on the calibration clips.

The second phone test (2026-12-26) showed two faults: a raised arm was accepted
as the rest position, and the `running` baseline drifted during slow raises.
`max_rest_deg` fixes the first. For the second, `stable` and `fixed` both
repaired the phone traces, so the rule, set before running this, is: lower
total count error on the calibration recordings, then fewer discards.
`running` is shown for reference. Evaluation subjects are not used.

    python -m scripts.web_detector_check
"""

import json

import pandas as pd

from scripts.tune_rep_detector import load_recordings
from src import rules
from src.pipeline import Session
from scripts import landmark_cache

MAX_REST_DEG = 45.0  # about halfway between rest (about 20) and the lowest accepted peak (75)


def count(rec: dict, detector: dict) -> tuple[int, int]:
    cache, (start, end) = rec["cache"], rec["span"]
    session = Session("shoulder_abduction", side="auto", detector=detector)
    session.start()
    roles, done, discarded = rules.required_joint_roles(), 0, 0
    for f in range(start, min(end, cache["frame_count"] - 1) + 1):
        event, *_ = session.process_frame(landmark_cache.landmarks_at(cache, f, "world"), None, f / cache["fps"], roles)
        done += event == "rep_complete"
        discarded += event == "rep_discarded"
    return done, discarded


def main() -> None:
    split = json.load(open("data/rehab24_subject_split.json"))
    recordings = load_recordings(pd.read_csv("data/rehab24_manifest.csv"), set(split["calibration_subjects"]))
    rows = []
    for rec in recordings:
        for baseline in ("running", "stable", "fixed"):
            for gate in (None, MAX_REST_DEG):
                done, discarded = count(rec, {"baseline": baseline, "max_rest_deg": gate})
                rows.append({"recording": rec["id"], "view": rec["view"], "labelled": rec["annotated"],
                             "setting": f"{baseline}/{gate}", "counted": done, "discarded": discarded,
                             "error": abs(done - rec["annotated"])})
    table = pd.DataFrame(rows)
    print(table.pivot(index=["view", "recording", "labelled"], columns="setting", values="counted").to_string())
    for name, part in (("all", table), ("front only", table[table["view"] == "front"])):
        print(f"\n{name}\n", part.groupby("setting").agg(
            total_error=("error", "sum"), discarded=("discarded", "sum"),
            exact=("error", lambda e: int((e == 0).sum())), recordings=("error", "size")).to_string())


if __name__ == "__main__":
    main()
