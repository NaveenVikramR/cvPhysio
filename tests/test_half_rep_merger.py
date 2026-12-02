"""src.pipeline.HalfRepMerger / merge_rep_payloads / rep_side and the
Session wiring (config "merge_half_reps", stop() returning a held rep)."""

import json

import pytest

from src import pipeline, rules
from src.pipeline import HalfRepMerger, Session, merge_rep_payloads, rep_side

BASE = 100.0


def payload(angles, vf=1.0):
    return {"angle_deg": list(angles), "side": ["RIGHT"] * len(angles),
            "elbow_angle_deg": [90.0] * len(angles), "trunk_lean_deg": [1.0] * len(angles),
            "valid_fraction": vf}


UP = payload([110, 140, 160, 140, 110])     # "+" half
DOWN = payload([90, 60, 40, 60, 90])        # "-" half


def feed(merger, frames):
    """frames: list of (state, event, payload). Returns the non-"none" outputs."""
    out = []
    for state, event, pl in frames:
        ev, p = merger.update(state, event, pl, BASE)
        if ev != "none":
            out.append((ev, p))
    return out


def test_rep_side():
    assert rep_side([110, 160, 110], BASE) == "+"
    assert rep_side([90, 40, 90], BASE) == "-"
    assert rep_side([50, 150], BASE) == "+"  # tie


def test_merge_rep_payloads_concatenates_and_recombines_valid_fraction():
    m = merge_rep_payloads(payload([1, 2], vf=1.0), payload([3, 4, 5, 6], vf=0.5))
    assert m["angle_deg"] == [1, 2, 3, 4, 5, 6]
    assert len(m["elbow_angle_deg"]) == len(m["trunk_lean_deg"]) == len(m["side"]) == 6
    assert m["valid_fraction"] == pytest.approx(6 / (2 + 8))
    assert m["merged_halves"] == 2


def test_opposite_halves_close_together_merge_into_one_rep():
    merger = HalfRepMerger(gap_frames=8)
    out = feed(merger, [
        ("RESTING", "rep_complete", UP),
        ("RESTING", "none", None), ("RESTING", "none", None),  # 2 rest frames
        ("MOVING", "none", None), ("MOVING", "none", None),
        ("RESTING", "rep_complete", DOWN),
    ])
    assert len(out) == 1
    assert out[0][1]["angle_deg"] == UP["angle_deg"] + DOWN["angle_deg"]
    assert merger.held is None


def test_same_side_reps_are_not_merged():
    merger = HalfRepMerger(gap_frames=8)
    out = feed(merger, [
        ("RESTING", "rep_complete", UP),
        ("MOVING", "none", None),
        ("RESTING", "rep_complete", payload([120, 150, 120])),
    ])
    assert [p["angle_deg"] for _, p in out] == [UP["angle_deg"]]  # first emitted, second held
    assert merger.held["angle_deg"] == [120, 150, 120]


def test_opposite_half_that_starts_too_late_is_not_merged():
    merger = HalfRepMerger(gap_frames=3)
    frames = [("RESTING", "rep_complete", UP)] + [("RESTING", "none", None)] * 3 + [
        ("MOVING", "none", None), ("RESTING", "rep_complete", DOWN)]
    out = feed(merger, frames)
    # 3 rest frames == gap_frames: still mergeable
    assert len(out) == 1 and out[0][1].get("merged_halves") == 2

    merger = HalfRepMerger(gap_frames=3)
    frames = [("RESTING", "rep_complete", UP)] + [("RESTING", "none", None)] * 4
    out = feed(merger, frames)
    # 4th rest frame: the wait is over, the lone rep is emitted
    assert [p["angle_deg"] for _, p in out] == [UP["angle_deg"]]
    assert merger.held is None


def test_discarded_blip_does_not_end_the_wait_or_leak():
    merger = HalfRepMerger(gap_frames=8)
    discard = {"reason_code": "too_short", "message": "x"}
    out = feed(merger, [
        ("RESTING", "rep_complete", UP),
        ("MOVING", "none", None),
        ("RESTING", "rep_discarded", discard),
        ("MOVING", "none", None),
        ("RESTING", "rep_complete", DOWN),
    ])
    assert out[0] == ("rep_discarded", discard)
    assert out[1][1]["merged_halves"] == 2


def test_events_pass_through_when_nothing_is_held():
    merger = HalfRepMerger()
    discard = {"reason_code": "lost_tracking", "message": "x"}
    assert merger.update("RESTING", "rep_discarded", discard, BASE) == ("rep_discarded", discard)
    assert merger.update("MOVING", "none", None, BASE) == ("none", None)


def test_session_reads_merge_half_reps_from_config():
    assert Session("shoulder_rotation").merge_half_reps is True
    assert Session("shoulder_abduction").merge_half_reps is False
    assert Session("shoulder_abduction", merge_half_reps=True).merge_half_reps is True


def test_session_without_config_key_defaults_off(monkeypatch):
    real = rules.load_config("shoulder_rotation")
    real.pop("merge_half_reps")
    monkeypatch.setattr(pipeline.rules_module, "load_config", lambda ex: real)
    assert Session("shoulder_rotation").merge_half_reps is False


def test_session_stop_returns_held_rep_once():
    session = Session("shoulder_rotation", merge_half_reps=True)
    session.start()
    session.merger.update("RESTING", "rep_complete", UP, BASE)
    assert session.stop() is UP
    assert session.stop() is None
    unmerged = Session("shoulder_abduction")
    unmerged.start()
    assert unmerged.stop() is None


def test_rotation_config_value_is_boolean():
    with open("config/exercises/shoulder_rotation.json") as fh:
        assert json.load(fh)["merge_half_reps"]["value"] is True
