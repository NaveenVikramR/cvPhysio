"""Skeleton overlay (display only) and the per-rule pass-rate breakdown."""

import numpy as np

from src import rules
from src.pipeline import Session
from src.tracking import RepRecord, SessionTracker, rule_pass_rates
from ui.overlay import GREEN, GREY, RED, TEAL, draw_pose_overlay, rule_colours


def _pose(vis=0.99):
    """33 image-space landmarks: a person facing the camera, right arm raised to the side."""
    lm = [(0.5, 0.5, 0.0, vis)] * 33
    pts = {11: (0.6, 0.35), 12: (0.4, 0.35), 13: (0.75, 0.33), 14: (0.32, 0.5), 15: (0.9, 0.32), 16: (0.3, 0.62),
           23: (0.57, 0.65), 24: (0.43, 0.65)}
    lm = list(lm)
    for i, (x, y) in pts.items():
        lm[i] = (x, y, 0.0, vis)
    return lm


def test_overlay_draws_without_touching_the_input_frame():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    out = draw_pose_overlay(frame, _pose(), "shoulder_abduction",
                            {"angle_deg": 88.0, "elbow_deg": 170.0, "trunk_deg": 4.0, "visible": True},
                            {"peak_angle": GREEN, "elbow_straight": RED, "trunk_lean": TEAL})
    assert out.shape == frame.shape and out.any()
    assert not frame.any()  # the frame scored/recorded is never drawn on


def test_overlay_handles_no_person_and_mirror():
    frame = np.full((240, 320, 3), 50, dtype=np.uint8)
    frame[:, :10] = 200
    assert (draw_pose_overlay(frame, None, "shoulder_abduction", None, {}) == frame).all()
    mirrored = draw_pose_overlay(frame, None, "shoulder_abduction", None, {}, mirror=True)
    assert mirrored[:, -1].mean() == 200 and mirrored[:, 0].mean() == 50


def test_rule_colours_follow_last_rep():
    last = {"rules": {"peak_angle": {"passed": True}, "tempo": {"passed": False}}}
    c = rule_colours(["peak_angle", "tempo", "trunk_lean", "elbow_bent"], last, {"elbow_bent"})
    assert c == {"peak_angle": GREEN, "tempo": RED, "trunk_lean": TEAL, "elbow_bent": GREY}
    assert rule_colours(["peak_angle"], None, set()) == {"peak_angle": TEAL}


def test_pipeline_exposes_latest_reading_for_display():
    session = Session("shoulder_abduction")
    session.start()
    world = [(0.0, 0.0, 0.0, 0.99)] * 33
    session.process_frame(world)
    assert set(session.parallel["last"]) == {"visible", "angle_deg", "side", "elbow_deg", "trunk_deg"}


def test_rule_pass_rates_and_summary():
    tracker = SessionTracker("p01", "shoulder_abduction", checked_rules=["peak_angle", "elbow_straight", "tempo"])
    for fr in ("", "", "tempo", "peak_angle;tempo"):
        tracker.add_rep(RepRecord("shoulder_abduction", "RIGHT", 90.0, "fail" if fr else "pass", None, failed_rules=fr))
    tracker.add_rep(RepRecord("shoulder_abduction", "RIGHT", 90.0, "insufficient_data", None))
    s = tracker.summary()
    assert s["rule_pass_pct"] == {"peak_angle": 75.0, "elbow_straight": 100.0, "tempo": 50.0}
    assert s["accuracy_pct"] == 50.0  # good form needs every rule: never above the weakest rule
    assert rule_pass_rates({"passed_reps": 1}) == {}  # old logs: no per-rule data
    assert rule_pass_rates({"passed_reps": 0, "failed_reps": 0, "failed_rule_counts": {}}, ["tempo"]) == {"tempo": None}


def test_validated_rules():
    assert rules.validated_rules("shoulder_abduction", rules.load_config("shoulder_abduction")) == \
        ["peak_angle", "elbow_straight", "trunk_lean", "tempo"]
    assert rules.validated_rules("shoulder_rotation", rules.load_config("shoulder_rotation")) == ["tempo"]
