"""Support code for the multipage UI: patient profiles, session history
with per-rule fault counts, verdict-card text, and the experimental-rule
verdict."""

import json

import pytest

from src import rules
from src.feedback import rule_detail, rule_label
from src.tracking import (RepRecord, SessionTracker, list_patients, load_history, load_patient,
                          load_session_reps, patient_id_from, save_patient)


def test_patient_id_validation():
    assert patient_id_from("  Jane Doe ") == "jane_doe"
    for bad in ("", "../x", "a" * 40, "-x", "x/y"):
        with pytest.raises(ValueError):
            patient_id_from(bad)


def test_patient_round_trip_and_log_only_ids(tmp_path):
    pdir, logs = tmp_path / "patients", tmp_path / "logs"
    save_patient({"id": "p01", "name": "Asha"}, pdir)
    assert load_patient("p01", pdir)["name"] == "Asha"
    assert load_patient("nobody", pdir) is None
    tracker = SessionTracker(user_id="legacy", exercise="shoulder_abduction")
    tracker.save(logs)
    ids = [p["id"] for p in list_patients(pdir, logs)]
    assert ids == ["p01", "legacy"] or sorted(ids) == ["legacy", "p01"]


def test_failed_rules_logged_and_counted(tmp_path):
    tracker = SessionTracker(user_id="p01", exercise="shoulder_abduction",
                             scoring_mode="reference_relative", reference_name="p01_shoulder_abduction")
    tracker.add_rep(RepRecord("shoulder_abduction", "RIGHT", 120.0, "pass", None))
    tracker.add_rep(RepRecord("shoulder_abduction", "RIGHT", 80.0, "fail", None, failed_rules="peak_angle;tempo"))
    tracker.add_rep(RepRecord("shoulder_abduction", "RIGHT", 82.0, "fail", None, failed_rules="peak_angle"))
    summary = tracker.summary()
    assert summary["failed_rule_counts"] == {"peak_angle": 2, "tempo": 1}
    assert summary["scoring_mode"] == "reference_relative"
    tracker.save(tmp_path)
    history = load_history("p01", tmp_path)
    assert len(history) == 1 and history[0]["passed_reps"] == 1
    reps = load_session_reps(history[0]["log_file"])
    assert [r["failed_rules"] for r in reps] == ["", "peak_angle;tempo", "peak_angle"]


def test_history_reads_old_logs_without_new_fields(tmp_path):
    """Logs written before this change: no started_at, no failed_rules column."""
    stem = tmp_path / "demo_shoulder_abduction_20261201T102629Z"
    stem.with_suffix(".summary.json").write_text(json.dumps({"user_id": "demo", "exercise": "shoulder_abduction",
                                                             "total_reps": 1}))
    stem.with_suffix(".csv").write_text("exercise,side,angle_deg,status,confidence,timestamp\n"
                                        "shoulder_abduction,RIGHT,90,pass,,2026-12-01T10:26:29\n")
    (tmp_path / "demo_2_shoulder_abduction_20261201T110000Z.summary.json").write_text(
        json.dumps({"user_id": "demo_2", "exercise": "shoulder_abduction"}))
    history = load_history("demo", tmp_path)
    assert len(history) == 1  # demo_2's file matched the glob but is not demo's
    assert history[0]["started_at"].startswith("2026-12-01T10:26:29")
    assert load_session_reps(history[0]["log_file"])[0]["failed_rules"] == ""


def test_rule_text():
    assert rule_label("peak_angle") == "Arm height"
    assert rule_detail("peak_angle", {"measured": 85.2, "allowed": [100.0, float("inf")]}) == "85° (needs at least 100°)"
    assert rule_detail("trunk_lean", {"measured": 18.0, "allowed": [float("-inf"), 15.0]}) == "18° (needs at most 15°)"
    assert rule_detail("tempo", {"measured": 0.8, "allowed": [1.0, 6.0]}) == "0.8 s (needs 1.0 s–6.0 s)"


def test_reliable_verdict_ignores_experimental_rules():
    rot = rules.load_config("shoulder_rotation")
    assert rules.experimental_rules(rot) == {"rotation_range", "elbow_bent", "trunk_lean"}
    result = {"status": "fail", "failed_rules": ["elbow_bent", "rotation_range"]}
    assert rules.reliable_verdict(result, rot) == {"status": "pass", "failed_rules": [],
                                                   "experimental_failed": ["elbow_bent", "rotation_range"]}
    result = {"status": "fail", "failed_rules": ["tempo", "elbow_bent"]}
    assert rules.reliable_verdict(result, rot)["failed_rules"] == ["tempo"]
    abd = rules.load_config("shoulder_abduction")
    assert rules.reliable_verdict({"status": "fail", "failed_rules": ["trunk_lean"]}, abd)["status"] == "fail"
    assert rules.reliable_verdict({"status": "insufficient_data", "failed_rules": []}, abd)["status"] == "insufficient_data"


def test_abduction_config_supports_reference_relative():
    cfg = dict(rules.load_config("shoulder_abduction"), mode="reference_relative")
    ref = {"name": "r", "exercise": "shoulder_abduction",
           "medians": {"peak_angle": 110.0, "elbow_min": 150.0, "trunk_max": 8.0, "tempo_s": 3.0}}
    rep = {"angle_deg": [20.0] * 30 + [105.0] * 30 + [20.0] * 30, "elbow_angle_deg": [150.0] * 90,
           "trunk_lean_deg": [8.0] * 90, "valid_fraction": 1.0}
    result = rules.score_rep(rep, cfg, 30.0, reference=ref)
    assert result["warning"] is None and result["status"] == "pass"


def test_reference_feature_version():
    """References from before the x/y trunk angle (no feature_version) are flagged stale."""
    ref = rules.build_reference("r", "shoulder_abduction",
                                [{"angle_deg": [10.0, 90.0, 10.0], "elbow_angle_deg": [170.0] * 3,
                                  "trunk_lean_deg": [3.0] * 3}], 30.0)
    assert ref["feature_version"] == rules.REFERENCE_FEATURE_VERSION and rules.reference_is_current(ref)
    old = {k: v for k, v in ref.items() if k != "feature_version"}
    assert not rules.reference_is_current(old)


def test_tempo_floor_matches_rehab24_derivation():
    """The tempo floor is the REHAB24-6 calibration subjects' p95 tempo
    deviation (independent people), not a guess; it must not drift from it,
    and it must not exceed it (the REHAB24-6 derivation would change)."""
    bench = json.loads(open("config/exercises/benchmarks/rehab24_abduction_reference.json").read())
    derived = bench["tol_tempo_frac"]["derived_p95"]
    floor = rules.TOLERANCE_FLOORS["tol_tempo_frac"]
    assert floor <= derived and derived - floor < 0.01
