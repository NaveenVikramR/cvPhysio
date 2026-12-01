"""src.rules.TOLERANCE_FLOORS and the derivation scripts that apply them."""

import json

import scripts.derive_reference_tolerances as drt
from scripts.evaluate_own_clips import derive_tolerances
from src.rules import TOLERANCE_FLOORS, apply_tolerance_floor


def test_floor_raises_tiny_tolerance_and_keeps_larger_one():
    assert apply_tolerance_floor("tol_elbow_deg", 0.4) == TOLERANCE_FLOORS["tol_elbow_deg"]
    assert apply_tolerance_floor("tol_peak_deg", 33.7) == 33.7
    assert apply_tolerance_floor("tol_trunk_deg", None) is None


def test_tolerance_entry_records_raw_p95_and_floor():
    entry = drt.tolerance_entry("tol_elbow_deg", 0.4, "p95 of x")
    assert entry["value"] == TOLERANCE_FLOORS["tol_elbow_deg"]
    assert entry["derived_p95"] == 0.4
    assert entry["status"] == "derived_floored"
    unfloored = drt.tolerance_entry("tol_peak_deg", 33.7, "p95 of y")
    assert unfloored["status"] == "derived" and unfloored["value"] == 33.7


def test_floors_only_rewrites_existing_config_idempotently(tmp_path):
    path = tmp_path / "ref.json"
    path.write_text(json.dumps({
        "tol_peak_deg": {"value": 33.7, "comment": "a"}, "tol_elbow_deg": {"value": 0.4, "comment": "b"},
        "tol_trunk_deg": {"value": 3.9, "comment": "c"}, "tol_tempo_frac": {"value": 0.281, "comment": "d"},
    }))
    first = drt.apply_floors_to_existing(path)
    second = drt.apply_floors_to_existing(path)  # second pass must not treat the floored value as the p95
    for config in (first, second):
        assert config["tol_elbow_deg"]["derived_p95"] == 0.4
        assert config["tol_elbow_deg"]["value"] == TOLERANCE_FLOORS["tol_elbow_deg"]
        assert config["tol_elbow_deg"]["comment"].startswith("b")
    assert second["tol_elbow_deg"]["comment"].count("raised to the floor") == 1


def test_own_clips_derive_tolerances_applies_floors_and_keeps_raw():
    rep = {"angle_deg": [10.0, 90.0, 10.0], "elbow_angle_deg": [170.0] * 3, "trunk_lean_deg": [5.0] * 3}
    medians = {"peak_angle": 90.0, "elbow_min": 170.0, "trunk_max": 5.0, "tempo_s": 0.1}
    result = derive_tolerances([rep, rep], fps=30.0, reference_medians=medians)
    assert result["raw_p95"]["tol_elbow_deg"] == 0.0
    assert result["tol_elbow_deg"] == TOLERANCE_FLOORS["tol_elbow_deg"]
