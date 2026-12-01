"""Tests for src/rules.py's shoulder_rotation rule set (rotation_range,
elbow_bent, trunk_lean, tempo), absolute and reference_relative, on
synthetic rep arrays."""

import pytest

from src.rules import (
    build_reference,
    load_config,
    required_joint_roles,
    rule_ids_for,
    score_rep,
)

FPS = 30.0


def make_config(mode=None, min_range=40, elbow_target=90, elbow_tol=25, max_trunk=15,
                tempo_min=1.0, tempo_max=6.0, tol_range=15, tol_elbow_dev=10, tol_trunk=5, tol_tempo=0.3):
    v = lambda x: {"value": x, "status": "provisional"}  # noqa: E731
    config = {
        "exercise": "shoulder_rotation",
        "min_rotation_range_deg": v(min_range), "elbow_target_deg": v(elbow_target),
        "elbow_tolerance_deg": v(elbow_tol), "max_trunk_lean_deg": v(max_trunk),
        "tempo_min_s": v(tempo_min), "tempo_max_s": v(tempo_max),
        "cue_cooldown_s": v(8), "min_valid_fraction": v(0.7),
        "tol_range_deg": v(tol_range), "tol_elbow_dev_deg": v(tol_elbow_dev),
        "tol_trunk_deg": v(tol_trunk), "tol_tempo_frac": v(tol_tempo),
        "cues": {"rotation_range": "r", "elbow_bent": "e", "trunk_lean": "t", "tempo": "p",
                 "insufficient_data": "i"},
    }
    if mode:
        config["mode"] = mode
    return config


def make_rep(n_frames=58, low=60.0, high=120.0, elbow=90.0, trunk=5.0, valid_fraction=1.0):
    """Rotation sweep low -> high plateau -> low; n_frames + 2 frames total."""
    angle = [low] + [high] * n_frames + [low]
    return {"angle_deg": angle, "elbow_angle_deg": [elbow] * len(angle),
            "trunk_lean_deg": [trunk] * len(angle), "valid_fraction": valid_fraction}


def test_rotation_rule_set_and_roles():
    assert rule_ids_for("shoulder_rotation") == ["rotation_range", "elbow_bent", "trunk_lean", "tempo"]
    assert required_joint_roles("shoulder_rotation") == {"shoulder", "elbow", "wrist", "hip"}


def test_abduction_is_still_the_default_rule_set():
    assert rule_ids_for() == ["peak_angle", "elbow_straight", "trunk_lean", "tempo"]


def test_all_rotation_rules_pass():
    result = score_rep(make_rep(), make_config(), FPS)
    assert result["status"] == "pass"
    assert set(result["rules"]) == {"rotation_range", "elbow_bent", "trunk_lean", "tempo"}


def test_rotation_range_fails_when_arc_too_small():
    result = score_rep(make_rep(low=80.0, high=110.0), make_config(), FPS)  # 30 deg < 40
    assert result["failed_rules"] == ["rotation_range"]
    assert result["rules"]["rotation_range"]["measured"] == pytest.approx(30.0)


def test_elbow_bent_fails_when_elbow_straightens():
    result = score_rep(make_rep(elbow=130.0), make_config(), FPS)  # |130-90| = 40 > 25
    assert result["failed_rules"] == ["elbow_bent"]


def test_elbow_bent_fails_when_elbow_over_flexes():
    result = score_rep(make_rep(elbow=50.0), make_config(), FPS)
    assert result["failed_rules"] == ["elbow_bent"]


def test_elbow_bent_passes_at_tolerance_boundary():
    result = score_rep(make_rep(elbow=115.0), make_config(), FPS)
    assert result["rules"]["elbow_bent"]["passed"]


def test_rotation_trunk_and_tempo_rules():
    assert score_rep(make_rep(trunk=20.0), make_config(), FPS)["failed_rules"] == ["trunk_lean"]
    assert score_rep(make_rep(n_frames=10), make_config(), FPS)["failed_rules"] == ["tempo"]


def test_rotation_reference_relative_bounds():
    reference = build_reference("p", "shoulder_rotation",
                                [make_rep(low=60.0, high=120.0, elbow=95.0, trunk=4.0)], FPS)
    assert reference["medians"]["angle_range"] == pytest.approx(60.0)
    assert reference["medians"]["elbow_dev_max"] == pytest.approx(5.0)
    config = make_config(mode="reference_relative")

    ok = score_rep(make_rep(low=70.0, high=116.0, elbow=100.0, trunk=8.0), config, FPS, reference=reference)
    assert ok["status"] == "pass", ok["failed_rules"]  # arc 46 >= 45, drift 10 <= 15, trunk 8 <= 9

    bad = score_rep(make_rep(low=70.0, high=110.0, elbow=110.0), config, FPS, reference=reference)
    assert set(bad["failed_rules"]) == {"rotation_range", "elbow_bent"}


def test_reference_for_other_exercise_falls_back_to_absolute_with_warning():
    reference = build_reference("p", "shoulder_abduction", [make_rep()], FPS)
    result = score_rep(make_rep(), make_config(mode="reference_relative"), FPS, reference=reference)
    assert result["warning"] and "shoulder_abduction" in result["warning"]
    assert result["rules"]["rotation_range"]["allowed"][0] == 40


def test_old_reference_without_rotation_medians_raises_clearly():
    reference = {"name": "old", "exercise": "shoulder_rotation", "k_reps": 3,
                 "medians": {"peak_angle": 1, "elbow_min": 1, "trunk_max": 1, "tempo_s": 1}}
    with pytest.raises(ValueError, match="re-record"):
        score_rep(make_rep(), make_config(mode="reference_relative"), FPS, reference=reference)


def test_shipped_rotation_config_loads_and_scores():
    config = load_config("shoulder_rotation")
    assert config["exercise"] == "shoulder_rotation"
    result = score_rep(make_rep(), config, FPS)
    assert result["status"] in {"pass", "fail"}
    for rule_id in result["failed_rules"]:
        assert rule_id in config["cues"]
