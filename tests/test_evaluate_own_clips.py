"""Tests for scripts/evaluate_own_clips.py's manifest parser and pure
metrics functions, on SYNTHETIC/placeholder data only -- no real video,
no MediaPipe. process_clip_reps() and main() (the only functions that
touch real video files) are NOT exercised here or anywhere else in this
session: this script's harness was built and tested on synthetic rows
only, per the task that introduced it.
"""

from pathlib import Path

import pytest

from scripts.evaluate_own_clips import (
    derive_tolerances,
    fault_detection_rates,
    false_fail_rate,
    insufficient_data_rate,
    manifest_hash,
    one_sided_deviation,
    rate_with_ci,
    read_manifest,
    rep_count_metrics,
    wilson_interval,
    wrong_rules_on_correct,
)


# --- manifest parser -----------------------------------------------------

def write_manifest(tmp_path, rows):
    path = tmp_path / "own_manifest.csv"
    header = "clip,role,intended,expected_reps,subject,notes"
    lines = [header] + [",".join(row) for row in rows]
    path.write_text("\n".join(lines) + "\n")
    return path


def test_read_manifest_parses_synthetic_rows(tmp_path):
    path = write_manifest(tmp_path, [
        ("clips/ref.mp4", "reference", "correct", "3", "demo", "ref clip"),
        ("clips/eval_lowarm.mp4", "eval", "fault_lowarm", "5", "demo", "lowarm fault"),
    ])
    rows = read_manifest(path)
    assert len(rows) == 2
    assert rows[0]["role"] == "reference"
    assert rows[0]["clip"] == "clips/ref.mp4"
    assert rows[1]["intended"] == "fault_lowarm"
    assert rows[1]["expected_reps"] == "5"


def test_read_manifest_returns_empty_list_when_missing(tmp_path):
    assert read_manifest(tmp_path / "does_not_exist.csv") == []


def test_manifest_hash_is_deterministic_and_changes_with_content(tmp_path):
    path = tmp_path / "m.csv"
    path.write_text("a,b\n1,2\n")
    h1 = manifest_hash(path)
    h2 = manifest_hash(path)
    assert h1 == h2
    path.write_text("a,b\n1,3\n")
    h3 = manifest_hash(path)
    assert h1 != h3


def test_manifest_hash_is_a_fixed_string_when_file_missing(tmp_path):
    assert manifest_hash(tmp_path / "missing.csv") == "no-manifest"


# --- wilson_interval / rate_with_ci --------------------------------------

def test_wilson_interval_zero_n_is_nan():
    lo, hi = wilson_interval(0, 0)
    assert lo != lo and hi != hi  # nan != nan


def test_wilson_interval_bounds_are_sane():
    lo, hi = wilson_interval(8, 10)
    assert 0.0 <= lo < 0.8 < hi <= 1.0


def test_rate_with_ci_formats_n_zero():
    assert rate_with_ci(0, 0) == "N/A (n=0)"


def test_rate_with_ci_contains_fraction_and_percent():
    s = rate_with_ci(5, 5)
    assert "5/5" in s and "100.0%" in s


# --- one_sided_deviation --------------------------------------------------

def test_one_sided_deviation_peak_below_reference_is_positive():
    measured = {"peak_angle": 80.0}
    ref = {"peak_angle": 100.0}
    assert one_sided_deviation("peak_angle", measured, ref) == 20.0


def test_one_sided_deviation_peak_above_reference_is_zero():
    measured = {"peak_angle": 120.0}
    ref = {"peak_angle": 100.0}
    assert one_sided_deviation("peak_angle", measured, ref) == 0.0


def test_one_sided_deviation_elbow_below_reference_is_positive():
    measured = {"elbow_min": 140.0}
    ref = {"elbow_min": 150.0}
    assert one_sided_deviation("elbow_min", measured, ref) == 10.0


def test_one_sided_deviation_trunk_above_reference_is_positive():
    measured = {"trunk_max": 25.0}
    ref = {"trunk_max": 10.0}
    assert one_sided_deviation("trunk_max", measured, ref) == 15.0


def test_one_sided_deviation_trunk_below_reference_is_zero():
    measured = {"trunk_max": 5.0}
    ref = {"trunk_max": 10.0}
    assert one_sided_deviation("trunk_max", measured, ref) == 0.0


def test_one_sided_deviation_tempo_is_two_sided_fraction():
    measured = {"tempo_s": 4.0}
    ref = {"tempo_s": 5.0}
    assert one_sided_deviation("tempo_s", measured, ref) == pytest.approx(0.2)
    measured_fast = {"tempo_s": 6.0}
    assert one_sided_deviation("tempo_s", measured_fast, ref) == pytest.approx(0.2)


def test_one_sided_deviation_raises_on_unknown_feature():
    with pytest.raises(ValueError):
        one_sided_deviation("not_a_feature", {}, {})


# --- derive_tolerances ----------------------------------------------------

def make_synthetic_rep(peak=100.0, elbow=150.0, trunk=10.0, n_frames=90):
    angle = [0.0] + [peak] * n_frames + [0.0]
    elbow_seq = [elbow] * len(angle)
    trunk_seq = [trunk] * len(angle)
    return {"angle_deg": angle, "elbow_angle_deg": elbow_seq, "trunk_lean_deg": trunk_seq}


def test_derive_tolerances_on_synthetic_reps():
    reference_medians = {"peak_angle": 100.0, "elbow_min": 150.0, "trunk_max": 10.0, "tempo_s": 3.0}
    reps = [
        make_synthetic_rep(peak=90.0, elbow=145.0, trunk=15.0, n_frames=88),   # tempo 3.0s
        make_synthetic_rep(peak=85.0, elbow=140.0, trunk=20.0, n_frames=88),
    ]
    result = derive_tolerances(reps, fps=30.0, reference_medians=reference_medians)
    assert result["n"] == 2
    assert result["tol_peak_deg"] >= 10.0  # p95 of [10, 15] deviations is close to 15
    assert result["tol_trunk_deg"] >= 5.0


def test_derive_tolerances_empty_reps_returns_n_zero_and_none_tolerances():
    result = derive_tolerances([], fps=30.0, reference_medians={"peak_angle": 1, "elbow_min": 1, "trunk_max": 1, "tempo_s": 1})
    assert result["n"] == 0
    assert result["tol_peak_deg"] is None


# --- rep_count_metrics -----------------------------------------------------

def test_rep_count_metrics_exact_match():
    r = rep_count_metrics(detected=10, expected=10)
    assert r["exact_match"] is True
    assert r["within_1"] is True
    assert r["signed_error"] == 0


def test_rep_count_metrics_within_one_but_not_exact():
    r = rep_count_metrics(detected=9, expected=10)
    assert r["exact_match"] is False
    assert r["within_1"] is True
    assert r["signed_error"] == -1


def test_rep_count_metrics_outside_one():
    r = rep_count_metrics(detected=7, expected=10)
    assert r["exact_match"] is False
    assert r["within_1"] is False
    assert r["signed_error"] == -3


# --- false_fail_rate / fault_detection_rates / wrong_rules_on_correct /
#     insufficient_data_rate -- all on synthetic score_rep()-shaped dicts

def result(status, failed_rules=None):
    return {"status": status, "failed_rules": failed_rules or []}


def test_false_fail_rate_counts_fail_among_scorable_only():
    correct = [result("pass"), result("fail", ["peak_angle"]), result("insufficient_data")]
    k, n = false_fail_rate(correct)
    assert (k, n) == (1, 2)  # insufficient_data excluded from the denominator


def test_fault_detection_rates_any_vs_expected_rule():
    by_intended = {
        "fault_lowarm": [
            result("fail", ["peak_angle"]),
            result("fail", ["trunk_lean"]),  # flagged, but NOT by the expected rule
            result("pass"),
        ],
    }
    rates = fault_detection_rates(by_intended)
    assert rates["fault_lowarm"]["rule_id"] == "peak_angle"
    assert rates["fault_lowarm"]["any"] == (2, 3)
    assert rates["fault_lowarm"]["expected_rule"] == (1, 3)


def test_fault_detection_rates_excludes_insufficient_data_from_denominator():
    by_intended = {"fault_trunk": [result("fail", ["trunk_lean"]), result("insufficient_data")]}
    rates = fault_detection_rates(by_intended)
    assert rates["fault_trunk"]["any"] == (1, 1)


def test_fault_detection_rates_covers_all_four_fault_types():
    rates = fault_detection_rates({})
    assert set(rates.keys()) == {"fault_lowarm", "fault_trunk", "fault_elbow", "fault_fast"}
    for r in rates.values():
        assert r["any"] == (0, 0)


def test_wrong_rules_on_correct_only_counts_failed_reps():
    correct = [result("pass"), result("fail", ["peak_angle", "tempo"]), result("fail", ["peak_angle"])]
    counts = wrong_rules_on_correct(correct)
    assert counts["peak_angle"] == 2
    assert counts["tempo"] == 1


def test_insufficient_data_rate():
    all_results = [result("pass"), result("fail"), result("insufficient_data"), result("insufficient_data")]
    k, n = insufficient_data_rate(all_results)
    assert (k, n) == (2, 4)


# --- --exercise support: rotation features, mapping, row selection --------

from scripts.evaluate_own_clips import (  # noqa: E402
    TOLERANCE_FEATURES,
    parse_args,
    reference_relative_config,
    row_exercise,
    select_rows,
)
from src import rules as rules_module  # noqa: E402


def test_one_sided_deviation_rotation_features():
    ref = {"angle_range": 80.0, "elbow_dev_max": 10.0}
    assert one_sided_deviation("angle_range", {"angle_range": 60.0}, ref) == 20.0
    assert one_sided_deviation("angle_range", {"angle_range": 95.0}, ref) == 0.0
    assert one_sided_deviation("elbow_dev_max", {"elbow_dev_max": 25.0}, ref) == 15.0
    assert one_sided_deviation("elbow_dev_max", {"elbow_dev_max": 5.0}, ref) == 0.0


def make_rotation_rep(low=30.0, high=110.0, elbow=95.0, trunk=4.0, n_frames=60):
    angle = [low] + [high] * n_frames + [low]
    return {"angle_deg": angle, "elbow_angle_deg": [elbow] * len(angle), "trunk_lean_deg": [trunk] * len(angle)}


def test_derive_tolerances_rotation_keys_and_floors():
    medians = {"angle_range": 80.0, "elbow_dev_max": 5.0, "trunk_max": 4.0, "tempo_s": 62 / 30}
    reps = [make_rotation_rep(high=90.0, elbow=120.0), make_rotation_rep(high=110.0)]  # arcs 60 and 80
    result = derive_tolerances(reps, fps=30.0, reference_medians=medians, exercise="shoulder_rotation",
                               elbow_target_deg=90.0)
    assert set(TOLERANCE_FEATURES["shoulder_rotation"].values()) <= set(result)
    assert "tol_peak_deg" not in result
    assert result["raw_p95"]["tol_range_deg"] == pytest.approx(19.0)  # p95 of [20, 0]
    assert result["tol_range_deg"] == pytest.approx(19.0)
    assert result["raw_p95"]["tol_elbow_dev_deg"] == pytest.approx(23.75)  # p95 of [25, 0]
    # trunk deviation is 0 for both reps -> raised to the floor
    assert result["tol_trunk_deg"] == rules_module.TOLERANCE_FLOORS["tol_trunk_deg"]


def test_reference_relative_config_scores_rotation_rep():
    demo = rules_module.load_config("shoulder_rotation")
    medians = {"angle_range": 80.0, "elbow_dev_max": 5.0, "trunk_max": 4.0, "tempo_s": 62 / 30}
    tolerances = derive_tolerances([make_rotation_rep()], 30.0, medians, "shoulder_rotation", 90.0)
    config = reference_relative_config(demo, tolerances, "shoulder_rotation", "2026-12-01", "abc")
    assert config["mode"] == "reference_relative"
    assert config["tol_range_deg"]["value"] == tolerances["tol_range_deg"]
    assert demo.get("mode", "absolute") != "reference_relative"  # demo config left untouched
    reference = {"name": "r", "exercise": "shoulder_rotation", "medians": medians}
    good = rules_module.score_rep({**make_rotation_rep(), "valid_fraction": 1.0}, config, 30.0, reference=reference)
    assert good["status"] == "pass", good
    small = rules_module.score_rep({**make_rotation_rep(high=60.0), "valid_fraction": 1.0}, config, 30.0,
                                   reference=reference)
    assert "rotation_range" in small["failed_rules"]


def test_fault_detection_rates_rotation_mapping():
    rates = fault_detection_rates({"fault_smallarc": [result("fail", ["rotation_range"])]}, "shoulder_rotation")
    assert set(rates) == {"fault_smallarc", "fault_elbow", "fault_trunk", "fault_fast"}
    assert rates["fault_smallarc"]["expected_rule"] == (1, 1)
    assert rates["fault_elbow"]["rule_id"] == "elbow_bent"


def test_row_exercise_uses_column_then_filename_prefix():
    assert row_exercise({"clip": "x/abd_eval_correct_01.mp4", "exercise": "shoulder_rotation"}) == "shoulder_rotation"
    assert row_exercise({"clip": "x/rot_eval_correct_01.mp4"}) == "shoulder_rotation"
    assert row_exercise({"clip": "x/abd_eval_correct_01.mp4", "exercise": ""}) == "shoulder_abduction"
    assert row_exercise({"clip": "x/whatever.mp4"}) is None


def test_select_rows_filters_exercise_and_subject():
    rows = [
        {"clip": "a/abd_reference_correct_01.mp4", "subject": "s1", "role": "reference"},
        {"clip": "a/rot_reference_correct_01.mp4", "subject": "s1", "role": "reference"},
        {"clip": "b/abd_reference_correct_01.mp4", "subject": "s2", "role": "reference"},
    ]
    with pytest.raises(ValueError):
        select_rows(rows, "shoulder_abduction", None)  # two subjects, none chosen
    assert [r["clip"] for r in select_rows(rows, "shoulder_abduction", "s2")] == ["b/abd_reference_correct_01.mp4"]
    assert len(select_rows(rows, "shoulder_rotation", None)) == 1


def test_parse_args_exercise_choice():
    assert parse_args([]).exercise == "shoulder_abduction"
    assert parse_args(["--exercise", "shoulder_rotation", "--subject", "s1"]).subject == "s1"
    with pytest.raises(SystemExit):
        parse_args(["--exercise", "squat"])


@pytest.mark.parametrize("exercise", ["shoulder_abduction", "shoulder_rotation"])
def test_main_end_to_end_with_stubbed_clip_processing(tmp_path, monkeypatch, exercise):
    """main()'s glue on synthetic reps: process_clip_reps() is replaced so
    no video or MediaPipe runs. Checks rows are picked by exercise and
    subject, tempo uses the clip's video fps (not processing fps), and
    the report lists this exercise's faults."""
    import scripts.evaluate_own_clips as eoc
    from src import clip_recorder as cr

    prefix = cr.EXERCISE_PREFIX[exercise]
    manifest = tmp_path / "own_manifest.csv"
    for shot in cr.shot_list(exercise):
        cr.upsert_manifest_row(cr.manifest_row(exercise, "s1", shot, Path(f"rec/s1/{cr.clip_filename(exercise, shot)}")), manifest)
    # a row of the other exercise and another subject must be ignored
    other = "shoulder_rotation" if exercise == "shoulder_abduction" else "shoulder_abduction"
    cr.upsert_manifest_row(cr.manifest_row(other, "s1", cr.shot_list(other)[0], Path("rec/s1/other.mp4")), manifest)
    cr.upsert_manifest_row(cr.manifest_row(exercise, "s2", cr.shot_list(exercise)[0], Path("rec/s2/x.mp4")), manifest)

    if exercise == "shoulder_abduction":
        good = {"angle_deg": [20.0] + [95.0] * 70 + [20.0], "elbow_angle_deg": [170.0] * 72, "trunk_lean_deg": [3.0] * 72}
    else:
        good = make_rotation_rep(n_frames=70)
    good = {**good, "valid_fraction": 1.0}
    seen = []

    def fake_process(path, ex):
        assert ex == exercise
        assert Path(path).name.startswith(prefix + "_")
        assert "s2" not in str(path)
        seen.append(Path(path).name)
        # processing fps 5 would make every rep look 6x too slow if used for tempo
        return [good] * 3, 5.0, 30.0

    monkeypatch.setattr(eoc, "process_clip_reps", fake_process)
    monkeypatch.setattr(eoc, "RESULTS_DIR", tmp_path / "results")
    eoc.main(["--exercise", exercise, "--subject", "s1", "--manifest", str(manifest)])

    report = (tmp_path / "results" / f"own_clips_eval_{exercise}_s1.md").read_text()
    assert len(seen) == len(cr.shot_list(exercise))
    for fault in cr.fault_to_rule(exercise):
        assert fault in report
    # identical reps to the reference -> no tempo false fails under reference_relative
    ref_section = report.split("## Reference_relative")[1]
    assert "false-fail rate (correct reps): 0/3" in ref_section
