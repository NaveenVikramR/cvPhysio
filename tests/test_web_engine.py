"""The browser version (web/): loads without desktop-only packages, gives the
same results as the engine it wraps, and publishes only listed files."""

import re
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


web_engine = _load("web_engine", ROOT / "web" / "engine.py")
build_web = _load("build_web", ROOT / "scripts" / "build_web.py")


def _frame(angle_deg, visibility=1.0):
    """33 landmarks, right arm raised to angle_deg from the torso, y down."""
    points = [(0.0, 0.0, 0.0, visibility)] * 33
    for shoulder, elbow, wrist, hip, x in ((12, 14, 16, 24, -0.2), (11, 13, 15, 23, 0.2)):
        a = math.radians(angle_deg if shoulder == 12 else 5.0)
        out = -1 if x < 0 else 1
        points[shoulder] = (x, -0.5, 0.0, visibility)
        points[hip] = (x, 0.0, 0.0, visibility)
        points[elbow] = (x + out * 0.3 * math.sin(a), -0.5 + 0.3 * math.cos(a), 0.0, visibility)
        points[wrist] = (x + out * 0.55 * math.sin(a), -0.5 + 0.55 * math.cos(a), 0.0, visibility)
    return [v for p in points for v in p]


def _rep_angles(peak, frames_up=30):
    half = [5 + (peak - 5) * i / frames_up for i in range(frames_up + 1)]
    return [5.0] * 30 + half + half[::-1] + [5.0] * 10


def _run(angles):
    engine = web_engine.WebEngine("shoulder_abduction")
    return [engine.process(_frame(a), i / 30) for i, a in enumerate(angles)]


def test_counts_and_scores_a_rep_like_the_engine():
    from src import rules
    from src.feature_extraction import load_angle_correction
    from src.pipeline import Session, apply_advisory_rules, live_rep_fps

    angles = _rep_angles(90)
    reps = [r["rep"] for r in _run(angles) if "rep" in r]
    assert len(reps) == 1

    config = rules.load_config("shoulder_abduction")
    session = Session("shoulder_abduction", side="auto", correction=load_angle_correction())
    session.start()
    payloads = []
    for i, a in enumerate(angles):
        flat = _frame(a)
        landmarks = [tuple(flat[j:j + 4]) for j in range(0, len(flat), 4)]
        event, payload, *_ = session.process_frame(landmarks, None, i / 30, rules.required_joint_roles())
        if event == "rep_complete":
            payloads.append(payload)
    expected = apply_advisory_rules(rules.score_rep(payloads[0], config, live_rep_fps(payloads[0], 30.0)), config)
    assert reps[0]["status"] == expected["status"]
    assert reps[0]["failed_rules"] == expected["failed_rules"]
    assert reps[0]["peak_deg"] == max(payloads[0]["angle_deg"])


def test_low_visibility_is_reported_not_scored():
    engine = web_engine.WebEngine("shoulder_abduction")
    results = [engine.process(_frame(a, visibility=0.4), i / 30) for i, a in enumerate(_rep_angles(90))]
    assert not any("rep" in r for r in results)
    assert "Can't clearly see" in results[0]["message"]


def test_no_person_and_bad_input():
    engine = web_engine.WebEngine("shoulder_abduction")
    assert engine.process(None, 0.0)["message"] == "No person detected."
    with pytest.raises(ValueError):
        engine.process([0.0] * 5, 0.1)


def test_results_are_json():
    web_engine.start("shoulder_abduction", "auto")
    for i, a in enumerate(_rep_angles(90)):
        json.loads(web_engine.process_json(_frame(a), i / 30))


def test_built_site_runs_without_desktop_packages(tmp_path):
    """Runs the published files only, with every package the browser lacks blocked."""
    site = tmp_path / "site"
    build_web.build(site)
    code = (
        "import sys\n"
        "for m in ('cv2','pyttsx3','sklearn','joblib','pandas','mediapipe','streamlit'): sys.modules[m] = None\n"
        "sys.path.insert(0, '.')\n"
        "import engine; engine.start('shoulder_abduction', 'auto'); print(engine.process_json(None, 0.0))\n"
    )
    done = subprocess.run([sys.executable, "-c", code], cwd=site, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout)["message"] == "No person detected."


def test_build_publishes_only_listed_files(tmp_path):
    site = tmp_path / "site"
    built = set(build_web.build(site))
    assert built == {*build_web.PAGE_FILES, *build_web.ENGINE_FILES, "engine.py", "files.json", ".nojekyll"}
    assert set(json.loads((site / "files.json").read_text())) == {"engine.py", *build_web.ENGINE_FILES}


def test_position_check_needs_one_whole_arm_in_view():
    assert web_engine.position(None, "shoulder_abduction")["ok"] is False
    assert web_engine.position(_frame(5), "shoulder_abduction")["ok"] is True
    assert web_engine.position(_frame(5, visibility=0.4), "shoulder_abduction")["ok"] is False
    one_arm = _frame(5)
    one_arm[13 * 4 + 3] = 0.1  # left elbow hidden, right arm still whole
    assert web_engine.position(one_arm, "shoulder_abduction")["ok"] is True


def test_live_angle_follows_the_raised_arm():
    results = _run(_rep_angles(90))
    assert max(r["angle_deg"] for r in results) == pytest.approx(94.82, abs=0.1)  # 90 + the 4.82 correction
    assert web_engine.WebEngine("shoulder_abduction").process(None, 0.0)["angle_deg"] is None


@pytest.mark.parametrize("peak, frames_up, phrase",
                         [(50, 15, "higher"), (150, 30, "Too high"), (88, 30, "Good")])
def test_spoken_cue_matches_the_direction_of_the_error(peak, frames_up, phrase):
    rep = next(r["rep"] for r in _run(_rep_angles(peak, frames_up)) if "rep" in r)
    assert phrase in rep["say"]


def test_target_range_comes_from_the_config():
    from src import rules
    low, high = web_engine.target_range("shoulder_abduction")
    bounds = rules._absolute_bounds(rules.load_config("shoulder_abduction"))["peak_angle"]
    assert (low, high) == bounds


def test_raised_arm_is_not_taken_as_rest():
    """Second phone test: the user started raising before calibration ended, so
    arm-up became "rest" and each lowering of the arm counted as a rep."""
    up = [90.0] * 30
    cycle = [90 - 70 * i / 20 for i in range(21)] + [20.0] * 25 + [20 + 70 * i / 20 for i in range(21)] + up
    results = _run(up + cycle * 3)
    assert "Lower your arm" in results[10]["message"]
    reps = [r["rep"] for r in results if "rep" in r]
    assert len(reps) == 2  # up-and-down movements after the arm first came down
    assert all(rep["peak_deg"] > 90 for rep in reps)  # the raised position, not the way down


@pytest.mark.parametrize("seconds_up", [1, 2, 3])
def test_slow_raises_are_counted(seconds_up):
    n = seconds_up * 30
    raise_ = [5 + 85 * (1 - math.cos(math.pi * i / n)) / 2 for i in range(n + 1)]
    results = _run([5.0] * 30 + (raise_ + raise_[::-1] + [5.0] * 30) * 3)
    assert results[-1]["reps"] == 3


def test_build_version_follows_the_content(tmp_path):
    """A phone kept an old main.js, so its address must change with any file."""
    from scripts import build_web

    def script_address(out):
        return re.search(r'src="(main\.js\?v=[0-9a-f]{8})"', (out / "index.html").read_text(encoding="utf-8")).group(1)

    build_web.build(tmp_path / "a")
    build_web.build(tmp_path / "b")
    assert script_address(tmp_path / "a") == script_address(tmp_path / "b")
    (tmp_path / "b" / "index.html").write_text('<script src="main.js"></script>', encoding="utf-8")
    (tmp_path / "b" / "engine.py").write_text("changed", encoding="utf-8")
    first = build_web.stamp_version(tmp_path / "b")
    (tmp_path / "b" / "index.html").write_text('<script src="main.js"></script>', encoding="utf-8")
    (tmp_path / "b" / "engine.py").write_text("changed again", encoding="utf-8")
    assert build_web.stamp_version(tmp_path / "b") != first


def test_bent_elbow_is_a_tip_not_a_fail():
    from src import rules
    from src.pipeline import apply_advisory_rules
    config = rules.load_config("shoulder_abduction")
    rep = {"angle_deg": [10.0, 50.0, 90.0, 50.0, 10.0] * 6, "elbow_angle_deg": [120.0] * 30, "trunk_lean_deg": [5.0] * 30, "valid_fraction": 1.0}
    result = apply_advisory_rules(rules.score_rep(rep, config, 10.0), config)
    assert result["status"] == "pass"
    assert web_engine.spoken_result(result, config) == f"Good. Tip: {config['cues']['elbow_straight']}"


def test_raise_time_tells_slow_from_quick_and_held():
    t = [i / 10 for i in range(31)]
    assert web_engine.raise_seconds([30 + 2 * i for i in range(31)], t) == pytest.approx(2.7)
    assert web_engine.raise_seconds([30, 60, 90] + [90] * 28, t) == pytest.approx(0.2)
