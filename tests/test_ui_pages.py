"""Every UI page renders without an exception (Streamlit AppTest, no
camera, no browser). Runs in a temporary working directory holding a
copy of config/ and synthetic logs, so real patient data is never read
or written."""

import shutil
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.tracking import RepRecord, SessionTracker, save_patient

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    shutil.copytree(REPO / "config", tmp_path / "config")
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(REPO))
    save_patient({"id": "p01", "name": "Asha", "notes": "Right shoulder."})
    for day, good in enumerate((3, 6, 8)):  # three sessions on three days, improving form
        tracker = SessionTracker("p01", "shoulder_abduction", scoring_mode="absolute")
        tracker.started_at = tracker.started_at.replace(day=1 + day)  # log names use the start time
        for i in range(10):
            ok = i < good
            tracker.add_rep(RepRecord("shoulder_abduction", "RIGHT", 100.0, "pass" if ok else "fail", None,
                                      failed_rules="" if ok else "peak_angle;tempo"))
        tracker.save()
    return tmp_path


def run_page(name: str, **state) -> AppTest:
    at = AppTest.from_file(str(REPO / "ui" / f"{name}.py"), default_timeout=60)
    at.session_state["patient_id"] = "p01"
    at.session_state["exercise"] = "shoulder_abduction"
    for key, value in state.items():
        at.session_state[key] = value
    at.run()
    assert not at.exception, at.exception
    return at


@pytest.mark.parametrize("page", ["home", "reference", "session", "progress", "therapist"])
def test_page_renders(workdir, page):
    run_page(page, scorer="rules")


def test_progress_shows_history(workdir):
    at = run_page("progress")
    text = " ".join(m.value for m in at.markdown)
    assert ">3<" in text and ">30<" in text  # 3 sessions, 30 total reps
    assert "+50 pts" in text  # 30% -> 80% good form


def test_session_summary_after_stop(workdir):
    summary = {"total_reps": 10, "passed_reps": 7, "failed_reps": 2, "insufficient_data_reps": 1,
               "accuracy_pct": 77.8, "failed_rule_counts": {"tempo": 2}, "scoring_mode": "absolute"}
    at = run_page("session", last_session_summary=summary)
    assert any("Session complete" in m.value for m in at.markdown)
