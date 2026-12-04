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


def _write_clip(path, n=24, fps=24.0):
    import cv2
    import numpy as np
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (160, 120))
    for _ in range(n):
        writer.write(np.full((120, 160, 3), 90, dtype=np.uint8))
    writer.release()
    return path


def test_open_source_and_clock_on_a_clip(tmp_path):
    from ui.sources import CLIP, FrameClock, SourceSpec, open_source, recorded_clips
    clip = _write_clip(tmp_path / "recordings" / "demo" / "abd_eval_correct_01.mp4")
    assert recorded_clips(tmp_path / "recordings") == [clip]
    spec = SourceSpec(CLIP, clip)
    assert spec.label == "replay:abd_eval_correct_01.mp4"
    capture, fps, live = open_source(spec)
    capture.release()
    assert live is False and abs(fps - 24.0) < 0.5
    clock = FrameClock(fps, live)
    stamps = [clock.next() for _ in range(3)]
    assert stamps == [0.0, 1 / fps, 2 / fps]  # video time, not processing time


def test_open_source_rejects_unreadable_clip(tmp_path):
    from ui.sources import CLIP, SourceSpec, open_source
    bad = tmp_path / "x.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(RuntimeError):
        open_source(SourceSpec(CLIP, bad))


def test_replayed_session_is_logged_as_a_replay(workdir):
    """Full Live-session run on a replayed (person-free) clip: it ends at
    the end of the file, saves a log tagged as a replay, and shows the
    summary."""
    from src.tracking import load_history
    clip = _write_clip(workdir / "data" / "recordings" / "demo" / "abd_eval_correct_01.mp4")
    at = run_page("session", session_running=True, voice_on=False,
                  session_source_kind="Recorded clip", session_source_clip=clip)
    assert any("Session complete" in m.value for m in at.markdown)
    replays = [s for s in load_history("p01") if s.get("input", "").startswith("replay:")]
    assert len(replays) == 1 and replays[0]["input"] == "replay:abd_eval_correct_01.mp4"


def test_live_rate_is_measured_not_reported():
    """A webcam's reported fps (DirectShow: -1) must never reach the scorer."""
    import time as _time
    from ui.sources import FrameClock
    clock = FrameClock(30.0, live=True)
    assert clock.rate() == 30.0  # too few frames yet: nominal
    for _ in range(12):
        clock.next()
        _time.sleep(0.02)
    assert 20 < clock.rate() < 60  # ~1/0.02 s per frame, measured


def test_open_source_never_returns_non_positive_webcam_fps(monkeypatch):
    from ui import sources

    class FakeCap:
        def get(self, _prop):
            return -1.0
    monkeypatch.setattr(sources.pose_estimation, "open_webcam", lambda: FakeCap())
    _cap, fps, live = sources.open_source(sources.SourceSpec(sources.WEBCAM))
    assert live and fps == 30.0


class _FakeUpload:
    def __init__(self, name, data, file_id):
        self.name, self._data, self.size, self.file_id = name, data, len(data), file_id

    def getbuffer(self):
        return memoryview(self._data)


def test_uploads_never_overwrite_and_keep_original_name(tmp_path, monkeypatch):
    from ui import sources
    monkeypatch.setattr(sources.st, "session_state", {})
    a = _FakeUpload("abd-lean.mov", b"first", "id-a")
    b = _FakeUpload("abd-lean.mov", b"second!", "id-b")  # another visitor, same file name
    pa, na = sources.store_upload(a, tmp_path)
    pb, nb = sources.store_upload(b, tmp_path)
    assert pa != pb and pa.read_bytes() == b"first" and pb.read_bytes() == b"second!"
    assert na == nb == "abd-lean.mov"
    assert sources.store_upload(a, tmp_path)[0] == pa  # a rerun reuses the stored copy
    spec = sources.SourceSpec(sources.CLIP, pb, nb)
    assert spec.label == "replay:abd-lean.mov" and spec.display_name == "abd-lean.mov"
    assert sources.safe_name("../../x y?.mov") == "x_y_.mov"


def test_recorded_clips_include_phone_formats(tmp_path):
    from ui.sources import recorded_clips
    d = tmp_path / "rec" / "friend1"
    d.mkdir(parents=True)
    for n in ("a.mp4", "b.MOV", "c.m4v", "notes.txt"):
        (d / n).write_bytes(b"x")
    assert [p.name for p in recorded_clips(tmp_path / "rec")] == ["a.mp4", "b.MOV", "c.m4v"]


def _widgets(at) -> list[str]:
    """'Type:label' for every labelled widget AppTest rendered."""
    out = []

    def walk(node):
        label = getattr(node, "label", "")
        if label:
            out.append(f"{type(node).__name__}:{label}")
        children = getattr(node, "children", None)
        for child in (children.values() if isinstance(children, dict) else children or []):
            walk(child)
    walk(at._tree)
    return out


@pytest.mark.parametrize("page", ["session", "reference"])
def test_guest_pages_offer_upload_only(workdir, page):
    widgets = _widgets(run_page(page, guest=True))
    assert any(w.startswith("FileUploader:Upload a video") for w in widgets)
    assert not any(w.startswith("ButtonGroup:Input") for w in widgets)  # no webcam / host recordings
    normal = _widgets(run_page(page))
    assert any(w.startswith("ButtonGroup:Input") for w in normal)


def test_guest_progress_renders(workdir):
    run_page("progress", guest=True)


def test_stale_reference_is_not_used(workdir):
    """A reference saved before the trunk-angle change: warned about, standard thresholds used."""
    import json
    refs = workdir / "data" / "references"
    refs.mkdir(parents=True)
    (refs / "p01_shoulder_abduction.json").write_text(json.dumps({
        "name": "p01_shoulder_abduction", "exercise": "shoulder_abduction", "k_reps": 3, "created": None,
        "medians": {"peak_angle": 105.0, "elbow_min": 147.0, "trunk_max": 17.0, "tempo_s": 2.8}}))
    at = run_page("session")
    assert any("recorded before the trunk-lean measurement changed" in w.value for w in at.warning)
    assert any("Standard thresholds" in m.value for m in at.markdown)


@pytest.mark.parametrize("view", ["Standard", "Large", "Full screen"])
def test_every_view_runs_a_replayed_session(workdir, view):
    """The View control is display only: each view completes the same
    replayed session and logs it. Full screen hides the sidebar via CSS."""
    from src.tracking import load_history
    clip = _write_clip(workdir / "data" / "recordings" / "demo" / "abd_eval_correct_01.mp4")
    at = run_page("session", session_running=True, voice_on=False, video_view=view,
                  session_source_kind="Recorded clip", session_source_clip=clip)
    assert any("Session complete" in m.value for m in at.markdown)
    assert len(load_history("p01")) == 4  # the 3 fixture sessions + this one
    css = " ".join(m.value for m in at.markdown)
    assert ('data-testid="stSidebar"' in css) == (view == "Full screen")


def test_view_choice_is_shared_between_pages(workdir):
    def control(at, page):
        return next(w for w in at.get("button_group") if w.key == f"{page}_view")
    at = run_page("reference", video_view="Large")
    assert control(at, "reference").value == "Large"
    at = run_page("session", video_view="Full screen", session_running=False)
    assert control(at, "session").value == "Full screen"
    assert not control(at, "session").disabled


def test_checkin_reply_round_trip_through_the_pages(workdir):
    """Session summary -> patient check-in form; therapist sees the note,
    pain flag and reply box; Progress shows the reply."""
    from src.tracking import load_history, save_physio_reply, save_session_feedback
    history = load_history("p01")
    newest = history[-1]
    summary = dict(newest, accuracy_pct=80.0)
    at = run_page("session", last_session_summary=summary)
    assert any(b.label == "Send to my physio" for b in at.get("form_submit_button"))

    for s, pain in zip(history, (3, 5, 7)):
        save_session_feedback(s["summary_file"], pain=pain, note="sore at the top" if pain == 7 else "")
    at = run_page("therapist")
    text = " ".join(m.value for m in at.markdown) + " ".join(w.value for w in at.warning)
    assert "sore at the top" in text and "3/10 → 5/10 → 7/10" in text
    assert any(e.label.startswith(":red[") for e in at.expander)
    assert "high (7/10), rising 3 → 5 → 7" in at.dataframe[0].value["Pain flag"].tolist()

    save_physio_reply(newest["summary_file"], "Rest two days, then smaller arcs.")
    at = run_page("progress")
    assert any("Message from your physio" in m.value and "Rest two days" in m.value for m in at.markdown)
