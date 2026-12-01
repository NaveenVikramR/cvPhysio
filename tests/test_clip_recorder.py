"""Tests for src/clip_recorder.py on synthetic frames: no webcam, no
MediaPipe."""

import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from src import clip_recorder as cr


# --- fakes ------------------------------------------------------------------

class FakeCapture:
    """Delivers `n_frames` synthetic BGR frames, one every `interval_s`
    seconds; frame k is filled with gray level k % 256 so order can be
    checked. read() returns (False, None) after the last frame."""

    def __init__(self, n_frames=60, interval_s=0.002, size=(64, 48), gate=None):
        self.n_frames = n_frames
        self.interval_s = interval_s
        self.width, self.height = size
        self.count = 0
        self.released = False
        self.gate = gate  # optional threading.Event: hold frames until set

    def read(self):
        if self.gate is not None:
            self.gate.wait()
        if self.count >= self.n_frames:
            time.sleep(0.01)
            return False, None
        time.sleep(self.interval_s)
        frame = np.full((self.height, self.width, 3), self.count % 256, dtype=np.uint8)
        self.count += 1
        return True, frame

    def get(self, prop):
        return 30.0 if prop == cv2.CAP_PROP_FPS else 0.0

    def release(self):
        self.released = True


class ListWriter:
    def __init__(self, path, fps, size):
        self.path, self.fps, self.size = path, fps, size
        self.frames = []
        self.released = False

    def write(self, frame):
        self.frames.append(int(frame[0, 0, 0]))

    def release(self):
        self.released = True
        Path(self.path).write_bytes(b"fake")


def make_list_writer_factory(store):
    def factory(path, fps, size):
        w = ListWriter(path, fps, size)
        store.append(w)
        return w
    return factory


class FakeClock:
    """Each call advances by exactly 1/fps -- deterministic fps."""

    def __init__(self, fps):
        self.t = 0.0
        self.step = 1.0 / fps
        self.lock = threading.Lock()

    def __call__(self):
        with self.lock:
            self.t += self.step
            return self.t


def wait_until(cond, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cond():
            return True
        time.sleep(0.005)
    return False


# --- shot list / filenames ----------------------------------------------------

def test_shot_lists_cover_both_exercises_with_protocol_roles():
    for exercise in ("shoulder_abduction", "shoulder_rotation"):
        shots = cr.shot_list(exercise)
        keys = [s.key for s in shots]
        assert len(keys) == len(set(keys))
        assert shots[0].role == "reference" and shots[0].reps == 3
        assert any(s.role == "calibration" and s.reps == 8 for s in shots)
        assert any(s.role == "eval" and s.intended == "correct" and s.reps == 10 for s in shots)
        for s in shots:
            assert s.instruction
            assert (s.expected_rule is None) == (s.intended == "correct")


def test_fault_to_rule_matches_protocol():
    assert cr.fault_to_rule("shoulder_abduction") == {
        "fault_lowarm": "peak_angle", "fault_trunk": "trunk_lean",
        "fault_elbow": "elbow_straight", "fault_fast": "tempo",
    }
    assert cr.fault_to_rule("shoulder_rotation") == {
        "fault_smallarc": "rotation_range", "fault_elbow": "elbow_bent",
        "fault_trunk": "trunk_lean", "fault_fast": "tempo",
    }


def test_expected_rules_exist_in_rules_module():
    from src import rules
    for exercise in cr.SHOT_LISTS:
        for rule in cr.fault_to_rule(exercise).values():
            assert rule in rules.rule_ids_for(exercise)


def test_clip_filename_and_path_follow_protocol(tmp_path):
    abd = cr.shot_list("shoulder_abduction")
    fault = next(s for s in abd if s.intended == "fault_lowarm")
    assert cr.clip_filename("shoulder_abduction", fault) == "abd_eval_fault_lowarm_01.mp4"
    rot_ref = cr.shot_list("shoulder_rotation")[0]
    assert cr.clip_filename("shoulder_rotation", rot_ref, 2) == "rot_reference_correct_02.mp4"
    p = cr.clip_path("shoulder_abduction", " sub 01 ", fault, recordings_dir=tmp_path)
    assert p == tmp_path / "sub_01" / "abd_eval_fault_lowarm_01.mp4"


def test_sanitize_subject_rejects_empty():
    with pytest.raises(ValueError):
        cr.sanitize_subject("  ../  ")
    assert cr.sanitize_subject("../evil") == "evil"


# --- manifest -----------------------------------------------------------------

def test_upsert_adds_then_replaces_row(tmp_path):
    manifest = tmp_path / "own_manifest.csv"
    shots = cr.shot_list("shoulder_abduction")
    clip_a = tmp_path / "a.mp4"
    clip_b = tmp_path / "b.mp4"
    cr.upsert_manifest_row(cr.manifest_row("shoulder_abduction", "s1", shots[0], clip_a, "first"), manifest)
    cr.upsert_manifest_row(cr.manifest_row("shoulder_abduction", "s1", shots[1], clip_b, ""), manifest)
    cr.upsert_manifest_row(cr.manifest_row("shoulder_abduction", "s1", shots[0], clip_a, "re-take"), manifest)
    rows = cr.read_manifest_rows(manifest)
    assert [r["clip"] for r in rows] == [clip_b.as_posix(), clip_a.as_posix()]
    assert rows[1]["notes"] == "re-take"
    assert rows[1]["expected_reps"] == "3"
    assert list(rows[0].keys()) == cr.MANIFEST_COLUMNS


def test_upsert_keeps_extra_columns_of_existing_file(tmp_path):
    manifest = tmp_path / "own_manifest.csv"
    manifest.write_text("clip,role,intended,expected_reps,subject,notes,lighting\n"
                        "old.mp4,eval,correct,10,s0,,window\n")
    shot = cr.shot_list("shoulder_rotation")[0]
    cr.upsert_manifest_row(cr.manifest_row("shoulder_rotation", "s1", shot, Path("new.mp4")), manifest)
    rows = cr.read_manifest_rows(manifest)
    assert rows[0]["lighting"] == "window"
    assert rows[1]["exercise"] == "shoulder_rotation"


def test_manifest_written_by_recorder_is_readable_by_evaluator(tmp_path):
    from scripts.evaluate_own_clips import read_manifest
    manifest = tmp_path / "own_manifest.csv"
    shot = cr.shot_list("shoulder_abduction")[3]
    cr.upsert_manifest_row(cr.manifest_row("shoulder_abduction", "s1", shot, Path("x.mp4"),
                                           "notes, with a comma"), manifest)
    rows = read_manifest(manifest)
    assert rows[0]["role"] == "eval" and rows[0]["intended"] == "fault_lowarm"
    assert rows[0]["expected_reps"] == "5" and rows[0]["notes"] == "notes, with a comma"


def test_recorded_shot_keys_requires_existing_file(tmp_path):
    manifest = tmp_path / "own_manifest.csv"
    shots = cr.shot_list("shoulder_abduction")
    present = tmp_path / "present.mp4"
    present.write_bytes(b"x")
    cr.upsert_manifest_row(cr.manifest_row("shoulder_abduction", "s1", shots[0], present), manifest)
    cr.upsert_manifest_row(cr.manifest_row("shoulder_abduction", "s1", shots[1], tmp_path / "gone.mp4"), manifest)
    other = tmp_path / "other_subject.mp4"
    other.write_bytes(b"x")
    cr.upsert_manifest_row(cr.manifest_row("shoulder_abduction", "s2", shots[2], other), manifest)
    assert cr.recorded_shot_keys("shoulder_abduction", "s1", manifest) == {"reference_correct"}
    assert cr.recorded_shot_keys("shoulder_rotation", "s1", manifest) == set()


# --- framing ------------------------------------------------------------------

def landmarks_all(x=0.5, y=0.5, vis=0.9):
    return [(x, y, 0.0, vis) for _ in range(33)]


def test_framing_ok_when_visible_and_inside():
    r = cr.check_framing(landmarks_all(), [11, 13, 15, 23], [13, 14, 15, 16])
    assert r.ready and r.person_found and r.message == "Framing OK."


def test_framing_no_person():
    r = cr.check_framing(None, [11], [15])
    assert not r.ready and not r.person_found


def test_framing_low_visibility_blocks():
    lms = landmarks_all()
    lms[15] = (0.5, 0.5, 0.0, 0.3)
    r = cr.check_framing(lms, [11, 13, 15, 23], [15, 16], labels={15: "left wrist"})
    assert not r.ready and r.low_visibility == [15]
    assert "left wrist" in r.message


def test_framing_watched_wrist_out_of_frame_warns_but_required_blocks():
    lms = landmarks_all()
    lms[16] = (0.5, -0.1, 0.0, 0.9)  # other-side wrist above the top edge
    r = cr.check_framing(lms, [11, 13, 15, 23], [13, 14, 15, 16])
    assert r.ready and r.out_of_frame == [16]
    lms[15] = (1.05, 0.5, 0.0, 0.9)  # required wrist off the right edge
    r = cr.check_framing(lms, [11, 13, 15, 23], [13, 14, 15, 16])
    assert not r.ready and 15 in r.out_of_frame


def test_format_warning():
    assert cr.format_warning(1920, 1080, 30.0) is None
    assert cr.format_warning(1920, 1080, 29.5) is None
    w = cr.format_warning(1280, 720, 15.0)
    assert "1280x720" in w and "15.0 fps" in w


def test_fps_from_timestamps():
    assert cr.fps_from_timestamps([0.0]) is None
    assert cr.fps_from_timestamps([0.0, 0.1, 0.2, 0.3]) == pytest.approx(10.0)


# --- recorder -----------------------------------------------------------------

def test_recorder_writes_every_frame_between_start_and_stop_in_order(tmp_path):
    gate = threading.Event()
    cap = FakeCapture(n_frames=10_000, interval_s=0.001, gate=gate)
    writers = []
    rec = cr.ClipRecorder(cap, writer_factory=make_list_writer_factory(writers), clock=FakeClock(30.0))
    rec.start()
    gate.set()
    assert rec.wait_for_frames(20)
    assert rec.measured_fps() == pytest.approx(30.0)
    header_fps = rec.start_recording(tmp_path / "sub" / "clip.mp4")
    assert header_fps == pytest.approx(30.0)
    _, start_idx = rec.latest()
    assert wait_until(lambda: rec.latest()[1] >= start_idx + 50)
    result = rec.stop_recording()
    rec.close()
    w = writers[0]
    assert w.released and cap.released
    assert result.n_frames == len(w.frames) >= 50
    assert result.dropped_frames == 0
    # consecutive gray levels: nothing skipped or reordered
    diffs = {(b - a) % 256 for a, b in zip(w.frames, w.frames[1:])}
    assert diffs == {1}
    assert result.measured_fps == pytest.approx(30.0)
    assert not result.fps_mismatch
    assert w.size == (64, 48) and result.width == 64 and result.height == 48


def test_recorder_flags_fps_mismatch(tmp_path):
    cap = FakeCapture(n_frames=10_000, interval_s=0.001)
    writers = []
    rec = cr.ClipRecorder(cap, writer_factory=make_list_writer_factory(writers), clock=FakeClock(15.0))
    rec.start()
    assert rec.wait_for_frames(5)
    rec.start_recording(tmp_path / "c.mp4", fps=30.0)
    assert wait_until(lambda: rec.latest()[1] > 30)
    result = rec.stop_recording()
    rec.close()
    assert result.header_fps == 30.0
    assert result.measured_fps == pytest.approx(15.0)
    assert result.fps_mismatch


def test_recorder_counts_dropped_frames_when_writer_is_slow(tmp_path):
    class SlowWriter(ListWriter):
        def write(self, frame):
            time.sleep(0.02)
            super().write(frame)

    cap = FakeCapture(n_frames=10_000, interval_s=0.0005)
    rec = cr.ClipRecorder(cap, writer_factory=lambda p, f, s: SlowWriter(p, f, s))
    rec.QUEUE_MAX = 5
    rec.start()
    assert rec.wait_for_frames(3)
    rec.start_recording(tmp_path / "c.mp4", fps=30.0)
    assert wait_until(lambda: rec.latest()[1] > 100)
    result = rec.stop_recording()
    rec.close()
    assert result.dropped_frames > 0


def test_start_recording_without_frames_raises(tmp_path):
    rec = cr.ClipRecorder(FakeCapture(n_frames=0))
    with pytest.raises(RuntimeError):
        rec.start_recording(tmp_path / "c.mp4")
    with pytest.raises(RuntimeError):
        rec.stop_recording()


def test_camera_end_sets_error_and_close_finishes_recording(tmp_path):
    cap = FakeCapture(n_frames=30, interval_s=0.001)
    writers = []
    rec = cr.ClipRecorder(cap, writer_factory=make_list_writer_factory(writers), clock=FakeClock(30.0))
    rec.start()
    assert rec.wait_for_frames(2)
    rec.start_recording(tmp_path / "c.mp4")
    assert wait_until(lambda: rec.error is not None)
    result = rec.close()
    assert result is not None and result.n_frames == len(writers[0].frames) > 0
    assert "stopped" in rec.error


def test_discard_recording_deletes_file(tmp_path):
    cap = FakeCapture(n_frames=10_000)
    rec = cr.ClipRecorder(cap, writer_factory=make_list_writer_factory([]))
    rec.start()
    assert rec.wait_for_frames(3)
    rec.start_recording(tmp_path / "c.mp4", fps=30.0)
    assert wait_until(lambda: rec.latest()[1] > 10)
    rec.discard_recording()
    rec.close()
    assert not (tmp_path / "c.mp4").exists()


def test_real_mp4_round_trip(tmp_path):
    """The default writer produces an MP4 OpenCV can read back with the
    same frame count, size and header fps, and unmodified content."""
    cap = FakeCapture(n_frames=10_000, interval_s=0.001, size=(160, 120))
    rec = cr.ClipRecorder(cap, clock=FakeClock(30.0))
    rec.start()
    assert rec.wait_for_frames(10)
    path = tmp_path / "s1" / "abd_eval_correct_01.mp4"
    rec.start_recording(path)
    assert wait_until(lambda: rec.latest()[1] > 60)
    result = rec.stop_recording()
    rec.close()

    reader = cv2.VideoCapture(str(path))
    assert reader.isOpened()
    assert int(reader.get(cv2.CAP_PROP_FRAME_WIDTH)) == 160
    assert int(reader.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 120
    assert reader.get(cv2.CAP_PROP_FPS) == pytest.approx(30.0, abs=0.01)
    levels = []
    while True:
        ok, frame = reader.read()
        if not ok:
            break
        levels.append(float(frame.mean()))
    reader.release()
    assert len(levels) == result.n_frames
    diffs = [(b - a) % 256 for a, b in zip(levels, levels[1:])]
    assert all(abs(d - 1) < 3 for d in diffs)  # lossy codec, but frames in order
