"""scripts/ingest_friend_clips.py: file-name matching, 30 fps resampling,
and an end-to-end ingest of a small synthetic video (--no-qc, so no
MediaPipe)."""

import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import ingest_friend_clips as ing  # noqa: E402


@pytest.mark.parametrize("name, exercise, key", [
    ("abd-reference.mp4", "shoulder_abduction", "reference_correct"),
    ("ABD Calibration.MOV", "shoulder_abduction", "calibration_correct"),
    ("abd_correct.mp4", "shoulder_abduction", "eval_correct"),
    ("abd-lean.mov", "shoulder_abduction", "eval_fault_trunk"),
    ("abd-trunk.mp4", "shoulder_abduction", "eval_fault_trunk"),
    ("abd-lowarm.mp4", "shoulder_abduction", "eval_fault_lowarm"),
    ("rot-smallarc.mp4", "shoulder_rotation", "eval_fault_smallarc"),
    ("rot-elbow.m4v", "shoulder_rotation", "eval_fault_elbow"),
    ("rot_eval_fault_fast_01.mp4", "shoulder_rotation", "eval_fault_fast"),
    ("abd_reference_correct.mp4", "shoulder_abduction", "reference_correct"),
])
def test_match_shot_accepts_guide_and_protocol_names(name, exercise, key):
    ex, shot = ing.match_shot(name)
    assert (ex, shot.key) == (exercise, key)


@pytest.mark.parametrize("name", [
    "holiday.mp4", "abd.mp4", "abd-smallarc.mp4",  # smallarc is rotation-only
    "rot-lowarm.mp4", "squat-correct.mp4", "abd-lean-2.mp4",
])
def test_match_shot_rejects_unknown_names(name):
    assert ing.match_shot(name) is None


def test_resample_60_to_30_takes_every_other_frame():
    stamps = [i / 60 for i in range(121)]  # 2 s
    idx = ing.resample_indices(stamps, 30.0)
    assert len(idx) == 61
    assert idx[:4] == [0, 2, 4, 6]
    assert idx[-1] == 120


def test_resample_30_to_30_is_identity_and_24_repeats_frames():
    assert ing.resample_indices([i / 30 for i in range(31)], 30.0) == list(range(31))
    idx = ing.resample_indices([i / 24 for i in range(25)], 30.0)  # 1 s at 24 fps
    assert len(idx) == 31
    assert idx == sorted(idx) and idx[-1] == 24


def test_resample_variable_frame_rate_follows_timestamps():
    # a 0.5 s stall in the middle: output keeps showing the last frame before it
    stamps = [0.0, 1 / 30, 2 / 30, 2 / 30 + 0.5, 2 / 30 + 0.5 + 1 / 30]
    idx = ing.resample_indices(stamps, 30.0)
    assert idx[0:3] == [0, 1, 2]
    assert all(i == 2 for i in idx[3:17])  # held through the stall
    assert idx[-1] == 4


def _write_video(path: Path, fps: float, n: int, size=(160, 120)):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert writer.isOpened()
    for i in range(n):
        frame = np.full((size[1], size[0], 3), i % 256, dtype=np.uint8)
        writer.write(frame)
    writer.release()


def test_end_to_end_ingest_converts_to_30fps_and_writes_manifest(tmp_path):
    src = tmp_path / "in"
    src.mkdir()
    _write_video(src / "abd-fast.mp4", 60.0, 120)  # 2 s at 60 fps
    (src / "readme.txt").write_text("not a video")
    (src / "random.mp4").write_bytes(b"")
    rec, manifest = tmp_path / "rec", tmp_path / "manifest.csv"

    results = ing.main([str(src), "--subject", "Friend 2", "--recordings-dir", str(rec),
                        "--manifest", str(manifest), "--no-qc"])

    assert len(results) == 1
    assert results[0]["facts"]["copied"] is False
    out = rec / "Friend_2" / "abd_eval_fault_fast_01.mp4"
    assert out.exists()
    cap = cv2.VideoCapture(str(out))
    assert cap.get(cv2.CAP_PROP_FPS) == pytest.approx(30.0)
    n_out = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    assert 58 <= n_out <= 61
    rows = list(csv.DictReader(manifest.open()))
    assert len(rows) == 1
    row = rows[0]
    assert (row["role"], row["intended"], row["expected_reps"], row["subject"], row["exercise"]) == (
        "eval", "fault_fast", "5", "Friend_2", "shoulder_abduction")
    assert "ingested from abd-fast.mp4" in row["notes"] and "resampled to 30 fps" in row["notes"]

    # re-ingesting replaces the row instead of duplicating it
    ing.main([str(src), "--subject", "Friend 2", "--recordings-dir", str(rec),
              "--manifest", str(manifest), "--no-qc"])
    assert len(list(csv.DictReader(manifest.open()))) == 1


def test_duplicate_shot_names_keep_the_first(tmp_path):
    for name in ("abd-lean.mp4", "abd-trunk.mov"):
        (tmp_path / name).write_bytes(b"x")
    matched, skipped = ing.plan(tmp_path)
    assert [m[0].name for m in matched] == ["abd-lean.mp4"]
    assert skipped[0][0].name == "abd-trunk.mov" and "duplicate" in skipped[0][1]


def test_dry_run_writes_nothing(tmp_path):
    src = tmp_path / "in"
    src.mkdir()
    _write_video(src / "rot-correct.mp4", 30.0, 10)
    rec, manifest = tmp_path / "rec", tmp_path / "manifest.csv"
    ing.main([str(src), "--subject", "s02", "--recordings-dir", str(rec),
              "--manifest", str(manifest), "--dry-run"])
    assert not rec.exists() and not manifest.exists()


def test_steady_30fps_mp4_is_copied_byte_for_byte(tmp_path):
    src = tmp_path / "in"
    src.mkdir()
    _write_video(src / "rot-correct.mp4", 30.0, 60)
    rec, manifest = tmp_path / "rec", tmp_path / "manifest.csv"
    results = ing.main([str(src), "--subject", "s02", "--recordings-dir", str(rec),
                        "--manifest", str(manifest), "--no-qc"])
    out = rec / "s02" / "rot_eval_correct_01.mp4"
    assert results[0]["facts"]["copied"] is True
    assert out.read_bytes() == (src / "rot-correct.mp4").read_bytes()
    assert "copied unchanged" in list(csv.DictReader(manifest.open()))[0]["notes"]


def test_is_steady_target_rate():
    steady = [i / 30 for i in range(90)]
    assert ing.is_steady_target_rate(steady, 30.0)
    assert not ing.is_steady_target_rate([i / 60 for i in range(90)], 60.0)
    stalled = steady[:45] + [t + 0.2 for t in steady[45:]]
    assert not ing.is_steady_target_rate(stalled, 30.0)
    assert not ing.is_steady_target_rate(steady, 29.0)  # header disagrees
