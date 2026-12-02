"""pose_estimation.reset_tracking(): each video must be processed with no
tracking state left over from the previous one, so a clip's result does
not depend on which clips ran before it in the same process."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from src import pose_estimation


def test_reset_gives_new_landmarker_and_restarts_timestamps():
    pose_estimation.get_pose_landmarks_pair(np.zeros((64, 64, 3), dtype=np.uint8))
    before = pose_estimation._landmarker
    assert pose_estimation._next_timestamp_ms > 0
    pose_estimation.reset_tracking()
    assert pose_estimation._landmarker is not before
    assert pose_estimation._next_timestamp_ms == 0
    # still usable afterwards (timestamps restart at 0 on the new instance)
    pose_estimation.get_pose_landmarks_pair(np.zeros((64, 64, 3), dtype=np.uint8))


def _blank_clip(path: Path, n=3):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (64, 64))
    for _ in range(n):
        w.write(np.zeros((64, 64, 3), dtype=np.uint8))
    w.release()


def test_per_video_entry_points_reset_before_each_video(tmp_path, monkeypatch):
    from scripts import check_clip, evaluate_own_clips, landmark_cache

    calls = []
    monkeypatch.setattr(pose_estimation, "reset_tracking", lambda: calls.append("reset"))
    monkeypatch.setattr(landmark_cache, "reset_tracking", lambda: calls.append("reset"))
    clip = tmp_path / "abd_eval_correct_01.mp4"
    _blank_clip(clip)

    evaluate_own_clips.process_clip_reps(clip, "shoulder_abduction")
    check_clip.gather_stats(clip, "shoulder_abduction")
    landmark_cache.build_cache(clip)
    assert calls == ["reset"] * 3


def test_cache_key_includes_format_version(tmp_path, monkeypatch):
    """Entries built before per-video resets must not be reused."""
    from scripts import landmark_cache

    clip = tmp_path / "v.mp4"
    clip.write_bytes(b"x")
    key = landmark_cache.cache_key(clip)
    monkeypatch.setattr(landmark_cache, "CACHE_FORMAT", "something-else")
    assert landmark_cache.cache_key(clip) != key


ORDER_CLIPS = [Path("data/recordings/demo/rot_eval_fault_elbow_01.mp4"),
               Path("data/recordings/demo/rot_eval_fault_smallarc_01.mp4")]


@pytest.mark.skipif(not all(p.exists() for p in ORDER_CLIPS),
                    reason="needs the gitignored own-clip recordings")
def test_result_independent_of_previous_clip():
    """Before the fix, rot_eval_fault_smallarc_01 gave 6 reps when run
    first and 5 when run after rot_eval_fault_elbow_01."""
    from scripts.evaluate_own_clips import process_clip_reps

    elbow, smallarc = ORDER_CLIPS
    first = len(process_clip_reps(smallarc, "shoulder_rotation")[0])
    process_clip_reps(elbow, "shoulder_rotation")
    again = len(process_clip_reps(smallarc, "shoulder_rotation")[0])
    assert first == again


def test_concurrent_calls_are_serialised():
    """Two Streamlit sessions = two threads on one landmarker. With the
    lock, concurrent detection and resets neither raise nor reuse a
    timestamp (VIDEO mode rejects non-increasing timestamps)."""
    import threading

    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    errors = []

    def worker(reset_every):
        try:
            for i in range(30):
                pose_estimation.get_pose_landmarks_pair(frame)
                if reset_every and i % reset_every == 0:
                    pose_estimation.reset_tracking()
        except Exception as exc:  # pragma: no cover - the assertion reports it
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(r,)) for r in (0, 0, 10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []


def test_model_variant_selection(monkeypatch):
    """CVPHYSIO_POSE_MODEL overrides config/pose.json; unknown names are refused."""
    monkeypatch.setenv("CVPHYSIO_POSE_MODEL", "heavy")
    assert pose_estimation.model_variant() == "heavy"
    monkeypatch.setenv("CVPHYSIO_POSE_MODEL", "huge")
    with pytest.raises(ValueError):
        pose_estimation.model_variant()
    monkeypatch.delenv("CVPHYSIO_POSE_MODEL")
    assert pose_estimation.model_variant() == "lite"  # the shipped default
    assert pose_estimation.MODEL_VARIANT in pose_estimation.MODEL_VARIANTS
