"""src/clip_qc.assess() on synthetic stats, and scripts/check_clip.py end
to end on a synthetic (person-free) video."""

import json

import cv2
import numpy as np

from src import clip_qc


def good_stats(n_reps=10, **over):
    stats = {
        "n_frames": 900, "video_fps": 30.0, "width": 1280, "height": 720,
        "frames_with_pose": 900, "frames_visible": 880, "calibrated": True, "calibration_hint": None,
        "reps": [{"valid_fraction": 0.98, "end_frame": 80 * (i + 1)} for i in range(n_reps)],
        "discards": [], "header_fps": 30.0, "measured_fps": 30.1, "dropped_frames": 0,
    }
    stats.update(over)
    return stats


def test_clean_clip_is_ok():
    r = clip_qc.assess(good_stats(), "eval", "correct", 10, 0.7)
    assert r["verdict"] == "ok" and not r["problems"] and not r["warnings"]


def test_dropped_frames_and_fps_mismatch_need_rerecord():
    r = clip_qc.assess(good_stats(dropped_frames=12), "eval", "correct", 10, 0.7)
    assert r["verdict"] == "re-record"
    r = clip_qc.assess(good_stats(measured_fps=15.0), "eval", "correct", 10, 0.7)
    assert r["verdict"] == "re-record" and "wrong speed" in r["problems"][0]


def test_no_still_start_needs_rerecord():
    r = clip_qc.assess(good_stats(n_reps=0, calibrated=False), "eval", "fault_fast", 5, 0.7)
    assert r["verdict"] == "re-record"
    assert any("still start" in p for p in r["problems"])


def test_poor_visibility_needs_rerecord():
    r = clip_qc.assess(good_stats(frames_visible=300), "eval", "correct", 10, 0.7)
    assert r["verdict"] == "re-record"
    reps = [{"valid_fraction": 0.5, "end_frame": 100}] + good_stats(9)["reps"]
    r = clip_qc.assess(good_stats(reps=reps), "eval", "correct", 10, 0.7)
    assert any("too few clearly visible" in p for p in r["problems"])


def test_reference_needs_three_reps():
    r = clip_qc.assess(good_stats(n_reps=2), "reference", "correct", 3, 0.7)
    assert r["verdict"] == "re-record"
    r = clip_qc.assess(good_stats(n_reps=3), "reference", "correct", 3, 0.7)
    assert r["verdict"] == "ok"


def test_rep_miscount_on_eval_is_only_a_warning():
    """Re-recording on a miscount would bias the rep-count metric."""
    r = clip_qc.assess(good_stats(n_reps=8), "eval", "correct", 10, 0.7)
    assert r["verdict"] == "check" and "keep the clip" in r["warnings"][0]


def test_scorer_result_never_affects_verdict():
    """assess() takes no scoring input at all -- a fault clip and a correct
    clip with identical recording stats get the same verdict."""
    a = clip_qc.assess(good_stats(n_reps=5), "eval", "fault_lowarm", 5, 0.7)
    b = clip_qc.assess(good_stats(n_reps=5), "eval", "correct", 5, 0.7)
    assert a["verdict"] == b["verdict"] == "ok"


def test_trailing_discard_ignored_mid_discard_warned():
    trailing = clip_qc.assess(good_stats(discards=[{"reason_code": "lost_tracking", "frame": 899}]),
                              "eval", "correct", 10, 0.7)
    assert trailing["verdict"] == "ok"
    mid = clip_qc.assess(good_stats(discards=[{"reason_code": "too_short", "frame": 200}]),
                         "eval", "correct", 10, 0.7)
    assert mid["verdict"] == "check"


def test_empty_file():
    assert clip_qc.assess({"n_frames": 0}, "eval", "correct", 10, 0.7)["verdict"] == "re-record"


def test_spoken_summary_per_verdict():
    for v in ("ok", "check", "re-record"):
        assert clip_qc.spoken_summary({"verdict": v})


def test_check_clip_script_on_person_free_video(tmp_path):
    """Real decode + real MediaPipe on 40 blank frames: nobody in view, so
    the check must say re-record, and the JSON lands next to the clip."""
    from scripts import check_clip

    clip = tmp_path / "abd_eval_correct_01.mp4"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (320, 240))
    for _ in range(40):
        writer.write(np.full((240, 320, 3), 128, dtype=np.uint8))
    writer.release()

    result = check_clip.main([str(clip), "--exercise", "shoulder_abduction", "--role", "eval",
                              "--intended", "correct", "--expected-reps", "10",
                              "--header-fps", "30", "--measured-fps", "30", "--dropped-frames", "0"])
    saved = json.loads(clip_qc.qc_path_for(clip).read_text())
    assert saved["verdict"] == result["verdict"] == "re-record"
    assert saved["stats"]["n_frames"] == 40
    assert saved["stats"]["frames_with_pose"] == 0
    assert saved["spoken"]


def test_load_result_ignores_stale_result(tmp_path):
    import os
    clip = tmp_path / "c.mp4"
    clip.write_bytes(b"x")
    assert clip_qc.load_result(clip) is None
    clip_qc.qc_path_for(clip).write_text('{"verdict": "ok"}')
    assert clip_qc.load_result(clip)["verdict"] == "ok"
    later = clip.stat().st_mtime + 10
    os.utime(clip, (later, later))  # clip re-recorded after the check
    assert clip_qc.load_result(clip) is None


def test_low_fps_is_a_warning():
    r = clip_qc.assess(good_stats(video_fps=16.6, header_fps=16.6, measured_fps=16.6), "eval", "correct", 10, 0.7)
    assert r["verdict"] == "check" and "16.6 fps" in r["warnings"][0]
    assert clip_qc.assess(good_stats(video_fps=29.0), "eval", "correct", 10, 0.7)["verdict"] == "ok"


def test_start_position_must_match_reference():
    ok = clip_qc.assess(good_stats(rest_deg=150.0), "calibration", "correct", 10, 0.7, reference_rest_deg=145.0)
    assert ok["verdict"] == "ok" and any("start position 150" in f for f in ok["facts"])
    bad = clip_qc.assess(good_stats(rest_deg=152.0), "calibration", "correct", 10, 0.7, reference_rest_deg=90.0)
    assert bad["verdict"] == "re-record" and any("start position" in p for p in bad["problems"])
    # the reference itself, or no reference checked yet: nothing to compare
    assert clip_qc.assess(good_stats(rest_deg=90.0), "reference", "correct", 10, 0.7,
                          reference_rest_deg=150.0)["verdict"] == "ok"
    assert clip_qc.assess(good_stats(rest_deg=90.0), "eval", "correct", 10, 0.7)["verdict"] == "ok"
