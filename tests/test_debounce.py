"""RepDetector's RESTING->MOVING debounce (MOVE_DEBOUNCE_FRAMES) and the
matching process_frame() bookkeeping that keeps the elbow/trunk
parallel buffers aligned with the detector's own angle buffer.
"""

import pytest

from src import pipeline
from src.pipeline import RepDetector, process_frame

BASELINE = 20.0


def calibrated(n: int) -> RepDetector:
    detector = RepDetector(move_debounce_frames=n)
    for _ in range(15):
        detector.update(True, BASELINE, "RIGHT")
    assert detector.state == "RESTING"
    return detector


def test_debounce_must_be_positive():
    with pytest.raises(ValueError):
        RepDetector(move_debounce_frames=0)


def test_default_uses_module_constant(monkeypatch):
    monkeypatch.setattr(pipeline, "MOVE_DEBOUNCE_FRAMES", 4)
    assert RepDetector().move_debounce_frames == 4


def test_n1_starts_moving_on_first_out_of_band_frame():
    detector = calibrated(1)
    detector.update(True, 60.0, "RIGHT")
    assert detector.state == "MOVING"
    assert detector.rep_buffer == [60.0]


def test_short_blip_is_ignored_and_does_not_move_baseline():
    detector = calibrated(3)
    detector.update(True, 60.0, "RIGHT")
    detector.update(True, 62.0, "RIGHT")
    assert detector.state == "RESTING"
    assert len(detector.pending) == 2
    detector.update(True, 21.0, "RIGHT")  # back in band before confirmation
    assert detector.state == "RESTING"
    assert detector.pending == []
    # baseline only saw in-band frames (the 60/62 blip never entered rest_window)
    assert list(detector.rest_window) == [21.0]


def test_confirmed_start_keeps_pending_frames_in_rep_buffer():
    detector = calibrated(3)
    for a in (40.0, 45.0):
        detector.update(True, a, "LEFT")
        assert detector.state == "RESTING"
    detector.update(True, 50.0, "LEFT")
    assert detector.state == "MOVING"
    assert detector.rep_buffer == [40.0, 45.0, 50.0]
    assert detector.side_votes == ["LEFT", "LEFT", "LEFT"]
    assert detector.pending == []


def test_invisible_frame_neither_advances_nor_cancels_pending():
    detector = calibrated(3)
    detector.update(True, 40.0, "RIGHT")
    detector.update(False, None, None)
    assert len(detector.pending) == 1
    detector.update(True, 45.0, "RIGHT")
    assert detector.state == "RESTING"
    detector.update(True, 50.0, "RIGHT")
    assert detector.state == "MOVING"
    assert detector.rep_buffer == [40.0, 45.0, 50.0]


def test_full_rep_with_debounce_completes_with_all_frames():
    detector = calibrated(3)
    angles = [40, 50, 60, 70, 80, 90, 100, 90, 80, 70, 60, 50, 40, 35, 32, 25]
    event, payload = "none", None
    for a in angles:
        event, payload = detector.update(True, float(a), "RIGHT")
    assert event == "rep_complete"
    assert payload["angle_deg"] == [float(a) for a in angles]


# --- process_frame alignment ------------------------------------------------

def _stub_pipeline(monkeypatch, frames):
    """frames: list of (visible, angle, elbow, trunk). Each process_frame
    call consumes one; landmarks passed in are the frame index."""
    def extract_features(landmarks, exercise):
        _vis, angle, _e, _t = frames[landmarks]
        return {"exercise": exercise, "side": "RIGHT", "angle_deg": angle}

    monkeypatch.setattr(pipeline, "select_side", lambda lm: None)
    monkeypatch.setattr(pipeline, "check_confidence",
                        lambda lm, side, ex, roles=None: (frames[lm][0], [] if frames[lm][0] else [13]))
    monkeypatch.setattr(pipeline, "extract_features", extract_features)
    monkeypatch.setattr(pipeline, "compute_elbow_angle", lambda lm: frames[lm][2])
    monkeypatch.setattr(pipeline, "compute_trunk_lean_deg", lambda lm: frames[lm][3])


def test_process_frame_keeps_parallel_buffers_aligned_through_debounce(monkeypatch):
    calib = [(True, BASELINE, 90.0, 1.0)] * 15
    blip = [(True, 60.0, 999.0, 99.0), (True, 21.0, 90.0, 1.0)]  # cancelled start
    rep_angles = [40, 50, 60, 70, 80, 90, 100, 90, 80, 70, 60, 50, 40, 35, 32, 25]
    rep = [(True, float(a), 100.0 + i, float(i)) for i, a in enumerate(rep_angles)]
    rep.insert(1, (False, None, None, None))  # tracking blip during the pending start
    frames = calib + blip + rep
    _stub_pipeline(monkeypatch, frames)

    detector = RepDetector(move_debounce_frames=3)
    parallel = {"elbow": [], "trunk": [], "total_frames": 0}
    payload = None
    for i in range(len(frames)):
        event, pl, _vis, _failed = process_frame(detector, parallel, i, "shoulder_abduction")
        if event == "rep_complete":
            payload = pl
    assert payload is not None
    assert len(payload["angle_deg"]) == len(payload["elbow_angle_deg"]) == len(payload["trunk_lean_deg"])
    assert payload["angle_deg"] == [float(a) for a in rep_angles]
    assert payload["elbow_angle_deg"] == [100.0 + i for i in range(len(rep_angles))]
    assert 999.0 not in payload["elbow_angle_deg"]  # the cancelled blip never leaks in
    # 16 visible + 1 invisible frame inside the rep span
    assert payload["valid_fraction"] == pytest.approx(16 / 17)
