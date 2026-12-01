"""Framing check helpers shared by the Home camera check and the
"Record evaluation clips" developer tool (moved here from app.py)."""

from __future__ import annotations

import cv2

from src import clip_recorder
from src import rules as rules_module
from src.feature_extraction import MIN_VISIBILITY, select_side
from src.feedback import LANDMARK_LABELS, draw_overlay
from src.pose_estimation import get_pose_landmarks_pair

WATCHED_FOR_FRAMING = [13, 14, 15, 16]  # both elbows and wrists: warn if either leaves the frame
PREVIEW_WIDTH = 640


def framing_for_frame(frame, exercise: str):
    """Run pose once on `frame` and check framing on the image-space
    landmarks: the active side's landmarks the exercise's rules need
    must clear the 0.5 visibility gate and be inside the image; any
    elbow/wrist leaving the image is a warning."""
    normalized, _world = get_pose_landmarks_pair(frame)
    required = []
    if normalized is not None:
        side = select_side(normalized)
        required = sorted(side[role] for role in rules_module.required_joint_roles(exercise))
    result = clip_recorder.check_framing(normalized, required, WATCHED_FOR_FRAMING, labels=LANDMARK_LABELS,
                                         min_visibility=MIN_VISIBILITY)
    return result, normalized


def draw_framing_preview(frame, normalized, framing, recording_s: float | None = None):
    """Downscaled preview copy with landmark dots and status text. A
    recorded file never sees this; it gets the raw frames."""
    h, w = frame.shape[:2]
    scale = PREVIEW_WIDTH / w
    preview = cv2.resize(frame, (PREVIEW_WIDTH, int(h * scale)))
    ph, pw = preview.shape[:2]
    if normalized is not None:
        for i in (11, 12, 13, 14, 15, 16, 23, 24):
            x, y, _z, vis = normalized[i]
            bad = vis < MIN_VISIBILITY or i in framing.out_of_frame or i in framing.low_visibility
            cv2.circle(preview, (int(x * pw), int(y * ph)), 5, (0, 0, 220) if bad else (0, 200, 0), -1)
    if recording_s is not None:
        cv2.circle(preview, (pw - 90, 25), 9, (0, 0, 230), -1)
        cv2.putText(preview, f"REC {recording_s:4.0f}s", (pw - 75, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 230), 2, cv2.LINE_AA)
    ok = framing.ready and not framing.out_of_frame
    return draw_overlay(preview, "Framing OK" if ok else "Check framing", True if ok else None)
