"""Video capture & pose estimation. Output: a 33-tuple landmark list per
frame (MediaPipe's PoseLandmark order), nothing else.

Uses MediaPipe's Tasks API (PoseLandmarker), not the older
mediapipe.solutions.pose API -- the legacy "solutions" module ships no
compiled extension at all in MediaPipe's Windows wheels for Python 3.13
(confirmed: absent in 1.1.1, 1.1.0, 1.0.x and 0.10.35 alike), so it isn't a
version-pin problem, the Tasks API is the only one available here. It's
also the actively-maintained API going forward -- "solutions" is
deprecated upstream, not just broken on this machine.

Needs a pose-landmarker model bundle at models/pose_landmarker_lite.task
(downloaded once from Google's model zoo: https://storage.googleapis.com/
mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/
pose_landmarker_lite.task -- gitignored, not committed, ~5.8MB).

Runs in VIDEO mode (not IMAGE) so MediaPipe reuses temporal context
between frames the way the old solutions API implicitly did for a video
stream -- IMAGE mode re-detects from scratch every call with no tracking
continuity, which would be jitterier for RepDetector's rest-baseline
calibration in app.py.

MediaPipe's PoseLandmarkerResult carries TWO landmark sets per frame:
pose_landmarks (NormalizedLandmark -- x/y each independently divided by
that axis's own frame dimension, landing in roughly [0, 1]) and
pose_world_landmarks (Landmark -- metric meters, hip-centered, NOT
dependent on frame width/height). results/diag_coords.md found that
feeding the normalized set straight into compute_angle() on a non-square
frame is an anisotropic distortion of the real geometry; world
landmarks don't have that problem, so they're the default here
(config/pose.json's "landmark_space" key) -- see get_pose_landmarks().
"""

import json
import os
import sys
import threading
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode

CONFIG_PATH = Path("config/pose.json")
MODEL_VARIANTS = ("lite", "full", "heavy")  # MediaPipe Pose Landmarker (BlazePose) model sizes


def model_variant() -> str:
    """Which Pose Landmarker model to load: the CVPHYSIO_POSE_MODEL
    environment variable if set (for benchmarking one variant without
    editing a tracked file), else config/pose.json's "model", else "lite".
    Every evaluation report records it as pose_model."""
    try:
        configured = json.loads(CONFIG_PATH.read_text()).get("model", "lite")
    except (OSError, ValueError):
        configured = "lite"
    variant = os.environ.get("CVPHYSIO_POSE_MODEL") or configured
    if variant not in MODEL_VARIANTS:
        raise ValueError(f"pose model {variant!r}; must be one of {MODEL_VARIANTS}")
    return variant


MODEL_VARIANT = model_variant()
_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / f"pose_landmarker_{MODEL_VARIANT}.task"
_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    f"pose_landmarker_{MODEL_VARIANT}/float16/latest/pose_landmarker_{MODEL_VARIANT}.task"
)

if not _MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Missing pose-landmarker model bundle at {_MODEL_PATH}. "
        f"Download it from {_MODEL_URL} and save it to that exact path "
        f"(gitignored, not committed -- see docs/laptop_setup.md)."
    )

def _create_landmarker() -> PoseLandmarker:
    return PoseLandmarker.create_from_options(PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(_MODEL_PATH)),
        running_mode=RunningMode.VIDEO,
        min_pose_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ))


_landmarker = _create_landmarker()

_next_timestamp_ms = 0

# One landmarker serves the whole process. Streamlit runs each browser
# session's script in its own thread, so two open tabs (or a page switch
# racing a still-running loop) can call into it at once. MediaPipe's
# VIDEO-mode landmarker is not thread-safe, and the timestamp counter is
# a read-modify-write; unguarded concurrent calls crashed the app with a
# native heap-corruption error (0xC0000374). Every use goes through this.
_lock = threading.RLock()


def reset_tracking() -> None:
    """Start a fresh landmarker with no tracking state, as if this
    process had just started. VIDEO mode carries tracking state from one
    frame to the next, so without this the LAST frames of the previous
    video seed the first frames of the next one: the same clip gave 6
    reps after one clip and 5 after another in the same process
    (rot_eval_fault_smallarc_01.mp4, 2026-12-01). Every script that
    processes several separate videos must call this before each one,
    so each video's result is independent of which videos ran before it.
    A live webcam stream is one continuous video and never needs it."""
    global _landmarker, _next_timestamp_ms
    with _lock:
        _landmarker.close()
        _landmarker = _create_landmarker()
        _next_timestamp_ms = 0

LANDMARK_SPACES = ("world", "normalized")


def load_config() -> dict:
    return json.loads(CONFIG_PATH.read_text())


def get_pose_landmarks_pair(frame) -> tuple[
    list[tuple[float, float, float, float]] | None,
    list[tuple[float, float, float, float]] | None,
]:
    """Run MediaPipe Pose on a BGR frame ONCE and return BOTH landmark
    sets that single inference call produces: (normalized, world).
    normalized is MediaPipe's own NormalizedLandmark set, in image/pixel
    space (kept available for drawing overlays on the frame); world is
    pose_world_landmarks, in metric space. Either side is None if no
    pose was detected. visibility is identical between the two sets for
    the same joint (confirmed empirically on a real frame), so
    confidence gating gives the same answer regardless of which set it
    runs on.
    """
    global _next_timestamp_ms
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    with _lock:
        result = _landmarker.detect_for_video(mp_image, _next_timestamp_ms)
        _next_timestamp_ms += 33  # monotonic tick; VIDEO mode needs increasing values, not real elapsed time

    if not result.pose_landmarks:
        return None, None
    normalized = [(lm.x, lm.y, lm.z, lm.visibility) for lm in result.pose_landmarks[0]]
    world = (
        [(lm.x, lm.y, lm.z, lm.visibility) for lm in result.pose_world_landmarks[0]]
        if result.pose_world_landmarks else None
    )
    return normalized, world


def get_pose_landmarks(frame) -> list[tuple[float, float, float, float]] | None:
    """The single landmark set every existing caller (feature
    extraction, confidence gating) uses -- whichever coordinate space
    config/pose.json's "landmark_space" selects ("world" by default,
    "normalized" to reproduce the pre-this-change behavior). The
    selection happens here, not at the call site, so every caller's own
    code is unchanged. Returns None if no pose was detected, or if the
    selected space wasn't available for this frame (treated the same as
    "no pose detected" -- never silently falls back to the other space).
    """
    landmark_space = load_config().get("landmark_space", "world")
    if landmark_space not in LANDMARK_SPACES:
        raise ValueError(f"config/pose.json landmark_space={landmark_space!r}; must be one of {LANDMARK_SPACES}")
    normalized, world = get_pose_landmarks_pair(frame)
    return world if landmark_space == "world" else normalized


def open_webcam(camera_index: int = 0) -> cv2.VideoCapture:
    """Open the webcam for a live session. On Windows, DirectShow first:
    the default Media Foundation backend took 10-30 s to open on the
    development laptop, DirectShow about 2 s (see
    src/clip_recorder.open_recording_camera). Falls back to the default."""
    capture = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW) if sys.platform == "win32" else None
    if capture is None or not capture.isOpened():
        capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open camera index {camera_index}")
    return capture
