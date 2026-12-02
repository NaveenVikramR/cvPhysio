"""Where a live page's frames come from: the webcam, or a recorded clip
replayed as if it were live (for demos without a usable camera, and for
checking a patient's own recordings). Rendering/plumbing only.

Timing differs by source and matters for scoring: a webcam frame is
timestamped with the real clock; a clip frame with frame_index / the
video's own fps, the same convention as scripts/evaluate_own_clips.py
and app.py's headless --video mode. A replay is paced to real time so it
looks live, but its timestamps never depend on how fast frames were
processed. Every frame is used; none is skipped.
"""

from __future__ import annotations

import re
import tempfile
import time
import uuid
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import streamlit as st

from src import pose_estimation

RECORDINGS_DIR = Path("data/recordings")
UPLOAD_DIR = Path(tempfile.gettempdir()) / "cvphysio_uploads"
WEBCAM, CLIP = "Webcam", "Recorded clip"
VIDEO_TYPES = ["mp4", "mov", "m4v"]  # phones (iPhone: .mov) included; OpenCV/FFmpeg reads all three


@dataclass(frozen=True)
class SourceSpec:
    kind: str                 # WEBCAM or CLIP
    path: Path | None = None  # the clip, for CLIP (an upload: its unique stored copy)
    name: str | None = None   # the clip's original file name, when it differs from path's

    @property
    def display_name(self) -> str:
        return self.name or (self.path.name if self.path else "")

    @property
    def label(self) -> str:
        """What the session log records as its input: "webcam" or
        "replay:<original file name>" (labels are read from that name)."""
        return "webcam" if self.kind == WEBCAM else f"replay:{self.display_name}"


def recorded_clips(recordings_dir: Path = RECORDINGS_DIR) -> list[Path]:
    """Every video under data/recordings/<subject>/, sorted by subject then name."""
    if not recordings_dir.exists():
        return []
    return sorted(p for p in recordings_dir.glob("*/*") if p.suffix.lower().lstrip(".") in VIDEO_TYPES)


def safe_name(name: str) -> str:
    """The upload's own file name, stripped of any path and odd characters."""
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).name).strip("._") or "clip"
    return stem[-80:]


def store_upload(upload, upload_dir: Path = UPLOAD_DIR) -> tuple[Path, str]:
    """Save an uploaded file under a unique name (two visitors uploading
    the same file name never overwrite each other) and return (stored
    path, original name). Remembered per browser session, so Streamlit's
    reruns don't write it again."""
    stored = st.session_state.setdefault("_stored_uploads", {})
    key = getattr(upload, "file_id", None) or f"{upload.name}:{upload.size}"
    if key in stored and Path(stored[key]).exists():
        return Path(stored[key]), safe_name(upload.name)
    upload_dir.mkdir(parents=True, exist_ok=True)
    path = upload_dir / f"{uuid.uuid4().hex[:12]}_{safe_name(upload.name)}"
    path.write_bytes(upload.getbuffer())
    stored[key] = str(path)
    return path, safe_name(upload.name)


def source_picker(key: str, disabled: bool, guest: bool = False) -> SourceSpec | None:
    """Webcam / recorded-clip selector. Returns None when "Recorded clip"
    is chosen but no clip is picked yet. In guest mode (a remote visitor)
    only an upload is offered: the webcam would be the host's, and the
    host's recordings are private."""
    if guest:
        upload = st.file_uploader("Upload a video of your exercise (.mp4, .mov, .m4v)", type=VIDEO_TYPES,
                                  key=f"{key}_upload", disabled=disabled,
                                  help="Film yourself from the front, whole upper body and both arms in view.")
        if upload is None:
            return None
        path, name = store_upload(upload)
        return SourceSpec(CLIP, path, name)
    kind = st.segmented_control("Input", [WEBCAM, CLIP], default=WEBCAM, key=f"{key}_kind", disabled=disabled)
    if kind != CLIP:
        return SourceSpec(WEBCAM)
    clips = recorded_clips()
    c1, c2 = st.columns([3, 2])
    chosen = c1.selectbox("Recording", clips, index=None, key=f"{key}_clip", disabled=disabled,
                          placeholder="Choose a recorded clip" if clips else "No clips under data/recordings/",
                          format_func=lambda p: f"{p.parent.name} / {p.name}")
    upload = c2.file_uploader("…or upload a video", type=VIDEO_TYPES, key=f"{key}_upload", disabled=disabled)
    if upload is not None:
        path, name = store_upload(upload)
        return SourceSpec(CLIP, path, name)
    return SourceSpec(CLIP, chosen) if chosen is not None else None


def open_source(spec: SourceSpec) -> tuple[cv2.VideoCapture, float, bool]:
    """(capture, fps, live). Raises RuntimeError if it can't be opened."""
    if spec.kind == WEBCAM:
        capture = pose_estimation.open_webcam()
        reported = capture.get(cv2.CAP_PROP_FPS)
        # DirectShow reports -1 (truthy!) for many webcams, so never use a
        # non-positive value; this nominal rate is only for the log --
        # scoring uses FrameClock.rate(), measured from the frames.
        return capture, reported if reported and reported > 0 else 30.0, True
    capture = cv2.VideoCapture(str(spec.path))
    if not capture.isOpened():
        raise RuntimeError(f"could not open {spec.path.name}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        capture.release()
        raise RuntimeError(f"{spec.path.name} reports no frame rate, so its timing can't be trusted")
    return capture, fps, False


class FrameClock:
    """Timestamps for the scorer, real-time pacing for replays, and the
    frame rate to score with (rate())."""

    RATE_WINDOW = 90  # frames (~3 s) for the live rate estimate
    MIN_FRAMES_FOR_RATE = 10

    def __init__(self, fps: float, live: bool):
        self.fps, self.live = fps, live
        self.index = 0
        self._start = time.monotonic()
        self._recent = deque(maxlen=self.RATE_WINDOW)

    def next(self) -> float:
        """Call once per frame read; returns that frame's timestamp (s)."""
        if self.live:
            now = time.monotonic()
            self._recent.append(now)
            return now
        t = self.index / self.fps
        self.index += 1
        delay = self._start + t - time.monotonic()
        if delay > 0:
            time.sleep(delay)  # show the replay at its own speed, never faster
        return t

    def rate(self) -> float:
        """Frames per second to convert a rep's frame count into seconds.
        Clip: the video's own fps. Live: the measured rate at which frames
        were read and processed over the last ~3 s, since every frame read
        is processed once (a webcam's reported fps is often wrong or -1,
        and processing can run slower than the camera)."""
        if not self.live:
            return self.fps
        if len(self._recent) >= self.MIN_FRAMES_FOR_RATE and self._recent[-1] > self._recent[0]:
            return (len(self._recent) - 1) / (self._recent[-1] - self._recent[0])
        return self.fps
