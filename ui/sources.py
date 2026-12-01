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

import tempfile
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import streamlit as st

from src import pose_estimation

RECORDINGS_DIR = Path("data/recordings")
UPLOAD_DIR = Path(tempfile.gettempdir()) / "cvphysio_uploads"
WEBCAM, CLIP = "Webcam", "Recorded clip"


@dataclass(frozen=True)
class SourceSpec:
    kind: str                 # WEBCAM or CLIP
    path: Path | None = None  # the clip, for CLIP

    @property
    def label(self) -> str:
        """What the session log records as its input: "webcam" or "replay:<file>"."""
        return "webcam" if self.kind == WEBCAM else f"replay:{self.path.name}"


def recorded_clips(recordings_dir: Path = RECORDINGS_DIR) -> list[Path]:
    """Every .mp4 under data/recordings/<subject>/, sorted by subject then name."""
    return sorted(recordings_dir.glob("*/*.mp4")) if recordings_dir.exists() else []


def source_picker(key: str, disabled: bool) -> SourceSpec | None:
    """Webcam / recorded-clip selector. Returns None when "Recorded clip"
    is chosen but no clip is picked yet."""
    kind = st.segmented_control("Input", [WEBCAM, CLIP], default=WEBCAM, key=f"{key}_kind", disabled=disabled)
    if kind != CLIP:
        return SourceSpec(WEBCAM)
    clips = recorded_clips()
    c1, c2 = st.columns([3, 2])
    chosen = c1.selectbox("Recording", clips, index=None, key=f"{key}_clip", disabled=disabled,
                          placeholder="Choose a recorded clip" if clips else "No clips under data/recordings/",
                          format_func=lambda p: f"{p.parent.name} / {p.name}")
    upload = c2.file_uploader("…or upload an .mp4", type=["mp4"], key=f"{key}_upload", disabled=disabled)
    if upload is not None:
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        path = UPLOAD_DIR / Path(upload.name).name
        if not path.exists() or path.stat().st_size != upload.size:
            path.write_bytes(upload.getbuffer())
        return SourceSpec(CLIP, path)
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
