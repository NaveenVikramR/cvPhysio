"""Recording our own evaluation clips (docs/recording_protocol.md) from a
live camera, for scripts/evaluate_own_clips.py.

Used only by app.py's "Record evaluation clips" mode. No Streamlit, no
MediaPipe, no imports from the scoring modules: the caller passes in
landmarks and landmark indices, so this module stays independent of
pose_estimation/feature_extraction/rules.

Main parts:
- SHOT_LISTS: the per-exercise shot list (role, intended label, reps,
  plain instruction, expected rule for fault clips). It is the single
  source of the fault -> expected-rule mapping that scripts/
  evaluate_own_clips.py uses (fault_to_rule()).
- clip_path(): filenames per docs/recording_protocol.md, one folder
  per subject under data/recordings/.
- check_framing(): the pre-recording framing check.
- upsert_manifest_row(): adds or replaces a row in data/own_manifest.csv.
- ClipRecorder: a background thread reads EVERY frame the camera
  delivers and, while recording, hands it to a second writer thread.
  The UI loop only peeks at the latest frame, so slow preview or pose
  inference never drops frames from the file. Without this, the file
  would hold fewer frames than real time and every tempo number derived
  from it would be wrong.
"""

from __future__ import annotations

import csv
import queue
import re
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2

RECORDINGS_DIR = Path("data/recordings")
MANIFEST_PATH = Path("data/own_manifest.csv")
# The columns scripts/evaluate_own_clips.py reads (clip, role, intended,
# expected_reps), plus subject/notes (protocol metadata) and exercise
# (lets one manifest hold both exercises' clips).
MANIFEST_COLUMNS = ["clip", "role", "intended", "expected_reps", "subject", "exercise", "notes"]

TARGET_WIDTH, TARGET_HEIGHT, TARGET_FPS = 1920, 1080, 30.0
# A file whose real frame rate differs from its header by more than this
# fraction plays back at the wrong speed, which skews tempo.
FPS_MISMATCH_FRAC = 0.03

EXERCISE_PREFIX = {"shoulder_abduction": "abd", "shoulder_rotation": "rot"}


@dataclass(frozen=True)
class Shot:
    role: str            # reference | calibration | eval
    intended: str        # correct | fault_*
    reps: int
    instruction: str
    expected_rule: str | None = None  # the rule a fault clip should fail

    @property
    def key(self) -> str:
        return f"{self.role}_{self.intended}"


_ABD_CORRECT = ("Stand facing the camera, arm relaxed at your side. Raise it out sideways, "
                "elbow straight, up to about shoulder height or a little above, then lower it "
                "slowly. Keep your torso upright. About 2-3 seconds per rep.")
_ROT_CORRECT = ("Stand facing the camera. Keep the upper arm out to the side at shoulder height "
                "with the elbow bent at a right angle. Rotate the forearm forward and down "
                "through a comfortable full arc and back up, keeping the elbow bent and your "
                "torso upright. About 2-3 seconds per rep.")
# Every rotation clip starts from, and returns to, the same rest position. The
# rep detector measures each rep against the angle held still at the start;
# clips started from different positions are not comparable (own clips: the
# reference started forearm-midway, the calibration forearm-up, so their reps
# differed by ~50% and the derived tempo tolerance came out at 0.77).
_ROT_START = ("START POSITION: forearm pointing straight up, held still for about 1 s before the "
              "first rep, and back to it after every rep. ")

SHOT_LISTS: dict[str, list[Shot]] = {
    "shoulder_abduction": [
        Shot("reference", "correct", 3, f"3 reps, your best form. {_ABD_CORRECT} "
             "This becomes the reference every other clip is scored against."),
        Shot("calibration", "correct", 8, f"8 reps, normal correct form. {_ABD_CORRECT}"),
        Shot("eval", "correct", 10, f"10 reps, normal correct form. {_ABD_CORRECT}"),
        Shot("eval", "fault_lowarm", 5, "5 reps, deliberately raise your arm only to about "
             "chest height, well short of shoulder height. Everything else normal.", "peak_angle"),
        Shot("eval", "fault_trunk", 5, "5 reps, deliberately lean your torso to the side, away "
             "from the raised arm, as you lift it. Arm height normal.", "trunk_lean"),
        Shot("eval", "fault_elbow", 5, "5 reps, deliberately bend your elbow clearly (about a "
             "right angle) while raising the arm. Arm height normal.", "elbow_straight"),
        Shot("eval", "fault_fast", 5, "5 reps, deliberately rushed: each rep up and down in "
             "under a second. Keep the range normal, but go fast.", "tempo"),
    ],
    "shoulder_rotation": [
        Shot("reference", "correct", 3, f"3 reps, your best form. {_ROT_CORRECT} "
             "This becomes the reference every other clip is scored against."),
        Shot("calibration", "correct", 8, f"8 reps, normal correct form. {_ROT_CORRECT}"),
        Shot("eval", "correct", 10, f"10 reps, normal correct form. {_ROT_CORRECT}"),
        Shot("eval", "fault_smallarc", 5, "5 reps, deliberately rotate the forearm through only a "
             "small arc, about a third of your normal range. Everything else normal.",
             "rotation_range"),
        Shot("eval", "fault_elbow", 5, "5 reps, deliberately let the elbow open up (straighten "
             "well past a right angle) during the rotation.", "elbow_bent"),
        Shot("eval", "fault_trunk", 5, "5 reps, deliberately lean your torso to the side as you "
             "rotate. Arc normal.", "trunk_lean"),
        Shot("eval", "fault_fast", 5, "5 reps, deliberately rushed: each rotation up and down in "
             "under a second. Keep the arc normal, but go fast.", "tempo"),
    ],
}



# Prefix every rotation instruction with the shared start position.
SHOT_LISTS["shoulder_rotation"] = [
    Shot(shot.role, shot.intended, shot.reps, _ROT_START + shot.instruction, shot.expected_rule)
    for shot in SHOT_LISTS["shoulder_rotation"]
]
def shot_list(exercise: str) -> list[Shot]:
    if exercise not in SHOT_LISTS:
        raise ValueError(f"No shot list for exercise {exercise!r}; must be one of {list(SHOT_LISTS)}")
    return SHOT_LISTS[exercise]


def fault_to_rule(exercise: str) -> dict[str, str]:
    """{intended fault label: rule id it is expected to fail}."""
    return {s.intended: s.expected_rule for s in shot_list(exercise) if s.expected_rule}


def sanitize_subject(subject: str) -> str:
    """Subject id safe to use as a folder name: letters, digits, - and _."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", subject.strip()).strip("_")
    if not cleaned:
        raise ValueError("Subject id must contain at least one letter or digit")
    return cleaned


def clip_filename(exercise: str, shot: Shot, index: int = 1) -> str:
    """docs/recording_protocol.md: <prefix>_<role>_<intended>_<nn>.mp4."""
    return f"{EXERCISE_PREFIX[exercise]}_{shot.role}_{shot.intended}_{index:02d}.mp4"


def clip_path(exercise: str, subject: str, shot: Shot, index: int = 1,
              recordings_dir: Path = RECORDINGS_DIR) -> Path:
    """data/recordings/<subject>/<filename>. The subject folder keeps two
    subjects' clips, which share filenames, apart."""
    return Path(recordings_dir) / sanitize_subject(subject) / clip_filename(exercise, shot, index)


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------

def read_manifest_rows(path: Path = MANIFEST_PATH) -> list[dict]:
    if not Path(path).exists():
        return []
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def upsert_manifest_row(row: dict, path: Path = MANIFEST_PATH) -> None:
    """Add `row`, or replace the existing row with the same `clip` (a
    re-record). Other rows and any extra columns already in the file are
    kept. Written to a temp file and then renamed, so an interrupted
    write never leaves a half-written manifest."""
    path = Path(path)
    rows = read_manifest_rows(path)
    columns = list(MANIFEST_COLUMNS)
    for existing in rows:
        for col in existing:
            if col not in columns:
                columns.append(col)
    for col in row:
        if col not in columns:
            columns.append(col)
    rows = [r for r in rows if r.get("clip") != row["clip"]]
    rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow({c: r.get(c, "") for c in columns})
    tmp.replace(path)


def manifest_row(exercise: str, subject: str, shot: Shot, clip: Path, notes: str = "") -> dict:
    return {
        "clip": Path(clip).as_posix(), "role": shot.role, "intended": shot.intended,
        "expected_reps": str(shot.reps), "subject": sanitize_subject(subject),
        "exercise": exercise, "notes": notes,
    }


def recorded_shot_keys(exercise: str, subject: str, path: Path = MANIFEST_PATH) -> set[str]:
    """Shot.key of each shot that has a manifest row for this exercise and
    subject AND whose video file still exists."""
    subject = sanitize_subject(subject)
    done = set()
    for r in read_manifest_rows(path):
        if r.get("exercise") == exercise and r.get("subject") == subject and Path(r["clip"]).exists():
            done.add(f"{r['role']}_{r['intended']}")
    return done


# ---------------------------------------------------------------------------
# Framing check and camera-format helpers
# ---------------------------------------------------------------------------

@dataclass
class FramingResult:
    ready: bool                 # OK to start recording
    person_found: bool
    low_visibility: list[int]   # required landmarks below the visibility threshold
    out_of_frame: list[int]     # watched landmarks (wrists/elbows) outside the image
    message: str


def check_framing(normalized_landmarks, required_indices, watch_indices,
                  labels: dict[int, str] | None = None, min_visibility: float = 0.5,
                  margin: float = 0.02) -> FramingResult:
    """normalized_landmarks: MediaPipe's image-space landmarks, (x, y, z,
    visibility) with x/y in [0, 1] inside the image, or None (no person).
    Not ready if any required landmark's visibility < min_visibility (the
    same 0.5 gate the scorer uses) or lies outside the image; a watched
    landmark (wrists, elbows) outside the image, or within `margin` of an
    edge, gives a warning."""
    labels = labels or {}

    def name(i: int) -> str:
        return labels.get(i, f"landmark {i}")

    if normalized_landmarks is None:
        return FramingResult(False, False, [], [], "No person detected. Step into the frame.")

    def outside(i: int) -> bool:
        x, y = normalized_landmarks[i][0], normalized_landmarks[i][1]
        return not (margin <= x <= 1 - margin and margin <= y <= 1 - margin)

    low = [i for i in required_indices if normalized_landmarks[i][3] < min_visibility]
    out = sorted({i for i in list(watch_indices) + list(required_indices) if outside(i)})
    ready = not low and not any(i in out for i in required_indices)
    parts = []
    if low:
        parts.append("Can't clearly see your " + ", ".join(name(i) for i in low) + ".")
    if out:
        parts.append("Out of frame or at the edge: " + ", ".join(name(i) for i in out)
                     + ". Step back or re-aim the camera.")
    message = " ".join(parts) if parts else "Framing OK."
    return FramingResult(ready, True, low, out, message)


def configure_capture(capture, width: int = TARGET_WIDTH, height: int = TARGET_HEIGHT,
                      fps: float = TARGET_FPS) -> dict:
    """Ask the camera for width x height @ fps (MJPG, which most USB
    webcams need to reach 1080p30) and return what it actually reports.
    The camera may ignore any of these."""
    capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    capture.set(cv2.CAP_PROP_FPS, fps)
    return {
        "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps_reported": float(capture.get(cv2.CAP_PROP_FPS) or 0.0),
    }


def open_recording_camera(index: int = 0):
    """Open camera `index` and request 1080p/30. On Windows this uses
    DirectShow: on the development laptop, the default (MSMF) backend
    took 26-29 s to open after a 1080p request, against about 2 s for
    DirectShow, with the same resulting format. Returns (capture, info
    dict from configure_capture())."""
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    capture = cv2.VideoCapture(index, backend)
    if not capture.isOpened():
        capture = cv2.VideoCapture(index)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open camera index {index}")
    return capture, configure_capture(capture)


def format_warning(width: int, height: int, fps: float | None) -> str | None:
    """None if the format matches the protocol's 1080p/30, else a plain
    explanation of what differs."""
    problems = []
    if (width, height) != (TARGET_WIDTH, TARGET_HEIGHT):
        problems.append(f"resolution is {width}x{height}, not {TARGET_WIDTH}x{TARGET_HEIGHT}")
    if fps is not None and abs(fps - TARGET_FPS) / TARGET_FPS > FPS_MISMATCH_FRAC:
        problems.append(f"measured frame rate is {fps:.1f} fps, not {TARGET_FPS:.0f}")
    if not problems:
        return None
    return ("Camera does not match the recording protocol (1080p/30): " + "; ".join(problems)
            + ". Clips will be recorded at the camera's real format; note this in the report. "
              "The tempo thresholds were set for 30 fps.")


def fps_from_timestamps(timestamps) -> float | None:
    """Frames per second over a run of frame arrival times (seconds)."""
    ts = list(timestamps)
    if len(ts) < 2 or ts[-1] <= ts[0]:
        return None
    return (len(ts) - 1) / (ts[-1] - ts[0])


# ---------------------------------------------------------------------------
# Threaded recorder
# ---------------------------------------------------------------------------

def default_writer_factory(path: Path, fps: float, size: tuple[int, int]):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"Could not open a video writer for {path}")
    return writer


@dataclass
class RecordingResult:
    path: Path
    n_frames: int
    dropped_frames: int     # frames the writer could not keep up with (should be 0)
    duration_s: float       # first to last frame arrival time
    header_fps: float       # fps written into the file
    measured_fps: float | None  # real arrival rate while recording
    width: int
    height: int

    @property
    def fps_mismatch(self) -> bool:
        return (self.measured_fps is not None
                and abs(self.measured_fps - self.header_fps) / self.header_fps > FPS_MISMATCH_FRAC)

    def summary(self) -> str:
        fps_txt = f"{self.measured_fps:.2f}" if self.measured_fps is not None else "n/a"
        return (f"{self.width}x{self.height}, header {self.header_fps:.2f} fps, measured {fps_txt} fps, "
                f"{self.n_frames} frames, {self.duration_s:.1f} s, {self.dropped_frames} dropped")


class ClipRecorder:
    """Owns a capture object (anything with read() -> (ok, frame) and
    release(); get() is optional) and reads it on a background thread.

    start() begins reading; latest() returns the newest frame for the
    preview; start_recording()/stop_recording() write every frame read in
    between to an MP4, unmodified (no overlay); close() stops everything.
    """

    FPS_WINDOW = 90       # frames used for the live fps estimate
    QUEUE_MAX = 120       # frames buffered for the writer before dropping

    def __init__(self, capture, writer_factory=default_writer_factory, clock=time.monotonic):
        self._capture = capture
        self._writer_factory = writer_factory
        self._clock = clock
        self._lock = threading.Lock()
        self._latest = None           # (frame, index, t)
        self._timestamps = deque(maxlen=self.FPS_WINDOW)
        self._frame_index = 0
        self._running = False
        self._reader = None
        self._error = None
        # recording state (guarded by _lock)
        self._queue = None
        self._writer_thread = None
        self._rec = None

    # -- reading --------------------------------------------------------
    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._reader = threading.Thread(target=self._read_loop, name="ClipRecorder-reader", daemon=True)
        self._reader.start()

    def _read_loop(self) -> None:
        while self._running:
            try:
                ok, frame = self._capture.read()
            except Exception as exc:  # camera unplugged etc.
                self._error = f"Camera read failed: {exc}"
                break
            if not ok or frame is None:
                self._error = "Camera stopped delivering frames."
                break
            t = self._clock()
            with self._lock:
                self._frame_index += 1
                self._latest = (frame, self._frame_index, t)
                self._timestamps.append(t)
                rec = self._rec
                if rec is not None:
                    if rec["first_t"] is None:
                        rec["first_t"] = t
                    rec["last_t"] = t
                    try:
                        self._queue.put_nowait(frame)
                        rec["queued"] += 1
                    except queue.Full:
                        rec["dropped"] += 1
        self._running = False

    @property
    def error(self) -> str | None:
        return self._error

    @property
    def is_running(self) -> bool:
        return self._running

    def latest(self):
        """(frame, frame_index) of the newest frame, or (None, 0)."""
        with self._lock:
            if self._latest is None:
                return None, 0
            frame, idx, _t = self._latest
            return frame, idx

    def measured_fps(self) -> float | None:
        with self._lock:
            return fps_from_timestamps(self._timestamps)

    def wait_for_frames(self, n: int, timeout_s: float = 5.0) -> bool:
        """Block until n frames have been read (for a first fps estimate)."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            with self._lock:
                if self._frame_index >= n:
                    return True
            if self._error:
                return False
            time.sleep(0.01)
        return False

    # -- recording ------------------------------------------------------
    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._rec is not None

    def start_recording(self, path: Path, fps: float | None = None) -> float:
        """Begin writing frames to `path` (parent folders created, an
        existing file is overwritten). fps defaults to the measured
        arrival rate, then the camera's reported fps, then 30. Returns the
        fps written into the file header."""
        if self.is_recording:
            raise RuntimeError("Already recording")
        frame, _ = self.latest()
        if frame is None:
            raise RuntimeError("No frame from the camera yet")
        if fps is None:
            fps = self.measured_fps()
        if not fps and hasattr(self._capture, "get"):
            fps = float(self._capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if not fps:
            fps = TARGET_FPS
        height, width = frame.shape[:2]
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        writer = self._writer_factory(path, fps, (width, height))
        q: queue.Queue = queue.Queue(maxsize=self.QUEUE_MAX)
        rec = {"path": path, "fps": float(fps), "width": width, "height": height, "writer": writer,
               "first_t": None, "last_t": None, "queued": 0, "written": 0, "dropped": 0,
               "write_error": None}
        writer_thread = threading.Thread(target=self._write_loop, args=(q, rec),
                                         name="ClipRecorder-writer", daemon=True)
        with self._lock:
            self._queue = q
            self._rec = rec
        self._writer_thread = writer_thread
        writer_thread.start()
        return float(fps)

    @staticmethod
    def _write_loop(q: queue.Queue, rec: dict) -> None:
        while True:
            frame = q.get()
            if frame is None:
                break
            try:
                if (frame.shape[1], frame.shape[0]) != (rec["width"], rec["height"]):
                    frame = cv2.resize(frame, (rec["width"], rec["height"]))
                rec["writer"].write(frame)
                rec["written"] += 1
            except Exception as exc:
                rec["write_error"] = str(exc)

    def stop_recording(self) -> RecordingResult:
        """Stop, flush every queued frame to disk, close the file."""
        with self._lock:
            rec, q = self._rec, self._queue
            self._rec, self._queue = None, None
        if rec is None:
            raise RuntimeError("Not recording")
        q.put(None)  # blocks only if the writer is backed up; it drains
        self._writer_thread.join()
        self._writer_thread = None
        rec["writer"].release()
        if rec["write_error"]:
            raise RuntimeError(f"Writing {rec['path']} failed: {rec['write_error']}")
        first, last = rec["first_t"], rec["last_t"]
        n = rec["written"]
        duration = (last - first) if (first is not None and last is not None) else 0.0
        arrived = rec["queued"] + rec["dropped"]
        measured = (arrived - 1) / duration if duration > 0 and arrived > 1 else None
        return RecordingResult(path=rec["path"], n_frames=n, dropped_frames=rec["dropped"],
                               duration_s=duration, header_fps=rec["fps"], measured_fps=measured,
                               width=rec["width"], height=rec["height"])

    def discard_recording(self) -> None:
        """Stop recording and delete the partial file."""
        result = self.stop_recording()
        try:
            Path(result.path).unlink()
        except FileNotFoundError:
            pass

    # -- teardown -------------------------------------------------------
    def close(self) -> RecordingResult | None:
        """Stop reading; if a recording is in progress, finish and return it."""
        result = None
        if self.is_recording:
            result = self.stop_recording()
        self._running = False
        if self._reader is not None:
            self._reader.join(timeout=2.0)
        try:
            self._capture.release()
        except Exception:
            pass
        return result
