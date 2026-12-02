"""Recording-quality check for one saved evaluation clip: is it usable,
or should it be recorded again?

assess() is pure: it takes statistics that scripts/check_clip.py gathers
by running the clip through the live pipeline once, and returns a
verdict ("ok", "check" or "re-record") with plain reasons. No video,
MediaPipe or Streamlit here.

Deliberately NOT checked: whether the rules scorer passes or fails the
reps. Re-recording a clip because the scorer disagreed with its label
would keep only the clips the scorer gets right and inflate every
metric scripts/evaluate_own_clips.py reports. Likewise a rep-count
mismatch on an eval clip is only a warning: if you really did the
stated number of reps, the miscount is a rep-detector result to report,
not a recording error. Only defects in the recording itself (frame
rate, dropped frames, no still start, the person not visible) lead to
"re-record".
"""

from __future__ import annotations

import json
from pathlib import Path

VERDICT_OK = "ok"
VERDICT_CHECK = "check"
VERDICT_RERECORD = "re-record"

MIN_REFERENCE_REPS = 3          # scripts/evaluate_own_clips.py needs >= 3 reference reps
MIN_VISIBLE_FRAME_FRACTION = 0.7  # share of frames with every required landmark >= 0.5 visibility
FPS_MISMATCH_FRAC = 0.03
PROTOCOL_FPS = 30.0
PROTOCOL_FPS_TOLERANCE = 0.10  # beyond this, warn: the rep detector's frame-count limits assume ~30 fps
# Every rep is measured against the angle held still at the start of the clip,
# so a subject's clips must start from the same position as their reference
# clip. Own rotation clips started forearm-midway (~90 deg) vs forearm-up
# (~152 deg): their reps were not comparable and the derived tempo tolerance
# came out at 0.77. Beyond this difference the clip is re-recorded.
START_POSITION_TOLERANCE_DEG = 20.0


def assess(stats: dict, role: str, intended: str, expected_reps: int,
           min_valid_fraction: float, reference_rest_deg: float | None = None) -> dict:
    """stats keys (from scripts/check_clip.py):
      n_frames, video_fps, width, height,
      frames_with_pose, frames_visible  (counts),
      calibrated (bool: the rep detector found a still start),
      calibration_hint (str | None),
      reps: [{"valid_fraction": float, "end_frame": int}, ...],
      discards: [{"reason_code": str, "frame": int}, ...],
      header_fps, measured_fps, dropped_frames  (from the recorder; may be None),
      rest_deg (the still start position's angle; may be None).
    reference_rest_deg: rest_deg of the same subject's reference clip, if
    checked; a non-reference clip more than START_POSITION_TOLERANCE_DEG
    away from it must be re-recorded.
    Returns {"verdict", "problems": [...], "warnings": [...], "facts": [...]}.
    `problems` are reasons to re-record; `warnings` need a human look.
    """
    problems, warnings, facts = [], [], []
    n = stats.get("n_frames", 0) or 0
    fps = stats.get("video_fps") or 0.0
    facts.append(f"{n} frames, {stats.get('width')}x{stats.get('height')} @ {fps:.2f} fps "
                 f"({n / fps:.1f} s)" if fps else f"{n} frames")

    if n == 0:
        problems.append("The file has no readable frames.")
        return _result(problems, warnings, facts)

    dropped = stats.get("dropped_frames")
    if dropped:
        problems.append(f"{dropped} frames were dropped while recording, so timing (tempo) is unreliable.")
    header, measured = stats.get("header_fps"), stats.get("measured_fps")
    if header and measured and abs(measured - header) / header > FPS_MISMATCH_FRAC:
        problems.append(f"Frames arrived at {measured:.2f} fps but the file says {header:.2f} fps, "
                        "so it plays at the wrong speed and tempo is wrong.")

    if fps and abs(fps - PROTOCOL_FPS) / PROTOCOL_FPS > PROTOCOL_FPS_TOLERANCE:
        warnings.append(f"Recorded at {fps:.1f} fps; the protocol is {PROTOCOL_FPS:.0f}. The rep detector's "
                        "frame-count limits (e.g. a 15-frame minimum rep) assume about 30 fps, so fast reps "
                        "may be discarded. Webcams often drop to ~15 fps in dim light: more light usually "
                        "fixes it. Keep all clips of a sitting at the same fps.")

    pose_frac = stats.get("frames_with_pose", 0) / n
    visible_frac = stats.get("frames_visible", 0) / n
    facts.append(f"person detected in {pose_frac:.0%} of frames, all required landmarks clearly "
                 f"visible in {visible_frac:.0%}")
    if visible_frac < MIN_VISIBLE_FRAME_FRACTION:
        problems.append(f"Required landmarks were clearly visible in only {visible_frac:.0%} of frames "
                        f"(need {MIN_VISIBLE_FRAME_FRACTION:.0%}). Check framing and lighting, and keep the "
                        "working arm in view the whole time.")

    if not stats.get("calibrated"):
        hint = stats.get("calibration_hint")
        problems.append("The rep detector never found a still start position, so no reps can be counted. "
                        "Hold the start position still for about 1 s before the first rep."
                        + (f" ({hint})" if hint else ""))

    rest = stats.get("rest_deg")
    if rest is not None:
        facts.append(f"start position {rest:.0f} deg")
    if role != "reference" and rest is not None and reference_rest_deg is not None             and abs(rest - reference_rest_deg) > START_POSITION_TOLERANCE_DEG:
        problems.append(f"The start position ({rest:.0f} deg) differs from the reference clip's "
                        f"({reference_rest_deg:.0f} deg) by more than {START_POSITION_TOLERANCE_DEG:.0f} deg, "
                        "so its reps can't be compared with the reference. Start from the same position "
                        "as the reference clip and hold it still for about 1 s.")

    reps = stats.get("reps", [])
    n_reps = len(reps)
    facts.append(f"{n_reps} reps detected, {expected_reps} expected")
    low = [r for r in reps if r["valid_fraction"] < min_valid_fraction]
    if low:
        problems.append(f"{len(low)} of {n_reps} reps had too few clearly visible frames to be scored "
                        f"(under {min_valid_fraction:.0%}). Keep the working arm in view.")

    if role == "reference" and n_reps < MIN_REFERENCE_REPS:
        problems.append(f"The reference needs at least {MIN_REFERENCE_REPS} detected reps; "
                        f"{n_reps} were found.")
    elif n_reps == 0 and stats.get("calibrated"):
        problems.append("No reps were detected. Return fully to the start position after each rep.")
    elif n_reps != expected_reps and role != "reference":
        warnings.append(f"Detected {n_reps} reps, expected {expected_reps}. If you did {expected_reps}, "
                        "keep the clip: the miscount is a rep-detector result for the report. If you "
                        "did a different number, re-record.")

    last_rep_end = max((r["end_frame"] for r in reps), default=-1)
    mid_discards = [d for d in stats.get("discards", []) if d["frame"] < last_rep_end]
    trailing = [d for d in stats.get("discards", []) if d["frame"] >= last_rep_end]
    if mid_discards:
        kinds = ", ".join(sorted({d["reason_code"] for d in mid_discards}))
        warnings.append(f"{len(mid_discards)} movement(s) between reps were discarded ({kinds}). "
                        "Usually an arm leaving the view or an extra half rep.")
    if trailing:
        facts.append(f"{len(trailing)} discarded movement(s) after the last rep (e.g. walking to "
                     "press Stop), ignored")
    return _result(problems, warnings, facts)


def qc_path_for(clip) -> Path:
    """Where the check result for `clip` is written: <clip>.qc.json."""
    clip = Path(clip)
    return clip.with_name(clip.name + ".qc.json")


def load_result(clip) -> dict | None:
    """The saved check result for `clip`, or None if not checked yet or
    the result was written before the clip was (re-)recorded."""
    path = qc_path_for(clip)
    clip = Path(clip)
    if not path.exists() or not clip.exists() or path.stat().st_mtime < clip.stat().st_mtime:
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _result(problems, warnings, facts) -> dict:
    verdict = VERDICT_RERECORD if problems else VERDICT_CHECK if warnings else VERDICT_OK
    return {"verdict": verdict, "problems": problems, "warnings": warnings, "facts": facts}


def spoken_summary(result: dict) -> str:
    """One short sentence for text-to-speech."""
    if result["verdict"] == VERDICT_OK:
        return "Clip check passed. Move on to the next clip."
    if result["verdict"] == VERDICT_CHECK:
        return "Clip saved, but please check the warning on screen."
    return "Clip check failed. Please record this clip again."
