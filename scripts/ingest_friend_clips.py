"""Ingest one volunteer's phone videos (docs/friend_recording_guide.md)
as a new evaluation subject.

    python scripts/ingest_friend_clips.py path/to/downloaded/folder --subject s02
    python scripts/ingest_friend_clips.py path/to/folder --subject s02 --dry-run

For every video in the folder whose name matches the guide's file names
(abd-reference, abd-lean, rot-smallarc, ...; case, separators and the
extension don't matter -- the protocol's own names such as
abd_eval_fault_trunk_01.mp4 are accepted too):

1. Converts it to a constant 30 fps MP4 at data/recordings/<subject>/
   <protocol name>.mp4 (docs/recording_protocol.md naming). Phones often
   record 60 fps or a variable frame rate; tempo is computed from the
   file's frame rate and the rep detector's frame limits assume ~30 fps,
   so every clip is resampled by its own frame timestamps (each output
   frame at k/30 s shows the latest source frame at or before it).
   Frames wider than 1920 px are scaled down to 1920 wide (4K phones).
   A clip that is already a steady 30 fps .mp4 no wider than 1920 px is
   copied byte-for-byte instead (re-encoding costs landmark accuracy).
2. Adds or replaces its row in data/own_manifest.csv (role, intended,
   expected reps from src.clip_recorder.SHOT_LISTS; notes record the
   source file and its original format).
3. Runs the per-clip quality check (scripts/check_clip.py, the same one
   the app's record mode uses) unless --no-qc, and prints its verdict.

Finally lists which of the 14 shots are still missing for the subject.
The source folder is only read, never changed. Needs only OpenCV (no
ffmpeg), plus MediaPipe for the quality check.
"""

import argparse
import re
import shutil
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import clip_recorder  # noqa: E402

VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".3gp"}
OUTPUT_FPS = 30.0
MAX_WIDTH = 1920
# A source already this close to a steady OUTPUT_FPS (header and measured
# rate within 1%, no frame gap over 1.5 frame periods), in an .mp4 no
# wider than MAX_WIDTH, is copied byte-for-byte instead of re-encoded: a
# second lossy encode measurably shifted MediaPipe's landmarks on our own
# 30 fps clips (rotation correct 8 -> 7 reps), so it is avoided whenever
# resampling isn't actually needed.
COPY_FPS_TOLERANCE = 0.01
MAX_GAP_FRAMES = 1.5
PREFIX_TO_EXERCISE = {v: k for k, v in clip_recorder.EXERCISE_PREFIX.items()}
# Friendly word in the guide's file names -> the shot's `intended` label.
FRIENDLY_INTENDED = {
    "lowarm": "fault_lowarm", "lean": "fault_trunk", "trunk": "fault_trunk",
    "elbow": "fault_elbow", "fast": "fault_fast", "smallarc": "fault_smallarc",
}
FRIENDLY_ROLE = {"reference": ("reference", "correct"), "calibration": ("calibration", "correct"),
                 "correct": ("eval", "correct")}


def match_shot(filename: str):
    """(exercise, Shot) for a volunteer's file name, or None. Accepts the
    guide's names (abd-lean.MOV, "rot smallarc.mp4") and the protocol's
    (abd_eval_fault_trunk_01.mp4)."""
    stem = Path(filename).stem.lower()
    tokens = [t for t in re.split(r"[^a-z0-9]+", stem) if t]
    if not tokens or tokens[0] not in PREFIX_TO_EXERCISE:
        return None
    exercise = PREFIX_TO_EXERCISE[tokens[0]]
    rest = tokens[1:]
    joined = "_".join(rest)
    shots = clip_recorder.shot_list(exercise)

    # Protocol name: <role>_<intended>[_nn]
    for shot in shots:
        if joined == shot.key or re.fullmatch(re.escape(shot.key) + r"_\d+", joined):
            return exercise, shot

    if len(rest) != 1:
        return None
    word = rest[0]
    if word in FRIENDLY_ROLE:
        role, intended = FRIENDLY_ROLE[word]
    elif word in FRIENDLY_INTENDED:
        role, intended = "eval", FRIENDLY_INTENDED[word]
    else:
        return None
    for shot in shots:
        if shot.role == role and shot.intended == intended:
            return exercise, shot
    return None


def resample_indices(timestamps_s: list[float], fps: float = OUTPUT_FPS) -> list[int]:
    """For output frames at 0, 1/fps, 2/fps, ... up to the last source
    timestamp: the index of the latest source frame whose timestamp is at
    or before that time. timestamps_s must be non-decreasing; times are
    taken relative to the first frame."""
    if not timestamps_s:
        return []
    t0 = timestamps_s[0]
    rel = [t - t0 for t in timestamps_s]
    n_out = int(rel[-1] * fps + 1e-6) + 1
    out, j = [], 0
    for k in range(n_out):
        t = k / fps
        while j + 1 < len(rel) and rel[j + 1] <= t + 1e-9:
            j += 1
        out.append(j)
    return out


def read_timestamps(path: Path):
    """Pass 1: every frame's presentation time in seconds, the header fps
    and the frame size, without keeping frames. Falls back to
    i / header_fps if the container's timestamps are missing or not
    increasing."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    header_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    stamps, size = [], None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if size is None:
            size = (frame.shape[1], frame.shape[0])
        stamps.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
    cap.release()
    monotonic = all(b >= a for a, b in zip(stamps, stamps[1:])) and (len(stamps) < 2 or stamps[-1] > stamps[0])
    used_header = not monotonic
    if used_header:
        if header_fps <= 0:
            raise RuntimeError(f"{path}: no usable frame timestamps and no frame rate in the header")
        stamps = [i / header_fps for i in range(len(stamps))]
    return stamps, header_fps, size, used_header


def is_steady_target_rate(stamps: list[float], header_fps: float, fps: float = OUTPUT_FPS) -> bool:
    """True if the clip already plays at a steady `fps`: header and
    measured rate within COPY_FPS_TOLERANCE of it and no gap between
    consecutive frames longer than MAX_GAP_FRAMES frame periods."""
    if len(stamps) < 2 or stamps[-1] <= stamps[0]:
        return False
    measured = (len(stamps) - 1) / (stamps[-1] - stamps[0])
    if abs(header_fps - fps) > COPY_FPS_TOLERANCE * fps or abs(measured - fps) > COPY_FPS_TOLERANCE * fps:
        return False
    return max(b - a for a, b in zip(stamps, stamps[1:])) <= MAX_GAP_FRAMES / fps


def convert_clip(src: Path, dst: Path) -> dict:
    """Writes dst as a constant-OUTPUT_FPS mp4v file (pass 2 decodes the
    source again and writes each output frame from the source frame
    resample_indices() picks); returns facts for the manifest notes."""
    stamps, header_fps, size, used_header = read_timestamps(src)
    if not stamps:
        raise RuntimeError(f"{src}: no readable frames")
    w, h = size
    out_w, out_h = w, h
    if w > MAX_WIDTH:
        out_w, out_h = MAX_WIDTH, int(round(h * MAX_WIDTH / w / 2)) * 2
    duration = stamps[-1] - stamps[0]
    measured = (len(stamps) - 1) / duration if duration > 0 else None
    facts = {
        "src_name": src.name, "src_size": f"{w}x{h}", "src_header_fps": header_fps,
        "src_measured_fps": measured, "src_frames": len(stamps), "duration_s": duration,
        "timestamps": "header fps" if used_header else "container", "portrait": h > w,
    }
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".part.mp4")
    if (src.suffix.lower() == ".mp4" and w <= MAX_WIDTH and not used_header
            and is_steady_target_rate(stamps, header_fps)):
        shutil.copyfile(src, tmp)
        tmp.replace(dst)
        return {**facts, "copied": True, "out_size": f"{w}x{h}", "out_frames": len(stamps)}
    indices = resample_indices(stamps, OUTPUT_FPS)
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), OUTPUT_FPS, (out_w, out_h))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open a video writer for {dst}")
    cap = cv2.VideoCapture(str(src))
    src_idx, frame, written = -1, None, 0
    for want in indices:  # non-decreasing
        while src_idx < want:
            ok, nxt = cap.read()
            if not ok:
                break
            src_idx, frame = src_idx + 1, nxt
        if frame is None:
            break
        out = frame if (out_w, out_h) == (w, h) else cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
        writer.write(out)
        written += 1
    cap.release()
    writer.release()
    tmp.replace(dst)
    return {**facts, "copied": False, "out_size": f"{out_w}x{out_h}", "out_frames": written}


def notes_for(facts: dict) -> str:
    measured = f"{facts['src_measured_fps']:.2f}" if facts["src_measured_fps"] else "n/a"
    done = ("copied unchanged (already a steady 30 fps)" if facts["copied"] else
            f"resampled to {OUTPUT_FPS:.0f} fps, {facts['out_size']}, {facts['out_frames']} frames")
    return (f"ingested from {facts['src_name']}: {facts['src_size']}, header {facts['src_header_fps']:.2f} fps, "
            f"measured {measured} fps, {facts['src_frames']} frames, {facts['duration_s']:.1f} s "
            f"(timestamps: {facts['timestamps']}); {done}")


def plan(folder: Path):
    """(matched, skipped): matched = [(src, exercise, shot)], skipped =
    [(src, reason)]. Two files for the same shot: the second is skipped."""
    matched, skipped, seen = [], [], {}
    for src in sorted(p for p in folder.iterdir() if p.is_file()):
        if src.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        hit = match_shot(src.name)
        if hit is None:
            skipped.append((src, "name not recognised (see docs/friend_recording_guide.md)"))
            continue
        exercise, shot = hit
        key = (exercise, shot.key)
        if key in seen:
            skipped.append((src, f"duplicate of {seen[key].name}"))
            continue
        seen[key] = src
        matched.append((src, exercise, shot))
    return matched, skipped


def run_qc(clip: Path, exercise: str, shot) -> dict:
    import check_clip  # scripts/ is on sys.path below
    return check_clip.main([str(clip), "--exercise", exercise, "--role", shot.role,
                            "--intended", shot.intended, "--expected-reps", str(shot.reps),
                            "--header-fps", str(OUTPUT_FPS)])


def main(argv=None) -> list[dict]:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("folder", type=Path, help="folder holding the volunteer's videos (read only)")
    p.add_argument("--subject", required=True, help="new subject id, e.g. s02 (not the person's name)")
    p.add_argument("--recordings-dir", type=Path, default=clip_recorder.RECORDINGS_DIR)
    p.add_argument("--manifest", type=Path, default=clip_recorder.MANIFEST_PATH)
    p.add_argument("--no-qc", action="store_true", help="skip the per-clip quality check")
    p.add_argument("--dry-run", action="store_true", help="only show which file maps to which shot")
    args = p.parse_args(argv)

    subject = clip_recorder.sanitize_subject(args.subject)
    if not args.folder.is_dir():
        p.error(f"{args.folder} is not a folder")
    matched, skipped = plan(args.folder)

    print(f"Subject {subject}: {len(matched)} clip(s) recognised, {len(skipped)} skipped")
    for src, reason in skipped:
        print(f"  SKIP {src.name}: {reason}")
    results = []
    for src, exercise, shot in matched:
        dst = clip_recorder.clip_path(exercise, subject, shot, recordings_dir=args.recordings_dir)
        print(f"  {src.name} -> {dst.as_posix()}  ({shot.role}/{shot.intended}, {shot.reps} reps)")
        if args.dry_run:
            continue
        facts = convert_clip(src, dst)
        if facts["portrait"]:
            print("    WARNING: portrait video -- the guide asks for landscape; framing may cut off the arms")
        clip_recorder.upsert_manifest_row(
            clip_recorder.manifest_row(exercise, subject, shot, dst, notes_for(facts)), args.manifest)
        result = {"clip": dst.as_posix(), "exercise": exercise, "shot": shot.key, "facts": facts}
        if not args.no_qc:
            qc = run_qc(dst, exercise, shot)
            result["qc_verdict"] = qc["verdict"]
            print(f"    quality check: {qc['verdict']}  {qc.get('spoken', '')}")
        results.append(result)

    for exercise in clip_recorder.SHOT_LISTS:
        have = {s.key for _src, ex, s in matched if ex == exercise}
        missing = [s.key for s in clip_recorder.shot_list(exercise) if s.key not in have]
        if missing:
            print(f"  {exercise}: missing {', '.join(missing)}")
        else:
            print(f"  {exercise}: all {len(have)} shots present")
    if not args.dry_run and matched:
        print(f"\nNext: python scripts/evaluate_own_clips.py --exercise shoulder_abduction --subject {subject}"
              + (f" --manifest {args.manifest.as_posix()}" if args.manifest != clip_recorder.MANIFEST_PATH else ""))
    return results


sys.path.insert(0, str(Path(__file__).resolve().parent))

if __name__ == "__main__":
    main()
