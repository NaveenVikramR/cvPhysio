"""One command for the report's final numbers.

    python scripts/final_evaluation.py
    python scripts/final_evaluation.py --skip-rehab24      # own clips only

Runs, in order, each as its own process exactly as on the command line:

  1. scripts/evaluate_own_clips.py --exercise E --subject S, for every
     exercise E and subject S in data/own_manifest.csv that has a
     reference clip and at least one eval clip on disk;
  2. scripts/benchmark_rehab24.py --rescore-only   (REHAB24-6 rep
     detection, from the landmark cache);
  3. scripts/evaluate_reference_scoring.py         (REHAB24-6 reference-
     relative scoring on the held-out subjects).

Then writes results/final_summary.md: the headline sections copied
verbatim from each script's own report. A section is copied only if
that report's provenance line names the current commit and a clean
tree -- anything else is listed as STALE and left out, so every number
in the summary was produced by this run (CLAUDE.md hard rule). Each
step's console output goes to results/final_logs/<step>.log.

Refuses to start on a dirty working tree unless --allow-dirty, in which
case the summary is stamped NOT FOR THE REPORT.
"""

import argparse
import csv
import importlib.util
import re
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = Path("results")
LOGS = RESULTS / "final_logs"
SUMMARY = RESULTS / "final_summary.md"
MANIFEST = Path("data/own_manifest.csv")
REHAB24_MANIFEST = Path("data/rehab24_manifest.csv")
EXERCISES = ("shoulder_abduction", "shoulder_rotation")
REQUIRED_MODULES = ("mediapipe", "cv2", "numpy", "pandas", "sklearn")
PROVENANCE_RE = re.compile(r"_commit: `([0-9a-f]{40})` \((working tree clean|working tree dirty)\)_")


def missing_modules(modules=REQUIRED_MODULES) -> list[str]:
    """Project packages this interpreter can't import (e.g. the system
    Python instead of the project's .venv)."""
    return [m for m in modules if importlib.util.find_spec(m) is None]


def git_state(cwd: Path = ROOT) -> tuple[str, bool]:
    """(HEAD commit, dirty). Dirty = tracked changes or untracked files
    that git doesn't ignore (results/ and data/ are ignored)."""
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True,
                            text=True, check=True).stdout.strip()
    status = subprocess.run(["git", "status", "--porcelain"], cwd=cwd, capture_output=True,
                            text=True, check=True).stdout.strip()
    return commit, bool(status)


def discover_own_runs(manifest: Path = MANIFEST) -> list[tuple[str, str]]:
    """(exercise, subject) pairs with a reference clip and >= 1 eval clip
    whose files exist, in manifest order."""
    if not manifest.exists():
        return []
    with manifest.open(newline="") as f:
        rows = list(csv.DictReader(f))
    found: dict[tuple[str, str], set[str]] = {}
    for r in rows:
        exercise = r.get("exercise") or {"abd": "shoulder_abduction", "rot": "shoulder_rotation"}.get(
            Path(r["clip"]).name.split("_")[0])
        if exercise not in EXERCISES or not Path(r["clip"]).exists():
            continue
        found.setdefault((exercise, r.get("subject", "")), set()).add(r["role"])
    return [key for key, roles in found.items() if {"reference", "eval"} <= roles]


def own_report_path(exercise: str, subject: str) -> Path:
    """Where scripts/evaluate_own_clips.py writes its report."""
    return RESULTS / f"own_clips_eval_{exercise}{f'_{subject}' if subject else ''}.md"


def provenance_ok(text: str, commit: str) -> tuple[bool, str]:
    """(ok, reason): ok only if the report's provenance line names
    `commit` and a clean tree."""
    m = PROVENANCE_RE.search(text)
    if not m:
        return False, "no provenance line"
    if m.group(1) != commit:
        return False, f"produced at {m.group(1)[:7]}, not {commit[:7]}"
    if m.group(2) != "working tree clean":
        return False, "produced on a dirty tree"
    return True, ""


def extract_section(text: str, heading: str) -> str | None:
    """The block starting at the line `heading` (exact, e.g. "### view=front")
    up to the next heading of the same or a higher level; None if absent."""
    level = len(heading) - len(heading.lstrip("#"))
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.strip() == heading:
            out = [line]
            for nxt in lines[i + 1:]:
                m = re.match(r"(#+) ", nxt)
                if m and len(m.group(1)) <= level:
                    break
                out.append(nxt)
            return "\n".join(out).strip()
    return None


def first_line_starting(text: str, prefix: str) -> str | None:
    return next((line for line in text.splitlines() if line.startswith(prefix)), None)


def run_step(name: str, args: list[str]) -> tuple[bool, float]:
    """Runs one script as `python <args>`; console output to LOGS/name.log."""
    LOGS.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with (LOGS / f"{name}.log").open("w", encoding="utf-8", errors="replace") as log:
        proc = subprocess.run([sys.executable, *args], stdout=log, stderr=subprocess.STDOUT, cwd=Path.cwd())
    return proc.returncode == 0, time.perf_counter() - started


def demote(section: str, by: int = 1) -> str:
    """Shift markdown headings down `by` levels, to nest a report's
    sections under the summary's own headings."""
    return re.sub(r"^(#+) ", lambda m: "#" * (len(m.group(1)) + by) + " ", section, flags=re.M)


def pose_model() -> str:
    """The Pose Landmarker variant every step of this run uses, resolved as
    src.pose_estimation.model_variant() does (without loading MediaPipe)."""
    import json
    import os
    try:
        configured = json.loads((ROOT / "config" / "pose.json").read_text()).get("model", "lite")
    except (OSError, ValueError):
        configured = "lite"
    return os.environ.get("CVPHYSIO_POSE_MODEL") or configured


def build_summary(commit: str, dirty: bool, steps: list[dict], own_runs: list[tuple[str, str]],
                  rehab24_ran: bool) -> str:
    out = ["# Final evaluation summary", "",
           f"_commit: `{commit}` ({'working tree dirty' if dirty else 'working tree clean'})_", "",
           f"_date: {date.today().isoformat()}  produced by scripts/final_evaluation.py_", "",
           f"_pose model: `{pose_model()}` (MediaPipe Pose Landmarker; CVPHYSIO_POSE_MODEL or "
           "config/pose.json)_", ""]
    if dirty:
        out += ["**NOT FOR THE REPORT: produced on a dirty working tree.**", ""]
    out += ["Every section below is copied verbatim from the named script's own report, and only if "
            "that report says it was produced at this commit on a clean tree.", "",
            "| step | ok | seconds |", "|---|---|---|"]
    out += [f"| {s['name']} | {'yes' if s['ok'] else 'FAILED'} | {s['seconds']:.0f} |" for s in steps]
    out.append("")
    stale = []

    def take(path: Path) -> str | None:
        if not path.exists():
            stale.append(f"{path.as_posix()}: missing")
            return None
        text = path.read_text(encoding="utf-8")
        ok, why = provenance_ok(text, commit)
        if not ok:
            stale.append(f"{path.as_posix()}: {why}")
            return None
        return text

    out += ["## Own clips", ""]
    if not own_runs:
        out += ["No subject with a reference and eval clips in data/own_manifest.csv.", ""]
    for exercise, subject in own_runs:
        path = own_report_path(exercise, subject)
        text = take(path)
        out += [f"### {exercise}, subject `{subject}`", "", f"Source: `{path.as_posix()}`", ""]
        if text is None:
            out += ["_left out (see Stale or missing)_", ""]
            continue
        tol = first_line_starting(text, "Derived tolerances")
        if tol:
            out += [tol, ""]
        for heading in ("## Per-clip rep count", "## Reference_relative config (derived from calibration clips)",
                        "## Demo config (absolute)"):
            section = extract_section(text, heading)
            if section:
                out += [demote(section, 2), ""]

    out += ["## REHAB24-6 (abduction, other people)", ""]
    if not rehab24_ran:
        out += ["Not run (--skip-rehab24, or no data/rehab24_manifest.csv).", ""]
    else:
        bench = take(RESULTS / "rehab24_benchmark.md")
        if bench:
            front = extract_section(bench, "### view=front")
            out += ["Source: `results/rehab24_benchmark.md`, part (a) rep detection, front view", ""]
            if front:
                out += [demote(front, 1), ""]
        ref = take(RESULTS / "diag_reference_evaluation.md")
        if ref:
            pooled = extract_section(ref, "## Pooled (all evaluation subjects, front view)")
            out += ["Source: `results/diag_reference_evaluation.md`, scoring on held-out subjects", ""]
            if pooled:
                out += [demote(pooled, 1), ""]

    out += ["## Stale or missing", ""]
    out += [f"- {s}" for s in stale] if stale else ["None: every section above is from this run."]
    out.append("")
    return "\n".join(out)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--skip-rehab24", action="store_true")
    p.add_argument("--allow-dirty", action="store_true", help="run anyway; the summary is marked not for the report")
    args = p.parse_args(argv)

    missing = missing_modules()
    if missing:
        print(f"This Python ({sys.executable}) can't import {', '.join(missing)} -- every step would fail.\n"
              "Run it with the project's virtual environment instead, e.g.\n"
              "    .venv\\Scripts\\python.exe scripts/final_evaluation.py")
        return 3

    commit, dirty = git_state()
    if dirty and not args.allow_dirty:
        print("Working tree is dirty -- commit or stash first (or pass --allow-dirty for a trial run).")
        subprocess.run(["git", "status", "--short"], cwd=ROOT)
        return 2

    own_runs = discover_own_runs()
    rehab24 = not args.skip_rehab24 and REHAB24_MANIFEST.exists()
    plan = [(f"own_{e}_{s}" if s else f"own_{e}",
             ["scripts/evaluate_own_clips.py", "--exercise", e, *(["--subject", s] if s else [])])
            for e, s in own_runs]
    if rehab24:
        plan += [("rehab24_benchmark", ["scripts/benchmark_rehab24.py", "--rescore-only"]),
                 ("rehab24_reference_scoring", ["scripts/evaluate_reference_scoring.py"])]

    print(f"commit {commit[:7]} ({'DIRTY' if dirty else 'clean'}); {len(plan)} step(s)")
    steps = []
    for name, step_args in plan:
        print(f"  running {name} ...", flush=True)
        ok, seconds = run_step(name, step_args)
        steps.append({"name": name, "ok": ok, "seconds": seconds})
        print(f"    {'ok' if ok else 'FAILED -- see ' + str(LOGS / (name + '.log'))} ({seconds:.0f} s)")

    if git_state() != (commit, dirty):
        print("WARNING: the working tree changed while the evaluation ran; the summary may be inconsistent.")
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(build_summary(commit, dirty, steps, own_runs, rehab24), encoding="utf-8")
    print(f"Wrote {SUMMARY}")
    return 0 if all(s["ok"] for s in steps) else 1


if __name__ == "__main__":
    sys.exit(main())
