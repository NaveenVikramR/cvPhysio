"""Progress tracking. Input: one rep record per completed rep (exercise, side,
angle, correctness, confidence). Output: session log files + summaries.
"""

import csv
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path

from src.statuses import RuleStatus

LOGS_DIR = Path("logs")
PATIENTS_DIR = Path("data/patients")


@dataclass
class RepRecord:
    exercise: str
    side: str
    angle_deg: float
    status: str  # one of RuleStatus's values (classifier scorer only ever produces PASS/FAIL)
    confidence: float | None
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    # Rules that failed on this rep, ";"-joined (empty for a pass, or for
    # the classifier scorer, which has no rules). Defaulted and last, so
    # older callers and older CSVs without the column keep working.
    failed_rules: str = ""


@dataclass
class DiscardRecord:
    """A repetition the segmenter started buffering but never completed.
    reason_code is one of DiscardReason's values (see app.py's RepDetector)."""
    exercise: str
    reason_code: str
    message: str
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class SessionTracker:
    def __init__(self, user_id: str, exercise: str, camera_info: dict | None = None,
                 scoring_mode: str | None = None, reference_name: str | None = None,
                 input_source: str = "webcam", checked_rules: list[str] | None = None):
        """camera_info, if given: {"width": int, "height": int, "fps":
        float} -- the resolution/fps the live webcam actually reported
        (cv2.VideoCapture.get(), after opening it), not a configured or
        assumed value. None (the default) for any caller that doesn't
        have a live camera (e.g. a future headless/video-file tracker),
        kept out of summary() entirely in that case."""
        self.user_id = user_id
        self.exercise = exercise
        self.camera_info = camera_info
        self.scoring_mode = scoring_mode
        self.reference_name = reference_name
        # "webcam", or "replay:<file>" when a recorded clip stood in for the
        # camera -- kept in the summary so a replay is never mistaken for a
        # patient's real session.
        self.input_source = input_source
        # The rules that decided pass/fail this session (experimental ones
        # left out), so the summary can give a pass rate per rule.
        self.checked_rules = list(checked_rules) if checked_rules else None
        self.started_at = datetime.now(timezone.utc)
        self.reps: list[RepRecord] = []
        self.discards: list[DiscardRecord] = []

    def add_rep(self, rep: RepRecord) -> None:
        self.reps.append(rep)

    def add_discard(self, discard: DiscardRecord) -> None:
        self.discards.append(discard)

    def summary(self) -> dict:
        total = len(self.reps)
        passed = sum(1 for r in self.reps if r.status == RuleStatus.PASS)
        failed = sum(1 for r in self.reps if r.status == RuleStatus.FAIL)
        insufficient = sum(1 for r in self.reps if r.status == RuleStatus.INSUFFICIENT_DATA)
        scored = passed + failed
        result = {
            "user_id": self.user_id,
            "exercise": self.exercise,
            "total_reps": total,
            "passed_reps": passed,
            "failed_reps": failed,
            "insufficient_data_reps": insufficient,
            "accuracy_pct": round(100 * passed / scored, 1) if scored else None,
            "insufficient_data_rate_pct": round(100 * insufficient / total, 1) if total else None,
            "discarded_segments": len(self.discards),
            "started_at": self.started_at.isoformat(),
            "input": self.input_source,
            "failed_rule_counts": dict(Counter(rule for r in self.reps for rule in r.failed_rules.split(";") if rule)),
        }
        if self.checked_rules is not None:
            result["checked_rules"] = self.checked_rules
            result["rule_pass_pct"] = rule_pass_rates(result)
        if self.scoring_mode is not None:
            result["scoring_mode"] = self.scoring_mode
            result["reference"] = self.reference_name
        if self.camera_info is not None:
            result["camera"] = self.camera_info
        return result

    def save(self, logs_dir: Path | str = LOGS_DIR) -> Path:
        logs_dir = Path(logs_dir)
        logs_dir.mkdir(parents=True, exist_ok=True)
        stamp = self.started_at.strftime("%Y%m%dT%H%M%SZ")
        path = logs_dir / f"{self.user_id}_{self.exercise}_{stamp}.csv"
        with path.open("w", newline="") as f:
            # Field names come from the dataclass itself, not from an
            # instance -- so a header row is always written, even for a
            # zero-rep session (previously: fieldnames=[] and no
            # writeheader() call when self.reps was empty, producing a
            # silent 0-byte file).
            writer = csv.DictWriter(f, fieldnames=[fld.name for fld in fields(RepRecord)])
            writer.writeheader()
            for rep in self.reps:
                writer.writerow(asdict(rep))
        if self.discards:
            discards_path = path.with_suffix(".discards.csv")
            with discards_path.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(asdict(self.discards[0]).keys()))
                writer.writeheader()
                for discard in self.discards:
                    writer.writerow(asdict(discard))
        summary_path = path.with_suffix(".summary.json")
        summary_path.write_text(json.dumps(self.summary(), indent=2))
        return path


def rule_pass_rates(summary: dict, rules: list[str] | None = None) -> dict[str, float | None]:
    """Per rule: % of scored reps (pass + fail; unscored reps excluded, as
    in accuracy_pct) on which that rule passed. `rules` defaults to the
    summary's "checked_rules". {} when the session logged no per-rule
    data (sessions before per-rule logging, or the classifier scorer);
    a rule maps to None when no rep was scored."""
    rules = rules if rules is not None else summary.get("checked_rules")
    if not rules or "failed_rule_counts" not in summary:
        return {}
    scored = (summary.get("passed_reps") or 0) + (summary.get("failed_reps") or 0)
    counts = summary["failed_rule_counts"]
    return {r: (round(100 * (scored - counts.get(r, 0)) / scored, 1) if scored else None) for r in rules}


_STAMP = re.compile(r"_(\d{8}T\d{6}Z)$")


def load_history(user_id: str, logs_dir: Path | str = LOGS_DIR, exercise: str | None = None) -> list[dict]:
    """Every saved session summary for user_id (optionally one exercise),
    oldest first. Each gets "log_file" (its reps CSV) and, for summaries
    written before "started_at" existed, a started_at taken from the
    file name's UTC stamp."""
    logs_dir = Path(logs_dir)
    summaries = []
    for summary_file in sorted(logs_dir.glob(f"{user_id}_*.summary.json")):
        summary = json.loads(summary_file.read_text())
        if summary.get("user_id") != user_id or (exercise and summary.get("exercise") != exercise):
            continue  # "demo" must not pick up "demo_2"'s files via the glob
        stem = summary_file.name.removesuffix(".summary.json")
        summary["log_file"] = str(summary_file.with_name(stem + ".csv"))
        summary["summary_file"] = str(summary_file)
        if "started_at" not in summary and (m := _STAMP.search(stem)):
            summary["started_at"] = datetime.strptime(m.group(1), "%Y%m%dT%H%M%SZ").replace(
                tzinfo=timezone.utc).isoformat()
        summaries.append(summary)
    summaries.sort(key=lambda s: s.get("started_at", ""))
    return summaries


# --- Patient check-in and physio reply, stored in the session's summary JSON ---
# Optional fields, absent from older summaries: patient_note, pain_0_10,
# difficulty, note_at (patient, after the session); physio_reply, reply_at
# (therapist). Rendering only reads them; scoring never does.

DIFFICULTY_LEVELS = ("Easy", "OK", "Hard")
NOTE_MAX_CHARS = 500
# Provisional, not clinical: a common physiotherapy convention reads pain
# 0-2 as safe, 2-5 as acceptable and above 5 as high risk. Not a validated
# cut-off and not set by a physiotherapist for this project.
PAIN_FLAG_THRESHOLD = 5


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _update_summary(summary_file: Path | str, fields_: dict) -> dict:
    """Merges fields_ into one saved summary JSON and returns the result.
    Writes to a temporary file first, so a crash never leaves half a file."""
    path = Path(summary_file)
    data = json.loads(path.read_text())
    data.update(fields_)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)
    return data


def save_session_feedback(summary_file: Path | str, pain: int | None = None, difficulty: str | None = None,
                          note: str = "") -> dict:
    """The patient's end-of-session check-in. pain 0-10 or None (skipped);
    difficulty one of DIFFICULTY_LEVELS or None; note trimmed and cut to
    NOTE_MAX_CHARS. Raises ValueError for an out-of-range pain or an
    unknown difficulty."""
    if pain is not None and (isinstance(pain, bool) or not isinstance(pain, int) or not 0 <= pain <= 10):
        raise ValueError(f"pain must be an integer 0-10 or None, not {pain!r}")
    if difficulty is not None and difficulty not in DIFFICULTY_LEVELS:
        raise ValueError(f"difficulty must be one of {DIFFICULTY_LEVELS} or None, not {difficulty!r}")
    return _update_summary(summary_file, {"pain_0_10": pain, "difficulty": difficulty,
                                          "patient_note": (note or "").strip()[:NOTE_MAX_CHARS],
                                          "note_at": _now_iso()})


def save_physio_reply(summary_file: Path | str, reply: str) -> dict:
    """The therapist's reply to one session, cut to NOTE_MAX_CHARS."""
    return _update_summary(summary_file, {"physio_reply": (reply or "").strip()[:NOTE_MAX_CHARS],
                                          "reply_at": _now_iso()})


def high_pain(summary: dict, threshold: int = PAIN_FLAG_THRESHOLD) -> bool:
    pain = summary.get("pain_0_10")
    return pain is not None and pain > threshold


def pain_rising(history: list[dict]) -> list[int] | None:
    """The last three pain ratings (oldest first) if each was higher than
    the one before, else None. history is oldest first, as load_history
    returns it; sessions without a rating are skipped."""
    rated = [s["pain_0_10"] for s in history if s.get("pain_0_10") is not None]
    last = rated[-3:]
    if len(last) == 3 and last[0] < last[1] < last[2]:
        return last
    return None


def load_session_reps(log_file: Path | str) -> list[dict]:
    """The per-rep rows of one saved session (older files lack failed_rules)."""
    path = Path(log_file)
    if not path.exists():
        return []
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row.setdefault("failed_rules", "")
    return rows


# ---------------------------------------------------------------------------
# Patient profiles: who the sessions belong to. One small JSON per patient
# in data/patients/<id>.json (gitignored with the rest of data/). The id is
# the user_id every session log and reference file is keyed by.
# ---------------------------------------------------------------------------

_PATIENT_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")


def patient_id_from(raw: str) -> str:
    """A safe patient id (used in file names): lower-case letters, digits,
    '-' and '_', 1-32 chars. Raises ValueError otherwise."""
    pid = raw.strip().lower().replace(" ", "_")
    if not _PATIENT_ID.match(pid):
        raise ValueError("Patient ID must be 1-32 characters: letters, digits, '-' or '_', starting with a letter or digit.")
    return pid


def save_patient(profile: dict, patients_dir: Path | str = PATIENTS_DIR) -> Path:
    pid = patient_id_from(profile["id"])
    patients_dir = Path(patients_dir)
    patients_dir.mkdir(parents=True, exist_ok=True)
    profile = {"name": pid, "notes": "", "created": datetime.now(timezone.utc).isoformat(), **profile, "id": pid}
    path = patients_dir / f"{pid}.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(profile, indent=2))
    tmp.replace(path)
    return path


def load_patient(pid: str, patients_dir: Path | str = PATIENTS_DIR) -> dict | None:
    path = Path(patients_dir) / f"{pid}.json"
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def list_patients(patients_dir: Path | str = PATIENTS_DIR, logs_dir: Path | str = LOGS_DIR) -> list[dict]:
    """Saved profiles, plus a minimal profile for any user_id that only
    has session logs (sessions recorded before profiles existed), sorted
    by name."""
    profiles = {}
    for path in sorted(Path(patients_dir).glob("*.json")):
        try:
            profile = json.loads(path.read_text())
            profiles[profile["id"]] = profile
        except (OSError, ValueError, KeyError):
            continue
    for summary_file in Path(logs_dir).glob("*.summary.json"):
        try:
            uid = json.loads(summary_file.read_text()).get("user_id")
        except (OSError, ValueError):
            continue
        if uid and uid not in profiles:
            profiles[uid] = {"id": uid, "name": uid, "notes": "", "created": None}
    return sorted(profiles.values(), key=lambda p: p.get("name", p["id"]).lower())
