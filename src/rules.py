"""Rule-based live scorer. Checks measured per-rep features against
physiotherapist-tunable thresholds in config/exercises/{exercise}.json --
no model, no training data, no UI-PRMD dependency. Built because
scripts/diagnose_misclassification.py showed the UI-PRMD-trained
classifier (src/classifier.py) is systematically biased on live webcam
reps; this module is the default scorer for app.py instead. Must not
import classifier.py or pose_estimation.py (module independence).

Rule sets are per exercise (RULE_IDS_BY_EXERCISE, selected by
config["exercise"], default shoulder_abduction):
  shoulder_abduction: peak_angle, elbow_straight, trunk_lean, tempo
  shoulder_rotation:  rotation_range, elbow_bent, trunk_lean, tempo

Two scoring modes, selected by config["mode"]:
  "absolute" (default, omitted "mode" key means this too): fixed
    thresholds, same for every patient. Abduction: target_peak_deg
    +/- tolerance_deg, min_elbow_straight_deg, max_trunk_lean_deg,
    tempo_min_s/tempo_max_s. Rotation: min_rotation_range_deg,
    elbow_target_deg +/- elbow_tolerance_deg, max_trunk_lean_deg,
    tempo_min_s/tempo_max_s.
  "reference_relative": tol_peak_deg/tol_elbow_deg/tol_trunk_deg/
    tol_tempo_frac (rotation: tol_range_deg/tol_elbow_dev_deg/
    tol_trunk_deg/tol_tempo_frac), applied relative to a Reference (median peak_angle/
    elbow_min/trunk_max/tempo_s over K reps -- see build_reference()/
    save_reference()/load_reference() below). Falls back to "absolute"
    (using the SAME config's absolute keys) if no reference is supplied
    -- score_rep() reports this fallback via the returned "warning" key,
    it never raises for a missing reference.
"""

import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

from src.statuses import RuleStatus

CONFIG_DIR = Path("config/exercises")
REFERENCE_DIR = Path("data/references")
DEFAULT_REFERENCE_K = 3
# Bumped whenever a feature a Reference stores is measured differently, so
# older references can be recognised instead of silently mis-scoring.
# 1 = no version field (trunk lean used MediaPipe depth); 2 = trunk lean in
# the image plane (x/y only, commit f091e1e): correct reps read ~2-7 deg
# instead of ~14-20, so a v1 trunk_max would make trunk_lean almost never fail.
REFERENCE_FEATURE_VERSION = 2

# Rule set per exercise. config["exercise"] selects the set; a config
# with no "exercise" key is treated as shoulder_abduction (the original,
# and for a long time the only, rules config).
DEFAULT_EXERCISE = "shoulder_abduction"
RULE_IDS_BY_EXERCISE = {
    "shoulder_abduction": ["peak_angle", "elbow_straight", "trunk_lean", "tempo"],
    # Rotation (UI-PRMD movement 9): the forearm sweeps about the humeral
    # axis with the elbow held bent at ~90 deg. rotation_range = arc the
    # rotation angle sweeps over the rep (max - min); elbow_bent = the
    # worst |elbow - elbow_target_deg| over the rep.
    "shoulder_rotation": ["rotation_range", "elbow_bent", "trunk_lean", "tempo"],
}
# Kept for backward compatibility: the abduction rule ids.
RULE_IDS = RULE_IDS_BY_EXERCISE[DEFAULT_EXERCISE]
DEFAULT_ELBOW_TARGET_DEG = 90.0

# Which joint roles each rule's underlying feature depends on -- the
# single source of truth for what the confidence gate must check before
# a frame is trusted for scoring. feature_extraction.check_confidence()
# takes required_joint_roles() instead of re-hardcoding this list, so
# the two can't drift apart the way they did before (elbow_straight
# depends on compute_elbow_angle(), which needs the wrist, but the old
# confidence gate for shoulder_abduction never checked it).
REQUIRED_ROLES_BY_RULE = {
    "peak_angle": {"shoulder", "elbow", "hip"},
    "elbow_straight": {"shoulder", "elbow", "wrist"},
    "trunk_lean": {"shoulder", "hip"},
    "tempo": set(),
    # compute_shoulder_rotation_angle() uses shoulder, elbow, wrist, hip.
    "rotation_range": {"shoulder", "elbow", "wrist", "hip"},
    "elbow_bent": {"shoulder", "elbow", "wrist"},
}


def rule_ids_for(exercise: str = DEFAULT_EXERCISE) -> list[str]:
    if exercise not in RULE_IDS_BY_EXERCISE:
        raise ValueError(f"No rule set defined for exercise '{exercise}'")
    return RULE_IDS_BY_EXERCISE[exercise]


def config_exercise(config: dict) -> str:
    return config.get("exercise", DEFAULT_EXERCISE)


# Minimum reference_relative tolerances. A tolerance derived as the p95
# of one-sided deviations over a handful of calibration reps can come out
# near zero (REHAB24-6: tol_elbow_deg = 0.4 deg from 9 reps), far below
# the frame-to-frame noise of a MediaPipe joint angle, so almost every
# correct rep then fails that rule. Derivation scripts take
# max(derived, floor). These are provisional engineering floors (on the
# order of the angle noise seen live), not clinical values -- except the
# tempo floor, see below.
TOLERANCE_FLOORS = {
    "tol_peak_deg": 8.0,
    "tol_elbow_deg": 8.0,
    "tol_trunk_deg": 4.0,
    # Tempo: how much a person's rep duration varies within a session. Was an
    # engineering 0.20; now 0.28 = the p95 tempo deviation measured on
    # REHAB24-6's calibration subjects (independent people; 0.281 in
    # config/exercises/benchmarks/rehab24_abduction_reference.json), which is
    # also the live app's tol_tempo_frac. A very even calibration clip gave a
    # raw p95 of 0.14 (own clips, second sitting), and the 0.20 floor then
    # failed 4/10 correct reps that were only 15-23% quicker than the reference.
    "tol_tempo_frac": 0.28,
    "tol_range_deg": 10.0,
    "tol_elbow_dev_deg": 8.0,
}


def apply_tolerance_floor(key: str, derived: float | None) -> float | None:
    """max(derived, TOLERANCE_FLOORS[key]); None passes through (no data)."""
    if derived is None:
        return None
    return max(float(derived), TOLERANCE_FLOORS[key])


def required_joint_roles(exercise: str = DEFAULT_EXERCISE) -> set[str]:
    """Union of every active rule's required joint roles for `exercise`."""
    roles = set()
    for rule_id in rule_ids_for(exercise):
        roles |= REQUIRED_ROLES_BY_RULE[rule_id]
    return roles


def load_config(exercise: str) -> dict:
    path = CONFIG_DIR / f"{exercise}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"No rules config for exercise '{exercise}' at {path} -- "
            f"only exercises with a config/exercises/{{exercise}}.json file "
            f"can use --scorer rules."
        )
    return json.loads(path.read_text())


def _value(config: dict, key: str) -> float:
    return config[key]["value"]


def _absolute_bounds(config: dict) -> dict:
    if config_exercise(config) == "shoulder_rotation":
        return {
            "rotation_range": (_value(config, "min_rotation_range_deg"), float("inf")),
            "elbow_bent": (0.0, _value(config, "elbow_tolerance_deg")),
            "trunk_lean": (0.0, _value(config, "max_trunk_lean_deg")),
            "tempo": (_value(config, "tempo_min_s"), _value(config, "tempo_max_s")),
        }
    target_peak = _value(config, "target_peak_deg")
    tolerance = _value(config, "tolerance_deg")
    min_elbow = _value(config, "min_elbow_straight_deg")
    max_trunk = _value(config, "max_trunk_lean_deg")
    tempo_min = _value(config, "tempo_min_s")
    tempo_max = _value(config, "tempo_max_s")
    return {
        "peak_angle": (target_peak - tolerance, target_peak + tolerance),
        "elbow_straight": (min_elbow, 180.0),
        "trunk_lean": (0.0, max_trunk),
        "tempo": (tempo_min, tempo_max),
    }


def _reference_relative_bounds(config: dict, reference: dict) -> dict:
    medians = reference["medians"]
    if config_exercise(config) == "shoulder_rotation":
        missing = {"angle_range", "elbow_dev_max", "trunk_max", "tempo_s"} - set(medians)
        if missing:
            raise ValueError(f"reference '{reference.get('name')}' lacks rotation medians {sorted(missing)} -- "
                             "re-record it with this version of build_reference()")
        ref_tempo = medians["tempo_s"]
        tol_tempo_frac = _value(config, "tol_tempo_frac")
        return {
            # range: lower bound only (a bigger arc than the reference is fine).
            "rotation_range": (medians["angle_range"] - _value(config, "tol_range_deg"), float("inf")),
            # elbow: may drift from 90 deg up to the reference's own drift + tol.
            "elbow_bent": (0.0, medians["elbow_dev_max"] + _value(config, "tol_elbow_dev_deg")),
            "trunk_lean": (float("-inf"), medians["trunk_max"] + _value(config, "tol_trunk_deg")),
            "tempo": (ref_tempo * (1 - tol_tempo_frac), ref_tempo * (1 + tol_tempo_frac)),
        }
    tol_peak = _value(config, "tol_peak_deg")
    tol_elbow = _value(config, "tol_elbow_deg")
    tol_trunk = _value(config, "tol_trunk_deg")
    tol_tempo_frac = _value(config, "tol_tempo_frac")
    ref_tempo = medians["tempo_s"]
    return {
        # peak/elbow: lower bound only (no upper bound -- more range of
        # motion than the reference is never penalized here).
        "peak_angle": (medians["peak_angle"] - tol_peak, float("inf")),
        "elbow_straight": (medians["elbow_min"] - tol_elbow, float("inf")),
        # trunk: upper bound only (less lean than the reference is fine).
        "trunk_lean": (float("-inf"), medians["trunk_max"] + tol_trunk),
        "tempo": (ref_tempo * (1 - tol_tempo_frac), ref_tempo * (1 + tol_tempo_frac)),
    }


def score_rep(rep: dict, config: dict, fps: float, reference: dict | None = None) -> dict:
    """rep: {"angle_deg": [...], "elbow_angle_deg": [...], "trunk_lean_deg":
    [...], "valid_fraction": float}. The three feature lists are one
    value per VALID (confidence-gated) frame of the completed repetition,
    all equal length -- frames below the visibility gate are excluded
    before this is called (see app.py's process_frame()).
    valid_fraction is valid_frames / total_frames_in_the_rep's_span
    (including frames the gate rejected), supplied by the caller since
    only it tracks the rejected frames.
    fps: frames/sec of the source video or webcam, used to convert the
    rep's frame count into a tempo in seconds.
    reference: a Reference dict (see build_reference()/load_reference()),
    used only when config["mode"] == "reference_relative". Ignored
    entirely in "absolute" mode (the default). If mode is
    "reference_relative" but reference is None, falls back to this same
    config's absolute keys (target_peak_deg etc.) and reports that via
    the returned "warning" key -- never raises for a missing reference.

    Returns {"status": "pass" | "fail" | "insufficient_data",
    "failed_rules": [rule_id, ...], "rules": {rule_id: {"measured":
    float, "allowed": [lo, hi], "passed": bool}}, "valid_fraction": float,
    "cue": str | None, "warning": str | None}. Rules are still computed
    even when status is "insufficient_data" (useful for calibration-set
    reporting), but that status itself must never be read as a pass or
    a fail.
    """
    angle = rep["angle_deg"]
    elbow = rep["elbow_angle_deg"]
    trunk = rep["trunk_lean_deg"]
    valid_fraction = rep["valid_fraction"]
    if not (len(angle) == len(elbow) == len(trunk)) or len(angle) == 0:
        raise ValueError("rep's angle_deg/elbow_angle_deg/trunk_lean_deg must be equal-length and non-empty")

    min_valid_fraction = _value(config, "min_valid_fraction")
    mode = config.get("mode", "absolute")

    warning = None
    exercise = config_exercise(config)
    if mode == "reference_relative" and reference is not None and reference.get("exercise", exercise) != exercise:
        warning = (f"reference '{reference.get('name')}' was recorded for {reference.get('exercise')}, not "
                   f"{exercise} -- falling back to absolute thresholds.")
        bounds = _absolute_bounds(config)
    elif mode == "reference_relative" and reference is not None:
        bounds = _reference_relative_bounds(config, reference)
    else:
        if mode == "reference_relative" and reference is None:
            warning = "reference_relative mode requested but no reference was supplied -- falling back to absolute thresholds."
        bounds = _absolute_bounds(config)

    summary = rep_summary_features(rep, fps, elbow_target_for(config))
    measured = {
        "peak_angle": summary["peak_angle"], "elbow_straight": summary["elbow_min"],
        "rotation_range": summary["angle_range"], "elbow_bent": summary["elbow_dev_max"],
        "trunk_lean": summary["trunk_max"], "tempo": summary["tempo_s"],
    }

    rules = {
        rule_id: {
            "measured": measured[rule_id],
            "allowed": [lo, hi],
            "passed": lo <= measured[rule_id] <= hi,
        }
        for rule_id, (lo, hi) in bounds.items()
    }

    failed_rules = [rule_id for rule_id, r in rules.items() if not r["passed"]]

    if valid_fraction < min_valid_fraction:
        return {
            "status": RuleStatus.INSUFFICIENT_DATA.value, "failed_rules": failed_rules, "rules": rules,
            "valid_fraction": valid_fraction, "cue": config["cues"].get("insufficient_data"), "warning": warning,
        }
    return {
        "status": (RuleStatus.PASS if not failed_rules else RuleStatus.FAIL).value,
        "failed_rules": failed_rules, "rules": rules,
        "valid_fraction": valid_fraction, "cue": None, "warning": warning,
    }



def experimental_rules(config: dict) -> set[str]:
    """Rule ids the exercise config marks as not validated (key
    "experimental_rules"). They are still measured and shown, but
    reliable_verdict() leaves them out and the UI speaks no cue for
    them: own-clip evaluation found them wrong on most correct reps."""
    return set(config.get("experimental_rules", {}).get("value", []))


def validated_rules(exercise: str, config: dict) -> list[str]:
    """The exercise's rules that decide pass/fail (experimental ones left out)."""
    experimental = experimental_rules(config)
    return [r for r in RULE_IDS_BY_EXERCISE[exercise] if r not in experimental]


def reliable_verdict(result: dict, config: dict) -> dict:
    """score_rep()'s result restricted to the validated rules:
    {"status", "failed_rules", "experimental_failed"}. Identical to the
    plain result for a config with no experimental rules."""
    experimental = experimental_rules(config)
    failed = [r for r in result["failed_rules"] if r not in experimental]
    status = result["status"]
    if status != RuleStatus.INSUFFICIENT_DATA.value:
        status = (RuleStatus.FAIL if failed else RuleStatus.PASS).value
    return {"status": status, "failed_rules": failed,
            "experimental_failed": [r for r in result["failed_rules"] if r in experimental]}

# ---------------------------------------------------------------------------
# Reference: median peak_angle/elbow_min/trunk_max/tempo_s over K reps,
# used by "reference_relative" mode above.
# ---------------------------------------------------------------------------

SUMMARY_FEATURES = ("peak_angle", "elbow_min", "trunk_max", "tempo_s", "angle_range", "elbow_dev_max")


def elbow_target_for(config: dict) -> float:
    return config["elbow_target_deg"]["value"] if "elbow_target_deg" in config else DEFAULT_ELBOW_TARGET_DEG


def rep_summary_features(rep: dict, fps: float, elbow_target_deg: float = DEFAULT_ELBOW_TARGET_DEG) -> dict:
    """Per-rep aggregates score_rep() checks, exposed so a Reference can
    be built from K real reps' own measurements. peak_angle/elbow_min/
    trunk_max/tempo_s are the abduction features; angle_range (max - min
    of angle_deg) and elbow_dev_max (worst |elbow - elbow_target_deg|)
    are the rotation features. All are always computed."""
    angle, elbow = rep["angle_deg"], rep["elbow_angle_deg"]
    return {
        "peak_angle": max(angle), "elbow_min": min(elbow),
        "trunk_max": max(rep["trunk_lean_deg"]), "tempo_s": len(angle) / fps,
        "angle_range": max(angle) - min(angle),
        "elbow_dev_max": max(abs(e - elbow_target_deg) for e in elbow),
    }


def build_reference(name: str, exercise: str, reps: list[dict], fps: float,
                    elbow_target_deg: float = DEFAULT_ELBOW_TARGET_DEG) -> dict:
    """Median of rep_summary_features() over `reps` (K repetitions --
    e.g. captured once at the start of a patient's session, or a
    therapist's own demonstration). Raises ValueError if reps is empty
    -- a reference needs at least one rep to be meaningful."""
    if not reps:
        raise ValueError("build_reference() needs at least one rep")
    summaries = [rep_summary_features(rep, fps, elbow_target_deg) for rep in reps]
    medians = {
        col: float(statistics.median(s[col] for s in summaries))
        for col in SUMMARY_FEATURES
    }
    return {
        "name": name, "exercise": exercise, "k_reps": len(reps),
        "created": datetime.now(timezone.utc).isoformat(), "medians": medians,
        "feature_version": REFERENCE_FEATURE_VERSION,
    }


def reference_is_current(reference: dict) -> bool:
    """False for a reference measured with an older feature definition
    (see REFERENCE_FEATURE_VERSION): it should be recorded again."""
    return reference.get("feature_version", 1) >= REFERENCE_FEATURE_VERSION


def save_reference(reference: dict, references_dir: Path = REFERENCE_DIR) -> Path:
    references_dir.mkdir(parents=True, exist_ok=True)
    path = references_dir / f"{reference['name']}.json"
    path.write_text(json.dumps(reference, indent=2))
    return path


def load_reference(path: Path | str) -> dict:
    return json.loads(Path(path).read_text())


class CueCooldown:
    """Tracks the last time each cue id fired so the same cue isn't
    repeated more than once per cooldown_s seconds."""

    def __init__(self, cooldown_s: float):
        self.cooldown_s = cooldown_s
        self._last_fired: dict[str, float] = {}

    def should_fire(self, cue_id: str, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        last = self._last_fired.get(cue_id)
        return last is None or (now - last) >= self.cooldown_s

    def record(self, cue_id: str, now: float | None = None) -> None:
        self._last_fired[cue_id] = time.monotonic() if now is None else now

    def cues_to_speak(self, failed_rules: list[str], cue_text: dict, now: float | None = None) -> list[str]:
        """Given a rep's failed rule ids, return the cue strings allowed
        to fire right now (not in cooldown) and mark them as fired."""
        now = time.monotonic() if now is None else now
        messages = []
        for rule_id in failed_rules:
            if rule_id in cue_text and self.should_fire(rule_id, now):
                messages.append(cue_text[rule_id])
                self.record(rule_id, now)
        return messages
