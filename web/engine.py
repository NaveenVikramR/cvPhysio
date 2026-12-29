"""Browser adapter: runs the unchanged src/ engine inside Pyodide.

web/worker.js loads this after copying src/ and config/ into Pyodide's file
system. It does per frame what app.py's live loop does with the rules scorer:
Session.process_frame() -> score_rep() -> apply_advisory_rules(). Its only
setting of its own is DETECTOR, the rep-detector options used on phones.
"""

import json

from src import rules
from src.feature_extraction import EXERCISES, LEFT, RIGHT, check_confidence, extract_features, load_angle_correction
from src.feedback import low_visibility_message, message_for_rules_result
from src.pipeline import Session, apply_advisory_rules, build_smoother, live_rep_fps

LANDMARK_COUNT = 33
# Unlike app.py, which keeps the original detector: chosen by scripts/web_detector_check.py
# after the second phone test. See docs/web_app.md, "Second phone test".
DETECTOR = {"baseline": "stable", "max_rest_deg": 45.0}
FALLBACK_FPS = 30.0  # used by live_rep_fps() only if a rep has no measured duration


def unpack(values) -> list[tuple] | None:
    if values is None:
        return None
    if len(values) != LANDMARK_COUNT * 4:
        raise ValueError(f"expected {LANDMARK_COUNT * 4} values, got {len(values)}")
    return [tuple(values[i:i + 4]) for i in range(0, len(values), 4)]


def position(values, exercise: str) -> dict:
    """Before the exercise starts: is at least one whole arm in view? Uses the
    same visibility gate as scoring, and never touches a session."""
    landmarks = unpack(values)
    if landmarks is None:
        return {"ok": False, "message": "I can't see you. Step into view."}
    checks = [check_confidence(landmarks, side, exercise, rules.required_joint_roles()) for side in (RIGHT, LEFT)]
    if any(ok for ok, _ in checks):
        return {"ok": True, "message": "I can see you."}
    return {"ok": False, "message": low_visibility_message(min((failed for _, failed in checks), key=len))}


def target_range(exercise: str) -> list[float]:
    config = rules.load_config(exercise)
    target, tolerance = config["target_peak_deg"]["value"], config["tolerance_deg"]["value"]
    return [target - tolerance, target + tolerance]


def spoken_result(result: dict, config: dict) -> str:
    """One short cue per rep. The config's peak_angle cue only says to raise the
    arm, which is wrong for a rep that went too high, so that case is told apart."""
    if result["status"] == "pass":
        tips = [config["cues"][rule] for rule in result["advisory_failed"]]
        return " Tip: ".join(["Good.", *tips[:1]])
    if result["status"] == "insufficient_data":
        return config["cues"]["insufficient_data"]
    rule = result["failed_rules"][0]
    if rule == "peak_angle":
        measured = result["rules"]["peak_angle"]
        if measured["measured"] > measured["allowed"][1]:
            return "Too high. Stop at shoulder height."
        return "A little higher, to shoulder height."
    return config["cues"][rule]


def raise_seconds(angles: list[float], frame_t: list[float]) -> float:
    """From the rep's first frame until the arm is 90% of the way to its peak:
    tells a slow raise from a quick one that was then held."""
    nearly_up = angles[0] + 0.9 * (max(angles) - angles[0])
    return frame_t[next(i for i, angle in enumerate(angles) if angle >= nearly_up)] - frame_t[0]


class WebEngine:
    def __init__(self, exercise: str, side: str = "auto"):
        if exercise not in EXERCISES:
            raise ValueError(f"Unknown exercise {exercise!r}")
        self.config = rules.load_config(exercise)
        self.required_roles = rules.required_joint_roles()
        self.smoother = build_smoother()
        self.exercise = exercise
        self.correction = load_angle_correction()
        self.session = Session(exercise, side=side, correction=self.correction, detector=DETECTOR)
        self.session.start()
        self.rep_count = 0

    def process(self, values, t: float) -> dict:
        """values: 33 x (x, y, z, visibility) flattened, or None if no person
        was found. t: seconds, increasing."""
        landmarks = unpack(values)
        event, payload, visible, failed = self.session.process_frame(
            landmarks, self.smoother, t, self.required_roles)

        out = {"event": event, "state": self.session.detector.state, "reps": self.rep_count,
               "side": self.session.locked_side, "angle_deg": self._angle(landmarks)}
        if event == "rep_complete":
            self.rep_count += 1
            out["reps"] = self.rep_count
            out["rep"] = self._score(payload)
        elif event == "rep_discarded":
            out["discard"] = {"reason_code": str(payload["reason_code"]), "message": payload["message"]}
        out["message"] = self._message(landmarks, visible, failed)
        return out

    def _angle(self, landmarks) -> float | None:
        """The angle to show live. Before the arm is locked, the more raised one."""
        sides = [self.session.locked_side] if self.session.locked_side else ["RIGHT", "LEFT"]
        found = [extract_features(landmarks, self.exercise, side, self.correction) for side in sides]
        return max((f["angle_deg"] for f in found if f), default=None)

    def _score(self, payload: dict) -> dict:
        rep = {key: payload[key] for key in
               ("angle_deg", "elbow_angle_deg", "trunk_lean_deg", "valid_fraction", "frame_t")}
        fps = live_rep_fps(payload, FALLBACK_FPS)
        result = apply_advisory_rules(rules.score_rep(rep, self.config, fps), self.config)
        return {"number": self.rep_count, "status": result["status"], "failed_rules": result["failed_rules"],
                "advisory_failed": result["advisory_failed"], "raise_s": raise_seconds(rep["angle_deg"], rep["frame_t"]),
                "message": message_for_rules_result(result), "say": spoken_result(result, self.config), "peak_deg": max(rep["angle_deg"]),
                "duration_s": payload["duration_s"], "frames": len(rep["angle_deg"])}

    def _message(self, landmarks, visible: bool, failed: list[int]) -> str:
        detector = self.session.detector
        if detector.state == "CALIBRATING" and detector.calibration_hint():
            return detector.calibration_hint()
        if landmarks is None:
            return "No person detected."
        if not visible:
            return low_visibility_message(failed)
        return {"CALIBRATING": "Stand still, arms down...", "MOVING": "Repetition in progress...",
                "RESTING": "Ready: raise your arm."}[detector.state]


_engine = None


def start(exercise: str, side: str) -> None:
    global _engine
    _engine = WebEngine(exercise, side)


def position_json(values, exercise: str) -> str:
    return json.dumps(position(values, exercise))


def process_json(values, t: float) -> str:
    return json.dumps(_engine.process(values, t))
