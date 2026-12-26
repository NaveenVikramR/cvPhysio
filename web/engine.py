"""Browser adapter: runs the unchanged src/ engine inside Pyodide.

web/worker.js loads this after copying src/ and config/ into Pyodide's file
system. It does per frame what app.py's live loop does with the rules scorer:
Session.process_frame() -> score_rep() -> apply_advisory_rules(). It holds no
thresholds, angles or rep logic of its own.
"""

import json

from src import rules
from src.feature_extraction import EXERCISES, load_angle_correction
from src.feedback import low_visibility_message, message_for_rules_result
from src.pipeline import Session, apply_advisory_rules, build_smoother, live_rep_fps

LANDMARK_COUNT = 33
FALLBACK_FPS = 30.0  # used by live_rep_fps() only if a rep has no measured duration


class WebEngine:
    def __init__(self, exercise: str, side: str = "auto"):
        if exercise not in EXERCISES:
            raise ValueError(f"Unknown exercise {exercise!r}")
        self.config = rules.load_config(exercise)
        self.required_roles = rules.required_joint_roles()
        self.smoother = build_smoother()
        self.session = Session(exercise, side=side, correction=load_angle_correction())
        self.session.start()
        self.rep_count = 0

    def process(self, values, t: float) -> dict:
        """values: 33 x (x, y, z, visibility) flattened, or None if no person
        was found. t: seconds, increasing."""
        landmarks = None
        if values is not None:
            if len(values) != LANDMARK_COUNT * 4:
                raise ValueError(f"expected {LANDMARK_COUNT * 4} values, got {len(values)}")
            landmarks = [tuple(values[i:i + 4]) for i in range(0, len(values), 4)]
        event, payload, visible, failed = self.session.process_frame(
            landmarks, self.smoother, t, self.required_roles)

        out = {"event": event, "state": self.session.detector.state, "reps": self.rep_count,
               "side": self.session.locked_side}
        if event == "rep_complete":
            self.rep_count += 1
            out["reps"] = self.rep_count
            out["rep"] = self._score(payload)
        elif event == "rep_discarded":
            out["discard"] = {"reason_code": str(payload["reason_code"]), "message": payload["message"]}
        out["message"] = self._message(landmarks, visible, failed)
        return out

    def _score(self, payload: dict) -> dict:
        rep = {key: payload[key] for key in
               ("angle_deg", "elbow_angle_deg", "trunk_lean_deg", "valid_fraction", "frame_t")}
        fps = live_rep_fps(payload, FALLBACK_FPS)
        result = apply_advisory_rules(rules.score_rep(rep, self.config, fps), self.config)
        return {"number": self.rep_count, "status": result["status"], "failed_rules": result["failed_rules"],
                "message": message_for_rules_result(result), "peak_deg": max(rep["angle_deg"]),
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


def process_json(values, t: float) -> str:
    return json.dumps(_engine.process(values, t))
