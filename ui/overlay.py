"""Live video overlay: the patient's skeleton, the joints each rule
looks at, and the live angles, drawn on the frame so the patient can see
what the coach is measuring. Display only; nothing here feeds scoring.

Joint colours follow the LAST completed rep's verdict per rule (green
passed, red failed, grey experimental, teal before any rep). A per-frame
red/green would mislead: e.g. "arm height" is judged on the rep's peak,
so the arm is legitimately "too low" for most of every rep.
"""

from __future__ import annotations

import cv2
import numpy as np

from src.feature_extraction import MIN_VISIBILITY, select_side

# BGR
TEAL, GREEN, RED, GREY = (128, 118, 15), (60, 180, 75), (60, 60, 220), (150, 150, 150)
WHITE, DARK, ORANGE = (245, 245, 245), (35, 35, 35), (0, 165, 255)

L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP = 11, 12, 13, 14, 15, 16, 23, 24
BONES = [(L_SH, R_SH), (L_SH, L_EL), (L_EL, L_WR), (R_SH, R_EL), (R_EL, R_WR),
         (L_SH, L_HIP), (R_SH, R_HIP), (L_HIP, R_HIP)]

# Which joints each rule is about, as roles on the working (selected) side;
# "trunk" means the shoulder and hip midpoints (bilateral).
RULE_JOINTS = {
    "peak_angle": ("shoulder", "elbow"),
    "elbow_straight": ("elbow",),
    "rotation_range": ("wrist",),
    "elbow_bent": ("elbow",),
    "trunk_lean": ("trunk",),
}


def rule_colours(rule_ids, last_result: dict | None, experimental: set[str]) -> dict[str, tuple]:
    """rule id -> BGR colour from the last scored rep (see module docstring)."""
    colours = {}
    for rule in rule_ids:
        if rule in experimental:
            colours[rule] = GREY
        elif last_result is None or rule not in last_result.get("rules", {}):
            colours[rule] = TEAL
        else:
            colours[rule] = GREEN if last_result["rules"][rule]["passed"] else RED
    return colours


def _label(img, text: str, org: tuple[int, int], colour: tuple, scale: float, degrees: bool = True) -> None:
    """A dark box with `text` (plus a drawn degree mark: Hershey fonts
    have no "°"), clamped inside the image, outlined in `colour`."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    thick = max(1, int(round(scale * 2)))
    (w, h), base = cv2.getTextSize(text, font, scale, thick)
    deg_r = max(2, int(h * 0.18))
    box_w = w + (3 * deg_r + 2 if degrees else 0)
    x, y = org
    x = int(min(max(4, x), img.shape[1] - box_w - 8))
    y = int(min(max(h + 6, y), img.shape[0] - base - 4))
    cv2.rectangle(img, (x - 4, y - h - 5), (x + box_w + 4, y + base + 2), DARK, -1)
    cv2.rectangle(img, (x - 4, y - h - 5), (x + box_w + 4, y + base + 2), colour, max(1, thick - 1))
    cv2.putText(img, text, (x, y), font, scale, WHITE, thick, cv2.LINE_AA)
    if degrees:
        cv2.circle(img, (x + w + 2 * deg_r, y - h + deg_r), deg_r, WHITE, max(1, thick - 1), cv2.LINE_AA)


def draw_pose_overlay(frame, normalized, exercise: str, readings: dict | None, colours: dict[str, tuple],
                      mirror: bool = False):
    """Return a copy of `frame` with the skeleton, rule joints and live
    readouts drawn on it. `normalized`: the 33 image-space landmarks (or
    None). `readings`: pipeline.process_frame's parallel["last"] (or None).
    With mirror=True the image is flipped first (a mirror view is what
    people expect of a front camera) and the drawing follows it."""
    img = cv2.flip(frame, 1) if mirror else frame.copy()
    if normalized is None:
        return img
    h, w = img.shape[:2]
    # Sized for readability after the page scales the video down (a 1280 px
    # clip is shown ~600 px wide): text ~1.2 at 1280 px, ~0.6 at 640 px.
    scale = max(0.55, w / 1280 * 1.2)
    radius = max(6, int(w / 100))
    bone = max(3, int(w / 280))

    def px(i):
        x, y = normalized[i][0], normalized[i][1]
        return int(((1 - x) if mirror else x) * w), int(y * h)

    def seen(i):
        return normalized[i][3] >= MIN_VISIBILITY

    side = select_side(normalized)
    joint_colour = {}
    for rule, roles in RULE_JOINTS.items():
        if rule not in colours:
            continue
        for role in roles:
            joint_colour[role] = colours[rule]

    for a, b in BONES:
        if seen(a) and seen(b):
            working = {a, b} <= {side["shoulder"], side["elbow"], side["wrist"]}
            cv2.line(img, px(a), px(b), WHITE if working else GREY, bone * (2 if working else 1), cv2.LINE_AA)

    for role in ("shoulder", "elbow", "wrist", "hip"):
        i = side[role]
        colour = joint_colour.get(role, WHITE)
        if seen(i):
            cv2.circle(img, px(i), radius + 2, DARK, -1, cv2.LINE_AA)
            cv2.circle(img, px(i), radius, colour, -1, cv2.LINE_AA)
        else:  # below the 0.5 gate: hollow orange, so a hidden joint is obvious
            cv2.circle(img, px(i), radius, ORANGE, 2, cv2.LINE_AA)
    for i in (L_SH, R_SH, L_HIP, R_HIP, L_EL, R_EL, L_WR, R_WR):
        if seen(i) and i not in side.values():
            cv2.circle(img, px(i), max(2, radius // 2), GREY, -1, cv2.LINE_AA)

    if all(seen(i) for i in (L_SH, R_SH, L_HIP, R_HIP)):
        sh_mid = np.mean([px(L_SH), px(R_SH)], axis=0).astype(int)
        hip_mid = np.mean([px(L_HIP), px(R_HIP)], axis=0).astype(int)
        trunk_col = joint_colour.get("trunk", WHITE)
        cv2.line(img, tuple(hip_mid), tuple(sh_mid), trunk_col, bone, cv2.LINE_AA)
        cv2.line(img, tuple(hip_mid), (int(hip_mid[0]), int(hip_mid[1] - (hip_mid[1] - sh_mid[1]) * 1.1)),
                 GREY, 1, cv2.LINE_AA)  # vertical reference for trunk lean
    else:
        hip_mid = None

    if readings:
        angle_name = "Rotation" if exercise == "shoulder_rotation" else "Arm"
        if readings.get("angle_deg") is not None and seen(side["shoulder"]):
            sx, sy = px(side["shoulder"])
            _label(img, f"{angle_name} {readings['angle_deg']:.0f}", (sx + (-170 if mirror else 18), sy - 18),
                   joint_colour.get("shoulder", joint_colour.get("wrist", WHITE)), scale)
        if readings.get("elbow_deg") is not None and seen(side["elbow"]):
            ex, ey = px(side["elbow"])
            _label(img, f"Elbow {readings['elbow_deg']:.0f}", (ex + 18, ey + 30), joint_colour.get("elbow", WHITE),
                   scale)
        if readings.get("trunk_deg") is not None and hip_mid is not None:
            _label(img, f"Trunk {readings['trunk_deg']:.0f}", (int(hip_mid[0]) + 18, int(hip_mid[1])),
                   joint_colour.get("trunk", WHITE), scale)
    return img
