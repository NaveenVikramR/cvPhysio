"""scripts/rotation_proxy_own_clips.py's proxy: image-plane forearm angle
from vertical, asin((wrist_x - elbow_x) / forearm_len_2d), in degrees."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from rotation_proxy_own_clips import proxy_deg  # noqa: E402


def test_vertical_forearm_is_zero():
    assert proxy_deg((0.0, 0.0), (0.0, 5.0)) == 0.0


def test_horizontal_forearm_is_plus_minus_90():
    assert proxy_deg((0.0, 0.0), (3.0, 0.0)) == 90.0
    assert proxy_deg((0.0, 0.0), (-3.0, 0.0)) == -90.0


def test_45_degrees_and_scale_invariance():
    assert math.isclose(proxy_deg((1.0, 1.0), (2.0, 2.0)), 45.0)
    assert math.isclose(proxy_deg((10.0, 10.0), (20.0, 20.0)), 45.0)


def test_zero_length_forearm_is_nan():
    assert math.isnan(proxy_deg((1.0, 1.0), (1.0, 1.0)))
