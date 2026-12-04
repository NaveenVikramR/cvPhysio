"""scripts/retest_reliability.py: the repeatability statistics."""

import math

import pytest

from scripts.retest_reliability import retest_stats


def test_retest_stats_by_hand():
    s = retest_stats([1.0, 3.0], [4.0, 6.0])  # SDs sqrt(2) each, means 2 and 5
    assert s["shift"] == pytest.approx(3.0)
    assert s["sd_within"] == pytest.approx(math.sqrt(2))
    assert s["shift_sd"] == pytest.approx(3 / math.sqrt(2))
    assert s["mdc95"] == pytest.approx(1.96 * 2)


def test_retest_stats_needs_two_reps_per_session():
    with pytest.raises(ValueError):
        retest_stats([1.0], [2.0, 3.0])
