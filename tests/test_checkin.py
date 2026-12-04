"""Patient check-in (pain, difficulty, note) and physio reply, stored in a
session's summary JSON; the provisional pain flag."""

import json

import pytest

from src.tracking import (RepRecord, SessionTracker, high_pain, load_history, pain_rising, save_physio_reply,
                          save_session_feedback)


def _session(tmp_path, user="p01"):
    tracker = SessionTracker(user, "shoulder_abduction", scoring_mode="absolute")
    tracker.add_rep(RepRecord("shoulder_abduction", "RIGHT", 100.0, "pass", None, failed_rules=""))
    return tracker.save(tmp_path).with_suffix(".summary.json")


def test_round_trip_and_old_summaries_still_load(tmp_path):
    summary_file = _session(tmp_path)
    (history,) = load_history("p01", tmp_path)  # an old-style summary: none of the new fields
    assert "pain_0_10" not in history and history["summary_file"] == str(summary_file)
    assert not high_pain(history) and pain_rising([history]) is None

    save_session_feedback(summary_file, pain=4, difficulty="Hard", note="  twinge at the top  ")
    save_physio_reply(summary_file, "Keep the arc smaller this week.")
    (history,) = load_history("p01", tmp_path)
    assert (history["pain_0_10"], history["difficulty"], history["patient_note"]) == (4, "Hard", "twinge at the top")
    assert history["physio_reply"] == "Keep the arc smaller this week."
    assert history["note_at"] and history["reply_at"]
    assert history["total_reps"] == 1  # the session's own results are untouched
    assert not list(tmp_path.glob("*.tmp"))


def test_skipped_pain_and_long_note(tmp_path):
    summary_file = _session(tmp_path)
    saved = save_session_feedback(summary_file, pain=None, note="x" * 900)
    assert saved["pain_0_10"] is None and len(saved["patient_note"]) == 500
    assert json.loads(summary_file.read_text())["difficulty"] is None


@pytest.mark.parametrize("pain, difficulty", [(11, None), (-1, None), (3.5, None), (True, None), (2, "Brutal")])
def test_bad_input_is_refused_and_nothing_written(tmp_path, pain, difficulty):
    summary_file = _session(tmp_path)
    before = summary_file.read_text()
    with pytest.raises(ValueError):
        save_session_feedback(summary_file, pain=pain, difficulty=difficulty)
    assert summary_file.read_text() == before


def test_high_pain_is_above_five():
    assert high_pain({"pain_0_10": 6}) and not high_pain({"pain_0_10": 5}) and not high_pain({"pain_0_10": None})


@pytest.mark.parametrize("ratings, expected", [
    ([2, 4, 6], [2, 4, 6]),
    ([1, 2, 4, 6], [2, 4, 6]),        # only the last three count
    ([2, None, 4, None, 6], [2, 4, 6]),  # unrated sessions are skipped
    ([2, 4, 4], None),                 # must rise every time
    ([6, 4, 2], None),
    ([3, 5], None),                    # fewer than three ratings
])
def test_pain_rising(ratings, expected):
    history = [{"pain_0_10": r} if r is not None else {} for r in ratings]
    assert pain_rising(history) == expected
