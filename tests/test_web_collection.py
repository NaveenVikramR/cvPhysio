"""Guided web tests: the collector (collector/Code.gs), run in Node with stand-ins for
Google's services, and the evaluator that replays what it stored."""

import copy
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from scripts import evaluate_web_tests as ev
from tests.test_web_engine import _frame

ROOT = Path(__file__).resolve().parent.parent
SPECS = json.loads((ROOT / "web" / "tests.json").read_text(encoding="utf-8"))


def make_test(peak=88, done=5, moved=5, participant="P01", test="normal", number=1):
    """A sent test at 30 frames/s: `moved` reps, the voice cueing 5."""
    angles, cues = [5.0] * 45, []
    for rep in range(5):
        cues.append({"t": len(angles) / 30, "cue": "up", "rep": rep + 1})
        up = [5 + (peak - 5) * i / 45 for i in range(46)] if rep < moved else [5.0] * 46
        angles += up + up[::-1] + [5.0] * 58
    flat = [_frame(a) for a in angles]
    points = [[round(f[j * 4 + k] * (100 if k == 3 else 10000)) for j in ev.SENT_POINTS for k in range(4)] for f in flat]
    return {"schema": 1, "id": f"00000000-0000-4000-8000-{number:012d}", "participant": participant, "test": test,
            "exercise": "shoulder_abduction", "version": "6 (abc12345)", "actual_reps": done, "problem": False, "consent": True,
            "device": {"browser": "iPhone", "fps": 30.0}, "go_t": 0.0, "cues": cues,
            "frames": {"t": [round(i * 1000 / 30) for i in range(len(angles))], "points": points},
            "live": {"reps": [], "discards": 0}, "received": "2026-12-26T00:00:00Z"}


def test_replay_matches_the_engine_on_full_data():
    test = make_test()
    engine = ev.web_engine.WebEngine("shoulder_abduction")
    full = []
    for ms, packed in zip(test["frames"]["t"], test["frames"]["points"]):
        values = ev.unpack_points(packed)
        for joint in set(range(33)) - set(ev.SENT_POINTS):
            values[joint * 4:joint * 4 + 4] = [0.3, 0.3, 0.3, 0.9]  # points that aren't sent must not matter
        full.append(engine.process(values, ms / 1000))
    expected = [r["rep"] for r in full if "rep" in r]
    assert [{k: v for k, v in r.items() if k != "mid"} for r in ev.replay(test)] == expected
    assert len(expected) == 5


def test_no_person_frames_survive():
    test = make_test()
    test["frames"]["points"][3] = None
    assert len(ev.replay(test)) == 5


def test_missed_and_extra_reps_are_told_apart():
    test = {"actual_reps": 2, "cues": [{"t": 0, "cue": "up"}, {"t": 2, "cue": "down"}, {"t": 5, "cue": "up"}]}
    assert ev.match_cues(test, [{"mid": 2}, {"mid": 7}]) == {"missed": 0, "extra": 0}
    assert ev.match_cues(test, [{"mid": 1}, {"mid": 3}]) == {"missed": 1, "extra": 1}  # the totals agree, the reps don't
    assert ev.match_cues({**test, "actual_reps": 3}, []) is None


@pytest.mark.parametrize("name, peak", [("normal", 88), ("low", 60), ("high", 130)])
def test_verdict_is_compared_with_what_was_asked(name, peak):
    row = ev.score(make_test(peak=peak, test=name), SPECS[name])
    assert (row["counted"], row["judged"], row["as_asked"]) == (5, 5, 5)
    assert row["cues"] == {"missed": 0, "extra": 0}


def test_quick_raises_are_flagged_in_the_slow_test():
    quick = ev.score(make_test(test="slow"), {**SPECS["slow"], "min_raise_s": 1.6})
    slow = ev.score(make_test(test="slow"), {**SPECS["slow"], "min_raise_s": 0.5})
    assert quick["too_quick"] and not slow["too_quick"]
    assert "NOT SLOW" in ev.report([quick], [], 0, {}, "t")
    assert not ev.score(make_test(), SPECS["normal"])["too_quick"]


def test_a_tip_counts_as_noticing_the_bent_elbow(monkeypatch):
    rep = {"status": "pass", "failed_rules": [], "advisory_failed": ["elbow_straight"], "peak_deg": 90.0, "raise_s": 1.0, "mid": 2.0}
    monkeypatch.setattr(ev, "replay", lambda t: [rep])
    assert ev.score(make_test(test="bent"), SPECS["bent"])["as_asked"] == 1


def test_wrong_movement_is_not_as_asked():
    row = ev.score(make_test(peak=88, test="low"), SPECS["low"])
    assert row["as_asked"] == 0


def test_held_out_people_are_never_scored_by_default(monkeypatch):
    tests = [make_test(), make_test(participant="P50", number=2), make_test(participant="P02", number=3)]
    tests[2]["problem"] = True
    replayed = []
    monkeypatch.setattr(ev, "replay", lambda t: replayed.append(t["participant"]) or [])
    rows, left_out, hidden = ev.evaluate(tests, SPECS, held_out=False)
    assert replayed == ["P01"] and hidden == 1 and len(left_out) == 1
    replayed.clear()
    ev.evaluate(tests, SPECS, held_out=True)
    assert replayed == ["P50"]


def test_report_shows_errors_and_changes():
    row = ev.score(make_test(moved=4), SPECS["normal"])
    text = ev.report([row], [], 0, {row["id"]: {**row, "counted": 5}}, "t")
    assert "did 5, counted 4" in text and "WORSE count: counted 5 -> 4" in text and "too few" in text
    assert "| **All** | 1 | 1 | 5 | 4 | 0 of 1 | 1 / 0 | 4 of 4 |" in text


NODE = r"""
const vm = require('vm'), zlib = require('zlib'), crypto = require('crypto'), fs = require('fs');
const props = {}, rows = [];
const bytes = (b) => ({ getBytes: () => b, getDataAsString: () => b.toString('utf8') });
let columns = 26;
const sheet = {
  appendRow: (r) => rows.push([...r]), getLastRow: () => rows.length, getMaxColumns: () => columns,
  insertColumnsAfter: (at, n) => { columns += n; }, getLastColumn: () => Math.max(...rows.map((r) => r.length)),
  getRange: (row, col, n, width) => ({ getValues: () => rows.slice(row - 1, row - 1 + n).map((r) => Array.from({ length: width }, (_, i) => r[col - 1 + i] ?? '')) }),
};
let made = false;
const google = {
  console: { log() {} },
  PropertiesService: { getScriptProperties: () => ({ getProperty: (k) => props[k] ?? null, setProperty: (k, v) => { props[k] = v; } }) },
  Utilities: { getUuid: () => crypto.randomUUID(), newBlob: (d) => bytes(Buffer.from(d)), gzip: (b) => bytes(zlib.gzipSync(b.getBytes())),
    ungzip: (b) => bytes(zlib.gunzipSync(b.getBytes())), base64Encode: (b) => b.toString('base64'), base64Decode: (s) => Buffer.from(s, 'base64') },
  LockService: { getScriptLock: () => ({ waitLock() {}, releaseLock() {} }) },
  SpreadsheetApp: { getActiveSpreadsheet: () => ({ getSheetByName: () => made ? sheet : null, insertSheet: () => { made = true; return sheet; } }) },
  ContentService: { MimeType: { JSON: 1 }, createTextOutput: (t) => ({ setMimeType: () => t }) },
};
vm.createContext(google);
vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), google);
google.setup();
const keys = { team: props.TEAM_KEY, read: props.READ_KEY };
const answers = JSON.parse(fs.readFileSync(0, 'utf8')).map((b) => {
  const { use, repeat = 1, ...body } = b;
  let last;
  for (let i = 0; i < repeat; i++) {
    if (repeat > 1) body.id = crypto.randomUUID();
    last = JSON.parse(google.doPost({ postData: { contents: JSON.stringify({ ...body, key: keys[use] ?? 'wrong' }) } }));
  }
  return last;
});
console.log(JSON.stringify({ answers, cells: rows.slice(1, 2).flat(), keys }));
"""


def collector(tmp_path, bodies):
    if not shutil.which("node"):
        pytest.skip("Node.js is not installed")
    script = tmp_path / "run.js"
    script.write_text(NODE, encoding="utf-8")
    done = subprocess.run(["node", str(script), str(ROOT / "collector" / "Code.gs")], input=json.dumps(bodies),
                          capture_output=True, text=True, encoding="utf-8")
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_collector_stores_and_returns_a_test(tmp_path):
    test = make_test()
    sent = {**test, "use": "team", "surprise": "x"}
    out = collector(tmp_path, [sent, sent, {"action": "list", "use": "read"}, {"action": "get", "id": test["id"], "use": "read"}])
    saved, again, listed, got = out["answers"]
    assert saved == {"ok": True} and again == {"ok": True, "duplicate": True}
    assert listed["ids"] == [test["id"]]
    assert "surprise" not in got["test"] and "key" not in got["test"]
    assert got["test"]["frames"] == test["frames"]
    assert [r["status"] for r in ev.replay(got["test"])] == ["pass"] * 5
    for cell in out["cells"]:
        assert len(str(cell)) < 50000 and str(cell)[:1] not in ("=", "+", "-", "@")
        assert out["keys"]["team"] not in str(cell)


def test_collector_refuses_bad_requests(tmp_path):
    good = {**make_test(), "use": "team"}
    bad = [{**good, "use": "none"}, {**good, "use": "read"}, {**good, "consent": False}, {**good, "participant": "Alex"},
           {**good, "id": "../../x"}, {**good, "actual_reps": "5"}, {**good, "test": "=HYPERLINK()"}, {**good, "version": "=1+1"},
           {**good, "frames": {"t": [1], "points": [[1, 2]]}}, {"action": "list", "use": "team"}, {"action": "get", "id": good["id"], "use": "team"}]
    out = collector(tmp_path, bad)
    assert [a["ok"] for a in out["answers"]] == [False] * len(bad)
    assert out["cells"] == []


def test_collector_has_a_daily_limit(tmp_path):
    small = copy.deepcopy(make_test())
    small["frames"] = {"t": small["frames"]["t"][:5], "points": small["frames"]["points"][:5]}
    out = collector(tmp_path, [{**small, "use": "team", "repeat": 200}, {**small, "use": "team"}])
    assert out["answers"][0]["ok"] is True and "daily limit" in out["answers"][1]["error"]


def test_page_and_evaluator_agree_on_the_sent_points():
    page = (ROOT / "web" / "main.js").read_text(encoding="utf-8")
    assert f"const SENT_POINTS = {ev.SENT_POINTS};" in page


def test_published_collector_settings_hold_no_key():
    settings = json.loads((ROOT / "web" / "collector.json").read_text(encoding="utf-8"))
    assert set(settings) == {"url"}
    assert settings["url"] == "" or settings["url"].startswith("https://script.google.com/macros/s/")
