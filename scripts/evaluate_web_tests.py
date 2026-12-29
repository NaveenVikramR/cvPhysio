"""Scores the guided tests teammates sent from the web page (docs/web_tests.md).

Every test is replayed through the current engine (web/engine.py), so after a code
change the same tests show what got better or worse.

    python -m scripts.evaluate_web_tests --fetch     # download new tests, then score
    python -m scripts.evaluate_web_tests             # score what is already here

Codes P50-P99 are held out: they are only counted here, never replayed or scored,
unless --held-out is given. Use that once, after the code is frozen and the
evaluation is pre-registered.

What it can't show: whether the angles are right (a phone has no true angle to compare
with), or whether a tester really moved as asked. "Expected" below means "asked for".
"""

import argparse
import collections
import importlib.util
import json
import re
import statistics
import subprocess
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "web_tests"
OUT = ROOT / "results" / "web_tests"
SENT_POINTS = [11, 12, 13, 14, 15, 16, 23, 24]  # as in web/main.js
FIRST_HELD_OUT = 50
ID = re.compile(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}")

_spec = importlib.util.spec_from_file_location("web_engine", ROOT / "web" / "engine.py")
web_engine = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(web_engine)


def fetch(data: Path = DATA) -> int:
    """Downloads tests not here yet. The read key stays in a gitignored file."""
    url = json.loads((ROOT / "web" / "collector.json").read_text(encoding="utf-8"))["url"]
    key_file = data / "read_key.txt"
    if not url or not key_file.exists():
        raise SystemExit(f"Not set up yet: needs the address in web/collector.json and the read key in {key_file}")
    key = key_file.read_text(encoding="utf-8-sig").strip()

    def call(**body) -> dict:
        request = urllib.request.Request(url, data=json.dumps({**body, "key": key}).encode(), headers={"Content-Type": "text/plain"})
        with urllib.request.urlopen(request, timeout=60) as response:
            answer = json.loads(response.read())
        if not answer.get("ok"):
            raise SystemExit(f"The collector answered: {answer.get('error')}")
        return answer

    new = 0
    for test_id in call(action="list")["ids"]:
        if not ID.fullmatch(test_id):  # it becomes a file name
            print(f"skipped a test with a malformed id: {test_id!r}")
            continue
        path = data / f"{test_id}.json"
        if not path.exists():
            path.write_text(json.dumps(call(action="get", id=test_id)["test"]), encoding="utf-8")
            new += 1
    return new


def load(data: Path = DATA) -> list[dict]:
    found = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(data.glob("*.json"))]
    unknown = [t["id"] for t in found if t["schema"] != 1]
    if unknown:
        raise ValueError(f"unknown schema in {unknown}")
    return sorted(found, key=lambda t: (t["participant"], t["received"]))


def is_held_out(test: dict) -> bool:
    return int(test["participant"][1:]) >= FIRST_HELD_OUT


def unpack_points(packed: list[int] | None) -> list[float] | None:
    """Back to 33 x (x, y, z, visibility). Points that weren't sent get visibility 0."""
    if packed is None:
        return None
    values = [0.0] * (33 * 4)
    for n, joint in enumerate(SENT_POINTS):
        x, y, z, visibility = packed[n * 4:n * 4 + 4]
        values[joint * 4:joint * 4 + 4] = [x / 10000, y / 10000, z / 10000, visibility / 100]
    return values


def replay(test: dict) -> list[dict]:
    """The reps the current engine finds, each with its middle time "mid"."""
    engine = web_engine.WebEngine(test["exercise"])
    reps = []
    for ms, packed in zip(test["frames"]["t"], test["frames"]["points"], strict=True):
        result = engine.process(unpack_points(packed), ms / 1000)
        if "rep" in result:
            reps.append({**result["rep"], "mid": ms / 1000 - result["rep"]["duration_s"] / 2})
    return reps


def match_cues(test: dict, reps: list[dict]) -> dict | None:
    """Compares reps with the voice's "Up" cues, so a missed and a false rep can't cancel
    out. None if the tester did a different number than was cued."""
    ups = [c["t"] for c in test["cues"] if c["cue"] == "up"]
    if test["actual_reps"] != len(ups):
        return None
    ends = [*ups[1:], float("inf")]
    inside = [sum(up <= r["mid"] < end for r in reps) for up, end in zip(ups, ends)]
    return {"missed": inside.count(0), "extra": len(reps) - sum(n > 0 for n in inside)}


def score(test: dict, spec: dict) -> dict:
    reps = replay(test)
    judged = [r for r in reps if r["status"] != "insufficient_data"]
    expected = spec["expected"]
    if expected is None:
        as_asked = None
    elif expected == "pass":
        as_asked = sum(r["status"] == "pass" for r in judged)
    else:
        as_asked = sum(expected in r["failed_rules"] + r["advisory_failed"] for r in judged)  # a tip counts as noticed
    return {
        "id": test["id"], "participant": test["participant"], "test": test["test"], "version": test["version"],
        "browser": test["device"]["browser"], "fps": test["device"]["fps"],
        "done": test["actual_reps"], "counted": len(reps), "cues": match_cues(test, reps),
        "expected": expected, "judged": len(judged), "as_asked": as_asked,
        "failed_rules": collections.Counter(rule for r in judged for rule in r["failed_rules"]),
        "tips": collections.Counter(rule for r in judged for rule in r["advisory_failed"]),
        "too_quick": bool(reps) and statistics.median(r["raise_s"] for r in reps) < spec.get("min_raise_s", 0),
        "raise_s": [round(r["raise_s"], 1) for r in reps],
        "peaks": [round(r["peak_deg"]) for r in reps],
        "live_counted": len(test["live"]["reps"]),
    }


def device_name(browser: str) -> str:
    return "iPhone/iPad" if re.search("iPhone|iPad", browser) else "Android" if "Android" in browser else "computer"


def speed_name(fps: float) -> str:
    return "under 15/s" if fps < 15 else "15-24/s" if fps < 25 else "25/s or more"


def summary_row(name: str, rows: list[dict]) -> str:
    matched = [r["cues"] for r in rows if r["cues"]]
    asked = [r for r in rows if r["as_asked"] is not None]
    judged = sum(r["judged"] for r in asked)
    return (f"| {name} | {len({r['participant'] for r in rows})} | {len(rows)} | {sum(r['done'] for r in rows)} "
            f"| {sum(r['counted'] for r in rows)} | {sum(r['counted'] == r['done'] for r in rows)} of {len(rows)} "
            f"| {sum(c['missed'] for c in matched)} / {sum(c['extra'] for c in matched)} "
            f"| {f'''{sum(r['as_asked'] for r in asked)} of {judged}''' if judged else '-'} |")


def changes(rows: list[dict], before: dict) -> list[str]:
    """Tests whose result differs from the previous run."""
    lines = []
    for r in rows:
        old = before.get(r["id"])
        if old is None:
            continue
        was, now = abs(old["counted"] - old["done"]), abs(r["counted"] - r["done"])
        if (old["counted"], old["as_asked"]) != (r["counted"], r["as_asked"]):
            word = "better count" if now < was else "WORSE count" if now > was else "changed"
            lines.append(f"- {r['participant']} {r['test']}: {word}: counted {old['counted']} -> {r['counted']} "
                         f"(did {r['done']}), as asked {old['as_asked']} -> {r['as_asked']}")
    return lines


def report(rows: list[dict], left_out: list[dict], held_out: int, before: dict, title: str) -> str:
    header = ("| | People | Tests | Reps done | Counted | Exact count | Missed / extra | Verdict as asked |\n"
              "|---|---|---|---|---|---|---|---|")
    people = len({r["participant"] for r in rows})
    out = [f"# {title}", "", f"{len(rows)} tests from {people} people. Held-out tests received, not scored: {held_out}.",
           "\"As asked\" assumes each tester moved as instructed; nobody checked."]
    if people < 5:
        out.append(f"**Only {people} people: too few to say how this works for others.**")
    if rows:
        out += ["", header, summary_row("**All**", rows)]
        groups = [("Test", lambda r: r["test"]), ("Person", lambda r: r["participant"]),
                  ("Device", lambda r: device_name(r["browser"])), ("Speed", lambda r: speed_name(r["fps"])),
                  ("Page version", lambda r: r["version"])]
        for label, key in groups:
            out += [summary_row(f"{label}: {name}", [r for r in rows if key(r) == name]) for name in sorted({key(r) for r in rows})]
        wrong = [r for r in rows if r["counted"] != r["done"] or (r["as_asked"] is not None and r["as_asked"] < r["judged"])
                 or r["judged"] < r["counted"] or r["too_quick"]]
        out += ["", "## Tests to look at", ""]
        out += [f"- {r['participant']} {r['test']} ({r['id'][:8]}): did {r['done']}, counted {r['counted']}, peaks {r['peaks']}, "
                f"expected {r['expected'] or 'any verdict'}, failed rules {dict(r['failed_rules']) or 'none'}, tips {dict(r['tips']) or 'none'}"
                + (f", NOT SLOW: raises took {r['raise_s']} s, so this says nothing about slow reps" if r["too_quick"] else "")
                + (f", {r['counted'] - r['judged']} not judged (poor visibility)" if r["judged"] < r["counted"] else "")
                for r in wrong] or ["None."]
        differs = [r for r in rows if r["live_counted"] != r["counted"]]
        if differs:
            out += ["", "## Phone and replay disagree", "",
                    "Expected after an engine change. If the engine did not change, the replay is not faithful.", ""]
            out += [f"- {r['participant']} {r['test']} (page {r['version']}): phone {r['live_counted']}, replay {r['counted']}" for r in differs]
    if left_out:
        out += ["", "## Left out", ""] + [f"- {t['participant']} {t['test']}: {why}" for t, why in left_out]
    if before:
        out += ["", "## Since the previous run", "", *(changes(rows, before) or ["No test changed."])]
    return "\n".join(out) + "\n"


def evaluate(tests: list[dict], specs: dict, held_out: bool) -> tuple[list[dict], list[tuple], int]:
    """Development tests, or only the held-out ones: the two are never mixed."""
    rows, left_out, hidden = [], [], 0
    for test in tests:
        if is_held_out(test) != held_out:
            hidden += is_held_out(test)
        elif test["problem"]:
            left_out.append((test, "the tester said something went wrong"))
        elif test["test"] not in specs:
            left_out.append((test, "unknown test"))
        else:
            rows.append(score(test, specs[test["test"]]))
    return rows, left_out, hidden


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fetch", action="store_true", help="download new tests first")
    parser.add_argument("--held-out", action="store_true", help="score P50-P99 instead (once, after the code freeze)")
    args = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    if args.fetch:
        print(f"{fetch()} new tests downloaded\n")
    specs = json.loads((ROOT / "web" / "tests.json").read_text(encoding="utf-8"))
    rows, left_out, hidden = evaluate(load(), specs, args.held_out)

    OUT.mkdir(parents=True, exist_ok=True)
    name = "held_out" if args.held_out else "development"
    latest = OUT / f"{name}.json"
    before = {r["id"]: r for r in json.loads(latest.read_text(encoding="utf-8"))} if latest.exists() else {}
    commit = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    text = report(rows, left_out, hidden, before, f"Web tests, {name} people, code {commit}")
    latest.write_text(json.dumps(rows), encoding="utf-8")
    (OUT / f"{name}.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
