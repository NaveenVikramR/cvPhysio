"""scripts/final_evaluation.py: subject discovery, the provenance gate
that keeps stale numbers out of the summary, and section extraction.
The real evaluation scripts are not run here."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import final_evaluation as fe  # noqa: E402

HEAD = "a" * 40
OTHER = "b" * 40

OWN_REPORT = f"""# Own-clips evaluation: shoulder_abduction

_commit: `{HEAD}` (working tree clean)_

Derived tolerances (n=8 calibration reps): tol_peak_deg=15.8

## Per-clip rep count

| clip | detected |
|---|---|
| a.mp4 | 10 |

## Average processing FPS across eval clips: 27.2

## Demo config (absolute)

- false-fail rate (correct reps): 0/10

## Reference_relative config (derived from calibration clips)

- false-fail rate (correct reps): 0/10
"""


def test_provenance_gate():
    assert fe.provenance_ok(OWN_REPORT, HEAD) == (True, "")
    ok, why = fe.provenance_ok(OWN_REPORT, OTHER)
    assert not ok and "not bbbbbbb" in why
    ok, why = fe.provenance_ok(OWN_REPORT.replace("working tree clean", "working tree dirty"), HEAD)
    assert not ok and "dirty" in why
    assert fe.provenance_ok("# no header", HEAD) == (False, "no provenance line")


def test_extract_section_stops_at_same_or_higher_heading():
    sec = fe.extract_section(OWN_REPORT, "## Per-clip rep count")
    assert sec.startswith("## Per-clip rep count") and "| a.mp4 | 10 |" in sec
    assert "Average processing" not in sec
    assert fe.extract_section(OWN_REPORT, "## Nope") is None
    nested = "## (a)\n\n### view=front\n\nx\n\n### view=profile\n\ny\n\n## (b)\n"
    assert fe.extract_section(nested, "### view=front") == "### view=front\n\nx"
    assert "### view=front" in fe.extract_section(nested, "## (a)")


def test_discover_own_runs_needs_reference_and_eval_on_disk(tmp_path):
    clips = {name: tmp_path / name for name in ("r.mp4", "e.mp4", "c.mp4", "r2.mp4")}
    for path in list(clips.values())[:3]:
        path.write_bytes(b"x")  # r2.mp4 deliberately missing
    manifest = tmp_path / "m.csv"
    manifest.write_text(
        "clip,role,intended,expected_reps,subject,exercise,notes\n"
        f"{clips['r.mp4']},reference,correct,3,demo,shoulder_abduction,\n"
        f"{clips['e.mp4']},eval,correct,10,demo,shoulder_abduction,\n"
        f"{clips['c.mp4']},calibration,correct,8,demo,shoulder_rotation,\n"
        f"{clips['r2.mp4']},reference,correct,3,s02,shoulder_abduction,\n"
        f"{clips['e.mp4']},eval,correct,10,s02,shoulder_abduction,\n")
    assert fe.discover_own_runs(manifest) == [("shoulder_abduction", "demo")]
    assert fe.discover_own_runs(tmp_path / "missing.csv") == []


def test_summary_includes_fresh_and_flags_stale(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "results").mkdir()
    fe.own_report_path("shoulder_abduction", "demo").write_text(OWN_REPORT, encoding="utf-8")
    fe.own_report_path("shoulder_rotation", "demo").write_text(OWN_REPORT.replace(HEAD, OTHER), encoding="utf-8")
    steps = [{"name": "own_shoulder_abduction_demo", "ok": True, "seconds": 120.0}]
    md = fe.build_summary(HEAD, False, steps,
                          [("shoulder_abduction", "demo"), ("shoulder_rotation", "demo")], rehab24_ran=False)
    assert "NOT FOR THE REPORT" not in md
    assert "Derived tolerances (n=8" in md
    assert "#### Per-clip rep count" in md            # demoted under the summary's headings
    assert md.count("false-fail rate (correct reps): 0/10") == 2  # abduction demo + reference sections only
    assert "own_clips_eval_shoulder_rotation_demo.md: produced at bbbbbbb" in md
    assert "Not run (--skip-rehab24" in md


def test_dirty_summary_is_stamped():
    md = fe.build_summary(HEAD, True, [], [], rehab24_ran=False)
    assert "NOT FOR THE REPORT" in md


def test_stops_early_without_project_packages(monkeypatch, capsys):
    monkeypatch.setattr(fe, "missing_modules", lambda: ["mediapipe"])
    assert fe.main([]) == 3
    assert "can't import mediapipe" in capsys.readouterr().out


def test_missing_modules_reports_only_unimportable():
    assert fe.missing_modules(("os", "no_such_module_xyz")) == ["no_such_module_xyz"]


def test_refuses_dirty_tree(monkeypatch):
    monkeypatch.setattr(fe, "missing_modules", lambda: [])
    monkeypatch.setattr(fe, "git_state", lambda cwd=fe.ROOT: (HEAD, True))
    monkeypatch.setattr(fe.subprocess, "run", lambda *a, **k: None)
    assert fe.main([]) == 2
