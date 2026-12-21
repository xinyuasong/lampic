"""0.4.7: the first minute. The terminal says why, plain names, a start screen."""
import subprocess
import sys

import synth

from lampic.cli import START_HERE, _summary_text
from lampic.engine import CHECKS


def _doc(quarantine, warn, findings, dataset_findings=()):
    checks = {k: {"label": label, "ran": True, "episodes_error": 0, "episodes_warn": 0, "dataset_findings": 0}
              for k, label in CHECKS}
    return {
        "summary": {"episodes_checked": 10, "seconds": 1.5, "passed": not quarantine, "checks": checks},
        "quarantine_episodes": quarantine,
        "warn_episodes": warn,
        "episodes": {str(i): {"findings": fs} for i, fs in findings.items()},
        "dataset_findings": list(dataset_findings),
    }


def _f(check, sev, msg, code="x.y", value=None):
    return {"check": check, "code": code, "severity": sev, "message": msg, "value": value}


def test_summary_names_the_reason_for_each_quarantined_episode():
    doc = _doc([3, 7], [7, 8], {
        3: [_f("schema", "error", "episode has 1 row: an aborted or broken recording")],
        7: [_f("idle", "error", "robot is still for 100% of the episode"), _f("video", "warn", "hand moves")],
        8: [_f("idle", "warn", "robot and command still for the first 2.0 s")],
    })
    out = _summary_text(doc, "r/autopsy.html", "r/quarantine.json")
    assert "FAIL: 2 episodes should come out before training" in out
    assert "10 episodes checked in 1.5 s" in out
    assert " 8  fine to train on" in out and " 2  keep out of training" in out and " 1  worth a look" in out
    assert "ep 3: episode has 1 row" in out
    assert "ep 7: robot is still for 100% of the episode (+1 more)" in out
    assert "Robot not moving: 1 episode (8)" in out
    assert "r/autopsy.html" in out


def test_clean_pass_still_reports_what_was_measured():
    doc = _doc([], [], {}, [_f("gripper", "info", "gripper 'g': bigger value = more open", code="gripper.convention"),
                            _f("lag", "info", "top: video lags joint motion by 73 ms", code="lag.typical")])
    out = _summary_text(doc, "a.html", "q.json")
    assert "PASS: nothing to keep out of training" in out and "10  fine to train on" in out
    assert "bigger value = more open" in out and "73 ms" in out


def test_long_dataset_warning_wraps_without_cutting_sentences():
    msg = "word " * 80 + "finalword"
    doc = _doc([], [], {}, [_f("split", "warn", msg)])
    block = _summary_text(doc, "a.html", "q.json").split("Whole dataset\n")[1].split("\n\n")[0]
    assert len(block.splitlines()) > 2 and block.endswith("finalword") and "…" not in block


def test_check_names_are_plain():
    labels = dict(CHECKS)
    assert labels["idle"] == "Robot not moving"
    assert not any("q01" in v or "Dead-band" in v or "Schema" in v for v in labels.values())


def test_no_command_prints_where_to_start():
    p = subprocess.run([sys.executable, "-m", "lampic"], capture_output=True, text=True)
    assert p.returncode == 0
    assert p.stdout.strip() == START_HERE.strip()
    assert "setup-check" in p.stdout and "lampic audit" in p.stdout


def test_audit_terminal_lists_reasons_end_to_end(tmp_path):
    ds = synth.write_v21(str(tmp_path / "ds"), n_episodes=6, seed=4, n_frames=120)
    p = subprocess.run([sys.executable, "-m", "lampic", "audit", ds, "--no-video", "--out", str(tmp_path / "r")],
                       capture_output=True, text=True)
    assert p.returncode in (0, 1), p.stderr
    assert "fine to train on" in p.stdout
    if p.returncode == 1:
        assert "Keep out of training\n  " in p.stdout
    assert "Why, with plots and frames:" in p.stdout
