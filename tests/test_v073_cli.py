"""0.7.3: the command line and the reports say what happened: wrong options, no network, sampled video,
a gate that failed on the whole dataset."""

import errno
import json
import math
import os
import re
import socket
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_v073 import _arm  # noqa: E402

from lampic import cli, net  # noqa: E402
from lampic import update_check as uc  # noqa: E402
from lampic.cli import main  # noqa: E402
from lampic.report import batch, quarantine  # noqa: E402


def _folder(root, n=4, bad=()):
    """N recordings in HDF5 files; the ones in BAD hold a reading that isn't a number."""
    import h5py

    root.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        ep = _arm(i)
        with h5py.File(root / f"episode_{i}.hdf5", "w") as f:
            f.attrs["fps"] = 30.0
            state = ep.state.copy()
            if i in bad:
                state[5, 0] = np.nan
            f["observations/qpos"] = state
            f["action"] = ep.action
    return str(root)


def _doc(clean=(), held=(), warned=(), not_checked=None, dataset=(), passed=True, fail_on="error", video=True, **more):
    """A quarantine.json by hand."""
    def one(sev, i):
        return {"check": "schema", "code": "integrity.nan", "severity": sev, "message": f"problem in {i}", "episode": i}

    n = len(clean) + len(held)
    return {"source": "ds", "format": "lerobot", "fps": 30.0, "not_checked": not_checked or {},
            "summary": {"episodes_checked": n, "quarantined": len(held), "warned": len(warned), "passed": passed,
                        "fail_on": fail_on,
                        "checks": {"video": {"label": "camera video", "ran": video}}},
            "clean_episodes": list(clean), "quarantine_episodes": list(held), "warn_episodes": list(warned),
            "episodes": {**{str(i): {"findings": [one("error", i)]} for i in held},
                         **{str(i): {"findings": [one("warn", i)]} for i in warned}},
            "dataset_findings": list(dataset), **more}


def _report(tmp_path, doc):
    d = tmp_path / "audit"
    d.mkdir(exist_ok=True)
    (d / "quarantine.json").write_text(json.dumps(doc), encoding="utf-8")
    out = tmp_path / "report.html"
    assert main(["report", str(d), "--out", str(out), "--quiet"]) == 0
    return out.read_text(encoding="utf-8")


def _headline(html):
    return re.search(r"<h1>(.*?)</h1>", html).group(1)


BROKEN_SET = {"check": "norm", "code": "norm.bad", "severity": "error", "message": "stats are broken", "episode": None}


# --- options -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("option", ["--max-episodes", "--workers", "--video-episodes", "--fps"])
@pytest.mark.parametrize("value", ["0", "-1", "nan"])
def test_counts_must_be_above_zero(tmp_path, capsys, option, value):
    with pytest.raises(SystemExit) as e:
        main(["audit", _folder(tmp_path / "ds"), option, value, "--out", str(tmp_path / "out")])
    assert e.value.code == 2 and option in capsys.readouterr().err


@pytest.mark.parametrize("extra, says", [
    (["--set", "nosuch=1"], "unknown threshold 'nosuch'"),
    (["--set", "moving=fast"], "moving"),
    (["--set", "moving=nan"], "moving"),
    (["--episodes", "0-x"], "--episodes"),
    (["--episodes", "5-2"], "--episodes"),
    (["--norm-stats", "nothere.json"], "nothere.json"),
])
def test_wrong_option_is_named_before_the_dataset_is_read(tmp_path, monkeypatch, capsys, extra, says):
    ds = _folder(tmp_path / "ds")
    monkeypatch.setattr(cli, "_load_source", lambda *a, **k: pytest.fail("read the dataset first"))
    assert main(["audit", ds, "--out", str(tmp_path / "out"), *extra]) == 2
    err = capsys.readouterr().err
    assert says in err and "cannot read" not in err and "crashed" not in err and "Traceback" not in err


@pytest.mark.parametrize("command", ["audit", "watch"])
def test_unwritable_out_stops_before_the_work(tmp_path, monkeypatch, capsys, command):
    ds = _folder(tmp_path / "ds")
    (tmp_path / "taken").write_text("a file")
    monkeypatch.setattr(cli, "_load_source", lambda *a, **k: pytest.fail("read the dataset first"))
    monkeypatch.setattr("lampic.live.watch_folder", lambda *a, **k: pytest.fail("started watching"))
    assert main([command, ds, "--out", str(tmp_path / "taken")]) == 2
    err = capsys.readouterr().err
    assert "taken" in err and "Traceback" not in err


def test_asking_for_an_episode_that_does_not_exist_fails_the_gate(tmp_path, capsys):
    ds, out = _folder(tmp_path / "ds"), tmp_path / "out"
    assert main(["audit", ds, "--episodes", "0-2,99", "--out", str(out)]) == 1
    assert "99" in capsys.readouterr().out
    doc = json.loads((out / "quarantine.json").read_text())
    assert doc["clean_episodes"] == [0, 1, 2]
    assert main(["audit", ds, "--episodes", "0-2", "--out", str(out)]) == 0


def test_overwrite_keeps_the_verdicts_it_reads(tmp_path, capsys):
    ds, out = _folder(tmp_path / "ds"), tmp_path / "clean"
    assert main(["export", ds, "--out", str(out)]) == 0
    assert main(["audit", ds, "--out", str(out)]) == 0          # the audit written next to the exported copy
    assert main(["export", ds, "--out", str(out), "--overwrite", "--quarantine", str(out / "quarantine.json")]) == 2
    assert (out / "quarantine.json").is_file() and "quarantine.json" in capsys.readouterr().err


# --- terminal ----------------------------------------------------------------------------------------

def test_terminal_that_cannot_write_a_character_keeps_the_exit_code(tmp_path):
    ds = _folder(tmp_path / "机器人", bad=[1])
    env = {**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0",
           "PYTHONPATH": os.path.join(os.path.dirname(__file__), "..", "src")}
    p = subprocess.run([sys.executable, "-m", "lampic", "audit", ds, "--out", str(tmp_path / "报告")],
                       capture_output=True, env=env)
    assert p.returncode == 1 and b"Traceback" not in p.stderr
    assert b"FAIL: 1 episode" in p.stdout


def test_fail_on_warn_says_the_warnings_failed_it(tmp_path):
    doc = _doc(clean=[0, 1], warned=[1], passed=False, fail_on="warn")
    doc["summary"]["seconds"] = 1.0
    text = cli._summary_text(doc, "a.html", "q.json")
    assert "dataset problems below" not in text
    assert re.search(r"FAIL: 1 episode .*warning", text)


def test_json_output_has_no_nan(tmp_path, capsys):
    ds, out = _folder(tmp_path / "ds"), tmp_path / "out"
    real = quarantine.build

    def with_nan(*a, **k):
        return {**real(*a, **k), "x": [math.nan, np.float32(math.inf)]}

    with pytest.MonkeyPatch.context() as m:
        m.setattr(quarantine, "build", with_nan)
        main(["audit", ds, "--out", str(out), "--json"])

    def no(c):
        raise AssertionError(f"{c} is not JSON")

    for text in (capsys.readouterr().out, (out / "quarantine.json").read_text()):
        assert json.loads(text, parse_constant=no)["x"] == [None, None]


# --- acceptance report -------------------------------------------------------------------------------

def test_report_says_which_accepted_episodes_had_no_camera_check(tmp_path):
    html = _report(tmp_path, _doc(clean=[0, 1, 2, 3], held=[4], not_checked={"1": ["video", "lag"], "3": ["video"],
                                                                              "4": ["video"], "0": ["lag"]}))
    assert "2 of 5 episodes" in html
    assert re.search(r"accepted without a camera check[^<]*: 1, 3\b", html, re.IGNORECASE)


def test_report_bar_shows_every_episode(tmp_path):
    html = _report(tmp_path, _doc(clean=[0, 1, 3, 9], held=[2], warned=[3]))
    assert [html.count(f'<i class="{c}"') for c in ("ok", "warn", "hold")] == [3, 1, 1]
    assert "0–9" in html


@pytest.mark.parametrize("held", [[], [3]])
def test_report_headline_follows_a_problem_with_the_whole_dataset(tmp_path, held):
    html = _report(tmp_path, _doc(clean=[0, 1, 2], held=held, dataset=[BROKEN_SET], passed=False))
    assert not _headline(html).startswith("Accept all 3 episodes.")
    assert re.search(r"after fixing 1 problem", _headline(html))


def test_report_holds_warned_episodes_when_the_audit_failed_on_warnings(tmp_path):
    html = _report(tmp_path, _doc(clean=[0, 1, 2], warned=[2], passed=False, fail_on="warn"))
    assert _headline(html) == "Accept 2 of 3 episodes. Hold back 1."


@pytest.mark.parametrize("doc", [_doc(), {"source": "ds", "error": "no episodes", "summary": {"passed": False}}])
def test_no_report_about_an_audit_that_read_nothing(tmp_path, capsys, doc):
    d = tmp_path / "audit"
    d.mkdir()
    (d / "quarantine.json").write_text(json.dumps(doc))
    assert main(["report", str(d), "--out", str(tmp_path / "r.html")]) == 2
    assert not (tmp_path / "r.html").exists() and "read no episodes" in capsys.readouterr().err


@pytest.mark.parametrize("option", ["--run-hours", "--gpu-cost-per-hour"])
@pytest.mark.parametrize("value", ["nan", "inf"])
def test_report_refuses_a_cost_that_is_not_a_number(tmp_path, option, value):
    d = tmp_path / "audit"
    d.mkdir()
    (d / "quarantine.json").write_text(json.dumps(_doc(clean=[0])))
    other = {"--run-hours": "--gpu-cost-per-hour", "--gpu-cost-per-hour": "--run-hours"}[option]
    try:
        rc = main(["report", str(d), "--out", str(tmp_path / "r.html"), option, value, other, "2"])
    except SystemExit as e:
        rc = e.code
    assert rc == 2 and not (tmp_path / "r.html").exists()


def test_report_reads_the_newer_audit_in_a_reused_folder(tmp_path, capsys):
    a, b, out = _folder(tmp_path / "a", 2), _folder(tmp_path / "b", 3), tmp_path / "out"
    main(["audit", a, b, "--out", str(out)])
    old = json.loads((out / "summary.json").read_text())
    old["created_utc"] = "2026-01-01T00:00:00Z"
    (out / "summary.json").write_text(json.dumps(old))
    main(["audit", b, "--out", str(out)])
    capsys.readouterr()
    assert main(["report", str(out), "--out", str(tmp_path / "r.html")]) == 0
    assert "3 accept" in capsys.readouterr().out
    assert "Batch" not in (tmp_path / "r.html").read_text(encoding="utf-8")


# --- several datasets --------------------------------------------------------------------------------

def test_batch_counts_episodes_whose_cameras_were_not_checked(tmp_path, monkeypatch):
    real = quarantine.build

    def sampled(*a, **k):
        doc = real(*a, **k)
        doc["summary"]["checks"]["video"]["ran"] = True
        doc["not_checked"] = {"0": [], "1": ["video", "lag"], "2": ["video"], "3": ["lag"]}
        return doc

    monkeypatch.setattr(quarantine, "build", sampled)
    out = tmp_path / "out"
    main(["audit", _folder(tmp_path / "a"), _folder(tmp_path / "b"), "--out", str(out), "--quiet"])
    s = json.loads((out / "summary.json").read_text())
    assert [r["not_checked_episodes"] for r in s["datasets"]] == [2, 2]
    assert s["totals"]["not_checked_episodes"] == 4


def test_batch_folders_differ_by_more_than_capitals(tmp_path):
    used = set()
    names = [batch.slug_for_source(s, used) for s in ("org/Cup", "org/cup", "org/CUP")]
    assert len({n.lower() for n in names}) == 3


# --- network -----------------------------------------------------------------------------------------

def _no_network(monkeypatch, error):
    waits = []

    def fail(*a, **k):
        raise error

    monkeypatch.setattr(net, "_open", fail)
    monkeypatch.setattr(net.time, "sleep", waits.append)
    return waits


@pytest.mark.parametrize("error", [ConnectionRefusedError(111, "refused"), socket.gaierror(-2, "Name not known"),
                                   OSError(errno.ENETUNREACH, "Network is unreachable")])
@pytest.mark.parametrize("ask", [lambda: net.download("https://x.org/a"), lambda: net.fetch_range("https://x.org/a", 0, 9)])
def test_no_network_is_reported_within_seconds(monkeypatch, error, ask):
    waits = _no_network(monkeypatch, error)
    with pytest.raises(ConnectionError):
        ask()
    assert sum(waits) < 5


def test_cut_connection_is_still_tried_again(monkeypatch):
    waits = _no_network(monkeypatch, ConnectionResetError(104, "reset"))
    with pytest.raises(ConnectionError):
        net.download("https://x.org/a")
    assert len(waits) == 6


def test_network_lost_halfway_is_tried_again(monkeypatch, tmp_path):
    answers = [[b"abc"], socket.gaierror(-3, "Temporary failure"), socket.gaierror(-3, "Temporary failure"), [b"def"]]

    class Ctx:
        def __enter__(self):
            a = answers.pop(0)
            if isinstance(a, Exception):
                raise a
            first = a == [b"abc"]
            return (200, {"Content-Length": "6"}, iter(a)) if first else (206, {"Content-Range": "bytes 3-5/6"}, iter(a))

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(net, "_open", lambda *a, **k: Ctx())
    monkeypatch.setattr(net.time, "sleep", lambda s: None)
    assert net.download("https://x.org/a") == b"abcdef"


def test_mistyped_folder_without_network_says_both(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    def down(*a, **k):
        raise OSError(errno.ENETUNREACH, "Network is unreachable")

    monkeypatch.setattr("huggingface_hub.HfApi.dataset_info", down)
    monkeypatch.setattr("huggingface_hub.snapshot_download", down)
    assert main(["audit", "data/clean", "--out", "out"]) == 2
    err = capsys.readouterr().err
    assert "no folder data/clean" in err and "Hugging Face could not be reached" in err


def test_a_path_with_429_in_it_is_not_a_rate_limit():
    e = cli._plain_hf_error(ValueError("runs/429/a.parquet is damaged"), "runs/429")
    assert "damaged" in str(e)
    assert "limiting" in str(cli._plain_hf_error(ConnectionError("download of u kept failing: HTTP 429"), "a/b"))


def test_policy_check_without_network_does_not_blame_the_policy(monkeypatch):
    from huggingface_hub.errors import LocalEntryNotFoundError

    from lampic.setupcheck.lerobot import open_lerobot_policy

    def down(*a, **k):
        raise LocalEntryNotFoundError("offline")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", down)
    with pytest.raises(OSError, match="could not be reached") as e:
        open_lerobot_policy("org/policy")
    assert "has no config.json" not in str(e.value)


@pytest.mark.parametrize("content", ['{"checked": "x"}', '{"checked": [1]}', '{"checked": 1e999, "latest": 5}', "[]"])
def test_damaged_update_note_does_not_stop_a_command(tmp_path, monkeypatch, content):
    for k in uc.CI_VARS + ("LAMPIC_NO_UPDATE_CHECK",):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setattr(uc.sys.stderr, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(uc, "_fetch", lambda *a, **k: None)
    (tmp_path / "lampic").mkdir()
    (tmp_path / "lampic" / "update-check.json").write_text(content)
    assert main([]) == 0


def test_report_says_when_only_a_part_of_the_source_was_checked(tmp_path):
    doc = _doc(clean=[0, 1])
    doc["summary"]["episodes_in_source"] = 500
    assert "498 were not checked" in _report(tmp_path, doc)
