"""0.7.3, `lampic watch`: a take is judged once it is complete and only for its own faults, and a fault in Lampic
never costs the operator a recording."""

import json
import os
import sys
import threading
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
import synth  # noqa: E402
from test_v056 import _ep  # noqa: E402
from test_v073 import _arm  # noqa: E402

from lampic.checks import kinematics  # noqa: E402
from lampic.engine import run_audit  # noqa: E402
from lampic.live import hooks  # noqa: E402
from lampic.live.hooks import RecordSession, watch_folder  # noqa: E402
from lampic.live.supervisor import DISCARD, KEEP, LiveSupervisor, delete_command  # noqa: E402
from lampic.live.ui import OperatorUI  # noqa: E402
from lampic.schema import ERROR, WARN, Dataset, Finding  # noqa: E402

END = b"\x89MCAP0\r\n"


def _sup(**k):
    return LiveSupervisor(source="mem", video=False, **k)


def _codes(summary):
    return {f.code for f in summary.findings}


@pytest.fixture
def mcap_folder(tmp_path, monkeypatch):
    """A folder of recordings, with a reader that only takes finished files."""
    def read(path, **_):
        with open(path, "rb") as f:
            data = f.read()
        if not (data.startswith(END) and data.endswith(END) and len(data) > 8):
            raise ValueError("damaged file")
        return Dataset(root=str(tmp_path), fmt="mcap", version="mcap", fps=30.0, episodes=[_arm(0)])

    monkeypatch.setattr(hooks, "load_mcap", read)
    return tmp_path


def _later(fn, *delays):
    def run():
        for i, d in enumerate(delays):
            time.sleep(d)
            fn(i)
    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t


# --- which takes are read, and when ------------------------------------------------------------------

def test_recording_that_is_still_written_is_not_read_early(mcap_folder):
    p = mcap_folder / "take.mcap"
    p.write_bytes(END + b"first part")
    _later(lambda i: p.open("ab").write(b"the rest" + END), 0.6)
    got = watch_folder(str(mcap_folder), _sup(), poll_s=0.02, settle_s=0.05, max_episodes=1, idle_timeout_s=5)
    assert [s.verdict for s in got] == ["pass"]


def test_growing_recording_keeps_the_watch_open(mcap_folder):
    p = mcap_folder / "take.mcap"
    p.write_bytes(END)
    _later(lambda i: p.open("ab").write(b"part" + (END if i == 4 else b"")), *[0.2] * 5)
    got = watch_folder(str(mcap_folder), _sup(), poll_s=0.02, settle_s=0.05, max_episodes=1, idle_timeout_s=0.5)
    assert [s.verdict for s in got] == ["pass"]


@pytest.mark.parametrize("content", [b"", END + b"cut"])
def test_recording_that_never_finished_is_reported_once(mcap_folder, content):
    (mcap_folder / "a.mcap").write_bytes(content)
    got = watch_folder(str(mcap_folder), _sup(), poll_s=0.02, settle_s=0.02, idle_timeout_s=0.3)
    assert [s.verdict for s in got] == ["fail"] and got[0].label == "a.mcap"


def test_takes_on_disk_when_the_recorder_ends_are_all_read(mcap_folder):
    for i in range(4):
        (mcap_folder / f"{i}.mcap").write_bytes(END + b"x" + END)
    ended = threading.Event()
    ended.set()
    assert len(watch_folder(str(mcap_folder), _sup(), poll_s=0.02, settle_s=0.2, stop_event=ended)) == 4


def test_take_whose_video_is_still_encoded_waits(tmp_path):
    root = synth.write_v21(str(tmp_path / "ds"), n_episodes=3, n_frames=110)
    listing = os.path.join(root, "meta", "episodes.jsonl")
    with open(listing) as f:
        lines = f.readlines()
    with open(listing, "w") as f:
        f.writelines(lines[:2])
    video = os.path.join(root, "videos", "chunk-000", "observation.images.wrist", "episode_000002.mp4")
    os.rename(video, video + ".tmp")

    def finish(i):
        if i == 0:
            os.rename(video + ".tmp", video)
        else:
            with open(listing, "a") as f:
                f.write(lines[2])

    _later(finish, 0.4, 0.4)
    got = watch_folder(root, _sup(), poll_s=0.02, settle_s=0.05, max_episodes=3, idle_timeout_s=5)
    assert [s.episode for s in got] == [0, 1, 2]
    assert not {"schema.missing_file", "schema.unreadable_episode"} & _codes(got[2])


# --- what a take is judged for -----------------------------------------------------------------------

def _spiked(i):
    ep = _arm(i, n=300)
    ep.signals["observation.state"][100:102, 0] += 5000
    return ep


@pytest.mark.parametrize("decision", [KEEP, DISCARD])
def test_one_bad_take_does_not_fail_the_next_ones(decision):
    sup = _sup()
    sup.audit_episode(_arm(0, n=300))
    bad = sup.audit_episode(_spiked(1))
    sup.record_decision(bad, decision)
    assert bad.verdict == "fail" and "flat.quantile_blowup" in _codes(bad)
    later = sup.audit_episode(_arm(2, n=300))
    assert "flat.quantile_blowup" not in _codes(later) and later.verdict == "pass"


def test_blowup_names_its_episodes():
    from test_v056 import _ds

    res = run_audit(_ds([_arm(0, n=300), _spiked(1), _arm(2, n=300)]))
    f = next(f for f in res.findings if f.code == "flat.quantile_blowup" and f.severity == ERROR)
    assert f.episodes == [1] and f.to_json()["episodes"] == [1]


@pytest.mark.parametrize("kind", ["mean/std", "quantiles"])
@pytest.mark.parametrize("off", [0.0, 6.0])
def test_take_far_from_the_supplied_stats_is_named(kind, off):
    eps = [_arm(i, n=300) for i in range(4)]
    x = np.concatenate([e.state for e in eps])
    move = off * x.std(axis=0)
    stats = ({"mean": x.mean(axis=0) + move, "std": x.std(axis=0)} if kind == "mean/std" else
             {"q01": np.percentile(x, 1, axis=0) + move, "q99": np.percentile(x, 99, axis=0) + move})
    s = _sup(norm_stats={"observation.state": stats}).audit_episode(eps[0])
    stale = [f for f in s.findings if f.code == "flat.norm_stats_stale"]
    assert bool(stale) == bool(off)
    assert all(f.severity == WARN and f.episode == 0 for f in stale)


def test_live_runs_the_same_joint_checks_as_an_audit(monkeypatch):
    monkeypatch.setattr(kinematics, "check_command_lag",
                        lambda ds, *a: [Finding("sign", "sign.command_lag", WARN, "late", episode=ds.episodes[-1].index)])
    assert "sign.command_lag" in _codes(_sup().audit_episode(_arm(0)))


def test_take_with_another_number_of_joints_is_failed_not_crashed():
    sup = _sup()
    for i in range(3):
        sup.audit_episode(_arm(i))
    x = np.random.default_rng(0).normal(size=(90, 5))
    s = sup.audit_episode(_ep(3, x, x, list("abcde"), list("abcde"), fps=30.0))
    assert s.verdict == "fail" and "schema.shape_mismatch" in _codes(s)
    assert sup.audit_episode(_arm(4)).verdict == "pass"


# --- faults in Lampic itself --------------------------------------------------------------------------

def _broken(*a, **k):
    raise RuntimeError("a bug")


def test_check_that_fails_does_not_throw_the_take_away(monkeypatch):
    monkeypatch.setattr(kinematics, "check_spikes", _broken)
    s = _sup().audit_episode(_arm(0))
    assert s.verdict == "warn" and "spikes.check_failed" in _codes(s)


class _Recorder:
    fps = 30.0
    features = {"observation.state": {"dtype": "float32", "shape": [2], "names": ["a", "b"]},
                "action": {"dtype": "float32", "shape": [2], "names": ["a", "b"]}}

    def __init__(self):
        self.num_episodes = 0

    def add_frame(self, frame):
        pass

    def save_episode(self):
        self.num_episodes += 1


@pytest.mark.parametrize("broken", ["audit", "panel"])
def test_recording_goes_on_when_the_audit_fails(monkeypatch, capsys, broken):
    sup, rec = _sup(), _Recorder()
    ui = OperatorUI(prompt=False)
    monkeypatch.setattr(*((sup, "audit_episode") if broken == "audit" else (ui, "show_episode")), _broken)
    session = RecordSession(sup, ui=ui)
    session.attach(rec)
    for _ in range(2):
        for _ in range(40):
            rec.add_frame({"observation.state": np.zeros(2), "action": np.zeros(2)})
        rec.save_episode()
    assert rec.num_episodes == 2 and "a bug" in capsys.readouterr().err
    assert sup.discarded_dataset_episodes == []
    assert len(sup.records) == 2 and all(r.decision == KEEP for r in sup.records)


def test_unattended_prompt_does_not_record_a_bad_take_again_and_again():
    def closed(_):
        raise EOFError

    sup = _sup()
    sup.audit_episode(_arm(0, n=300))
    bad = sup.audit_episode(_spiked(1))
    assert OperatorUI(input_fn=closed).ask_decision(bad) == DISCARD


def _arg(command, name):
    import shlex
    words = shlex.split(command)
    return words[words.index(name) + 1]


def test_delete_command_can_be_pasted_whatever_the_folder_is_called():
    c = delete_command('/data/$(rm x) "a" b', "me/set", [2, 1, 2], windows=False)
    assert _arg(c.text, "--root") == '/data/$(rm x) "a" b' and c.open_in is None
    assert json.loads(_arg(c.text, "--operation.episode_indices")) == [1, 2]


def test_delete_command_writes_a_copy_beside_the_dataset(tmp_path):
    """Without --new_root LeRobot writes to its own cache folder. With the dataset's own folder it deletes SET_old."""
    root = str(tmp_path / "set")
    c = delete_command(root, "me/set", [1], windows=False)
    assert _arg(c.text, "--new_root") == c.result == root + "_kept"
    (tmp_path / "set_kept").mkdir()
    assert delete_command(root, "me/set", [1], windows=False).result == root + "_kept2"


@pytest.mark.parametrize("root", ["C:\\data\\take", "C:\\my data\\a & b's (1), 2;3", "D:\\数据"])
def test_delete_command_on_windows_quotes_for_both_its_shells(root):
    """Inside double quotes the old prompt and PowerShell both take everything here as it is."""
    c = delete_command(root, "me/set", [2, 1], windows=True)
    assert c.open_in is None and c.result == root + "_kept"
    q = "" if root == "C:\\data\\take" else '"'
    assert f"--root {q}{root}{q} --new_root {q}{root}_kept{q} " in c.text
    assert c.text.endswith('--operation.episode_indices "[1, 2]"')


@pytest.mark.parametrize("name", ["$(calc)", "$env:x", "a`b", "%PATH%", "x\u201d; calc; \u201c"])
def test_delete_command_on_windows_never_holds_a_name_that_a_shell_would_run(name):
    """No quotes are safe in both shells for these, so the command is for a terminal opened in the folder."""
    c = delete_command("C:\\data\\" + name, name, [1], windows=True)
    assert name not in c.text and "--root . --new_root ../kept " in c.text
    assert c.open_in == "C:\\data\\" + name and c.result == "C:\\data\\kept"


def test_shift_report_says_where_the_copy_goes_and_which_folder_to_open(monkeypatch, tmp_path):
    from lampic.live import supervisor
    from lampic.live.shift_report import write_shift_report

    monkeypatch.setattr(supervisor, "delete_command", lambda *a, **k: supervisor.DeleteCommand("CMD", "C:\\$(x)", "C:\\kept"))
    sup = _sup()
    sup.dataset_root, sup.discarded_dataset_episodes = str(tmp_path), [1]
    stats = write_shift_report(sup, str(tmp_path / "r.html"), str(tmp_path / "r.json"))
    assert (stats["delete_discarded_in"], stats["delete_discarded_to"]) == ("C:\\$(x)", "C:\\kept")
    page = (tmp_path / "r.html").read_text(encoding="utf-8")
    assert "open a terminal in C:\\$(x)" in page and "C:\\kept" in page
