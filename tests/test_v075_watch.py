"""`lampic watch <folder>` beside a LeRobot v3 recorder, which keeps its files open until the recording ends."""

import json
import os
import shutil
import sys
import threading
import time
from unittest import mock

import numpy as np
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, os.path.dirname(__file__))
import synth  # noqa: E402

from lampic.export import export_lerobot_v3  # noqa: E402
from lampic.live.hooks import watch_folder  # noqa: E402
from lampic.live.supervisor import LiveSupervisor  # noqa: E402
from lampic.loaders import load  # noqa: E402

DATA = os.path.join("data", "chunk-000", "file-000.parquet")
META = os.path.join("meta", "episodes", "chunk-000", "file-000.parquet")
TAKES = 5
FLUSH_EVERY = 3                       # LeRobot writes the episodes' metadata in batches (of 10)


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("v3")
    with mock.patch.dict(synth.FAULTS, clear=True):
        ds = load(synth.write_v21(str(tmp / "src"), n_episodes=TAKES, n_frames=150))
    export_lerobot_v3(ds, str(tmp / "ds"))
    return str(tmp / "ds")


class _Recorder:
    """Saves the takes of a finished v3 dataset again, one by one, in the order LeRobot 0.7.1 writes its files."""

    def __init__(self, source, root):
        self.source, self.root = source, str(root)
        self.data, self.meta = (pq.read_table(os.path.join(source, f)) for f in (DATA, META))
        with open(os.path.join(source, "meta", "info.json")) as f:
            self.info = json.load(f)
        for f in (DATA, META):
            os.makedirs(os.path.dirname(os.path.join(self.root, f)), exist_ok=True)
        shutil.copytree(os.path.join(source, "videos"), os.path.join(self.root, "videos"))
        shutil.copy(os.path.join(source, "meta", "tasks.parquet"), os.path.join(self.root, "meta"))
        self.saved = self.flushed = 0
        self.data_file, self.meta_file = pq.ParquetWriter(os.path.join(self.root, DATA), self.data.schema), None
        self._count()

    def _count(self):
        with open(os.path.join(self.root, "meta", "info.json"), "w") as f:
            json.dump({**self.info, "total_episodes": self.saved}, f)

    def _flush(self):
        if self.meta_file is None:
            self.meta_file = pq.ParquetWriter(os.path.join(self.root, META), self.meta.schema)
        self.meta_file.write_table(self.meta.slice(self.flushed, self.saved - self.flushed))
        self.flushed = self.saved

    def save(self, n=1):
        for _ in range(n):
            rows = np.flatnonzero(np.asarray(self.data["episode_index"]) == self.saved)
            self.data_file.write_table(self.data.slice(int(rows[0]), len(rows)))
            self.saved += 1
            if self.saved % FLUSH_EVERY == 0:
                self._flush()
            self._count()

    def finalize(self):
        self.data_file.close()
        self._flush()
        self.meta_file.close()


@pytest.fixture
def recorder(recorded, tmp_path):
    return _Recorder(recorded, tmp_path / "rec")


def _watch(root, **options):
    sup = LiveSupervisor(source=root, video=False)
    watch_folder(root, sup, poll_s=0.01, settle_s=0.05, **options)
    return sup


def _verdicts(sup):
    return [(r.episode, r.verdict, r.decision) for r in sup.records]


GOOD = [(i, "pass", "keep") for i in range(TAKES)]


def test_takes_are_checked_once_the_recorder_has_closed_its_files(recorder):
    recorder.save(FLUSH_EVERY)                        # now the metadata file is there, and still open

    def record():
        time.sleep(0.4)
        recorder.save(TAKES - FLUSH_EVERY)
        time.sleep(0.4)
        assert sup.records == []                      # nothing can be read yet, so nothing is judged
        recorder.finalize()

    sup = LiveSupervisor(source=recorder.root, video=False)
    t = threading.Thread(target=record)
    t.start()
    watch_folder(recorder.root, sup, poll_s=0.01, settle_s=0.05, max_episodes=TAKES, idle_timeout_s=5)
    t.join()
    assert _verdicts(sup) == GOOD


@pytest.mark.parametrize("takes", [FLUSH_EVERY - 1, FLUSH_EVERY + 1])
def test_a_watch_that_ends_first_names_the_takes_it_did_not_check(recorder, takes, capsys):
    recorder.save(takes)
    assert _watch(recorder.root, idle_timeout_s=0.4).records == []
    said = capsys.readouterr().err
    assert all(f"episode {i}" in said for i in range(takes)) and "not checked" in said
    assert "lampic audit" in said
    recorder.finalize()


def test_a_pause_between_takes_does_not_condemn_them(recorder, monkeypatch):
    monkeypatch.setattr("lampic.live.hooks.STALLED_S", 0.1)
    monkeypatch.setattr("lampic.live.hooks.STALLED_BEFORE_S", 0.1)
    recorder.save(FLUSH_EVERY)
    assert _watch(recorder.root, idle_timeout_s=0.6).records == []
    recorder.finalize()


def test_idle_time_counts_from_the_last_saved_take(recorder):
    done = threading.Event()

    def record():
        for _ in range(TAKES):
            time.sleep(0.3)
            recorder.save()
        recorder.finalize()
        done.set()

    t = threading.Thread(target=record)
    t.start()
    sup = _watch(recorder.root, idle_timeout_s=1.2)   # shorter than the whole recording
    t.join()
    assert done.is_set() and _verdicts(sup) == GOOD


def test_a_recorder_that_died_leaves_takes_that_fail_with_the_reason(recorder):
    recorder.save(FLUSH_EVERY)
    stop = threading.Event()
    stop.set()                                        # `--record` without lerobot here: the recorder is gone
    sup = _watch(recorder.root, stop_event=stop)
    assert [r.verdict for r in sup.records] == ["fail"] * FLUSH_EVERY
    assert all("never finished" in r.reason for r in sup.records)
    recorder.finalize()


def test_a_finished_dataset_is_checked_right_away(recorded):
    assert _verdicts(_watch(recorded, max_episodes=TAKES, idle_timeout_s=5)) == GOOD


def test_beside_the_real_lerobot_recorder(tmp_path):
    pytest.importorskip("lerobot")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    names = [f"j{i}" for i in range(6)]
    joints = {"dtype": "float32", "shape": (6,), "names": names}
    ds = LeRobotDataset.create("me/x", fps=30, root=tmp_path / "ds", use_videos=False,
                               features={"observation.state": joints, "action": joints})

    def save(n):
        for _ in range(n):
            for i in range(60):
                s = np.sin(np.pi * i / 30 + np.arange(6) * 0.4 + ds.meta.total_episodes).astype(np.float32)
                ds.add_frame({"observation.state": s, "action": s.copy(), "task": "pick"})
            ds.save_episode()

    save(11)                                          # its metadata comes in batches of 10
    root = str(tmp_path / "ds")
    assert _watch(root, idle_timeout_s=0.5).records == []
    ds.finalize()
    sup = _watch(root, max_episodes=11, idle_timeout_s=5)
    assert len(sup.records) == 11 and not any("could not load" in r.reason for r in sup.records)
