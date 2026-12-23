"""`lampic watch` and a recorder that replaces its metadata files: Windows refuses that while the file is open."""

import json
import os
import sys
import threading
import time

import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_watch import _SimulatedLeRobotRecorder  # noqa: E402

from lampic.live.hooks import _MetaFolder, watch_folder  # noqa: E402
from lampic.live.supervisor import LiveSupervisor  # noqa: E402

_opened: list[str] = []
_counting = threading.Event()


def _hook(event, args):
    if event == "open" and _counting.is_set() and isinstance(args[0], str):
        _opened.append(os.path.basename(args[0]))


sys.addaudithook(_hook)


@pytest.fixture
def opened():
    _opened.clear()
    _counting.set()
    yield _opened
    _counting.clear()


def _swap(path, content):
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        f.write(content)
    os.replace(path + ".tmp", path)


@pytest.mark.parametrize("name", ["info.json", "episodes.jsonl"])
def test_waiting_for_the_next_take_does_not_keep_opening_the_metadata(tmp_path, opened, name):
    rec = _SimulatedLeRobotRecorder(str(tmp_path))
    rec.save_episode(n_frames=60)
    opened.clear()
    watch_folder(str(tmp_path), LiveSupervisor(source=str(tmp_path), video=False), poll_s=0.01, settle_s=0.05,
                 idle_timeout_s=1.0)
    assert 1 <= opened.count(name) <= 3               # once to look, and once or twice to load the take


def test_metadata_that_keeps_changing_is_left_alone(tmp_path, opened):
    os.makedirs(tmp_path / "meta")
    info = str(tmp_path / "meta" / "info.json")
    meta = _MetaFolder(str(tmp_path), settle_s=0.5)
    for i in range(20):
        _swap(info, json.dumps({"n": "x" * i}))       # another size each time, whatever the clock's resolution
        opened.clear()
        assert meta.info() == {}
        assert "info.json" not in opened
    time.sleep(0.6)
    assert meta.info() == {"n": "x" * 19}


def test_last_look_reads_metadata_that_only_just_changed(tmp_path):
    os.makedirs(tmp_path / "meta")
    _swap(str(tmp_path / "meta" / "info.json"), '{"n": 1}')
    meta = _MetaFolder(str(tmp_path), settle_s=60)
    assert meta.info() == {}
    meta.settle_s = 0
    assert meta.info() == {"n": 1}


def test_half_written_metadata_is_read_again_once_complete(tmp_path):
    os.makedirs(tmp_path / "meta")
    meta = _MetaFolder(str(tmp_path), settle_s=0)
    _swap(str(tmp_path / "meta" / "info.json"), '{"n": ')
    assert meta.info() == {}
    _swap(str(tmp_path / "meta" / "info.json"), '{"n": 22}')
    assert meta.info() == {"n": 22}
