"""Cameras that run at another rate than the robot data (30 pictures a second beside 50 rows). Every picture is there,
so nothing was lost, and a picture that is really missing is still found."""

import json
import os

import numpy as np
import pytest

from lampic.engine import run_audit
from lampic.export import export_lerobot_v3
from lampic.live.hooks import watch_folder
from lampic.live.supervisor import LiveSupervisor
from lampic.loaders import load
from lampic.loaders.lerobot import _check_video_segments
from lampic.schema import Episode, VideoRef
from tests import synth

FRONT = "observation.images.front"
COUNTS = ("video.missing_frames", "video.extra_frames", "video.dropped_frames", "schema.video_span")


@pytest.fixture()
def make(tmp_path, monkeypatch):
    """A clean set of 4 episodes at 30 rows a second whose front camera runs at RATE and is DECLARED to. In episode 1 it
    LOST pictures half way: the clock of the video runs on without them. PER_ROW: one picture for every row, on a clock
    that says RATE."""
    def _make(rate, declared=None, lost=0, per_row=False):
        write = synth.write_mp4

        def filmed(path, frames, start_pts=0):
            if FRONT not in path:
                return write(path, frames, start_pts)
            t = np.arange(len(frames)) / synth_fps if per_row else np.arange(round(len(frames) / synth_fps * rate)) / rate
            if lost and path.endswith("_000001.mp4"):
                t = np.delete(t, slice(len(t) // 2, len(t) // 2 + lost))
            with monkeypatch.context() as m:
                m.setattr(synth, "FPS", rate)
                write(path, [frames[min(round(x * synth_fps), len(frames) - 1)] for x in t], start_pts)

        synth_fps = synth.FPS
        with monkeypatch.context() as m:
            m.setattr(synth, "FAULTS", {})
            m.setattr(synth, "write_mp4", filmed)
            root = synth.write_v21(str(tmp_path / "set"), n_episodes=4)
        path = os.path.join(root, "meta", "info.json")
        with open(path, encoding="utf-8") as f:
            info = json.load(f)
        if declared:
            info["features"][FRONT]["info"] = {"video.fps": declared, "video.codec": "h264"}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(info, f)
        return root
    return _make


def _found(root, codes=COUNTS):
    return [f for f in run_audit(load(root)).findings if f.code in codes]


@pytest.mark.parametrize("rate", [18, 25, 60])
def test_a_camera_with_its_own_rate_lost_nothing(make, rate):
    assert _found(make(rate, declared=rate)) == []


@pytest.mark.parametrize("rate", [18, 60])
def test_pictures_that_are_really_missing_are_still_found(make, rate):
    (f,) = _found(make(rate, declared=rate, lost=12))
    assert (f.code, f.severity, f.episode, f.value) == ("video.missing_frames", "error", 1, 12.0)
    assert f"at {rate} pictures a second" in f.message


@pytest.mark.parametrize("declared", [None, 30])
def test_a_slow_video_that_nobody_declared_is_still_an_error(make, declared):
    """30 a second were meant to be there: this recorder lost two of five."""
    found = _found(make(18, declared=declared))
    assert {(f.code, f.severity) for f in found} == {("video.missing_frames", "error")}
    assert {f.episode for f in found} == {0, 1, 2, 3}


def test_a_same_rate_video_that_lost_much_is_still_an_error(make):
    (f,) = _found(make(30, declared=30, lost=96))
    assert (f.severity, f.episode, f.value) == ("error", 1, 96.0)


@pytest.mark.parametrize("rate", [18, 60])
def test_one_picture_per_row_on_a_wrong_clock_is_judged_by_rows(make, rate):
    found = _found(make(rate, declared=rate, lost=12, per_row=True))
    assert [(f.code, f.severity, f.episode, f.value) for f in found] == [("video.missing_frames", "error", 1, 12.0)]


def test_the_loader_stops_on_such_a_set_and_the_note_says_what_helps(make):
    root = make(25, declared=25)
    (f,) = _found(root, ("video.frame_rate",))
    assert f.severity == "warn" and f.episode is None and f.camera == FRONT
    assert "25 pictures a second" in f.message and "30 rows" in f.message
    assert "tolerance_s=0.02," in f.message and "lampic export" in f.message
    assert 0.0133 < f.value <= 0.021        # half a picture at most is 0.02 s


@pytest.mark.parametrize("rate", [30, 60])
def test_no_note_when_every_row_has_its_picture(make, rate):
    assert _found(make(rate, declared=rate), ("video.frame_rate",)) == []


def test_an_export_has_one_picture_per_row(make, tmp_path):
    root = make(18, declared=18)
    out = str(tmp_path / "clean")
    export_lerobot_v3(load(root), out, keep_episodes=[0, 1, 2, 3])
    assert _found(out, (*COUNTS, "video.frame_rate")) == []
    with open(os.path.join(out, "meta", "info.json"), encoding="utf-8") as f:
        assert json.load(f)["features"][FRONT]["info"]["video.fps"] == 30


@pytest.mark.parametrize("declared, beside, errors", [(30, 0.04, 0), (30, 0.08, 1), (50, 0.04, 1)])
def test_a_v3_segment_may_end_one_picture_of_its_own_camera_beside_the_rows(declared, beside, errors):
    ep = Episode(index=0, fps=50.0, t=np.arange(500) / 50, frame_index=None, signals={}, names={},
                 videos=[VideoRef(FRONT, "mp4", "file-000.mp4", from_ts=0.0, to_ts=10.0 - beside)])
    found = []
    _check_video_segments([ep], 50.0, found, {FRONT: {"info": {"video.fps": declared}}})
    assert [f.code for f in found] == ["schema.video_span"] * errors


@pytest.mark.parametrize("lost, bad", [(0, []), (12, [1])])
def test_watch_judges_such_a_camera_the_same_way(make, lost, bad):
    root = make(18, declared=18, lost=lost)
    sup = LiveSupervisor(source=root, video=True)
    watch_folder(root, sup, poll_s=0.01, settle_s=0.05, max_episodes=4, idle_timeout_s=10.0)
    assert len(sup.records) == 4
    codes = {r.episode: [f.code for f in r.findings if f.code in COUNTS or f.code.endswith("check_failed")] for r in sup.records}
    assert codes == {i: ["video.missing_frames"] if i in bad else [] for i in range(4)}
