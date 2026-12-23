"""Faults that a short cut mends, or that hide nothing, don't cost the whole take."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_v056 import (
    _ds,  # noqa: E402
    _ep,  # noqa: E402
)
from test_v073_loaders import _found, _js, _mcap, _walk  # noqa: E402

from lampic.checks import video as video_checks  # noqa: E402
from lampic.config import Thresholds  # noqa: E402
from lampic.context import build_context  # noqa: E402
from lampic.engine import run_audit  # noqa: E402
from lampic.live.stream import StreamingMonitor  # noqa: E402
from lampic.loaders import load  # noqa: E402
from lampic.schema import VideoFeatures  # noqa: E402

N, FPS = 300, 30.0


@pytest.mark.parametrize("dark, severity, advice", [
    ([(0, 6)], "warn", "cut the first 0.20 s"),
    ([(290, 300)], "warn", "cut the last 0.33 s"),
    ([(0, 6), (297, 300)], "warn", "cut the first 0.20 s and the last 0.10 s"),
    ([(0, 40)], "error", ""),                         # over a second: not a camera waking up
    ([(100, 106)], "error", ""),
    ([(0, 6), (100, 106)], "error", ""),
    ([(0, 300)], "error", ""),
])
def test_black_pictures_at_the_ends_are_cut_and_not_held(dark, severity, advice):
    x = np.sin(np.linspace(0, 20, N))[:, None] * np.ones((1, 6))
    names = [f"j{i}.pos" for i in range(6)]
    ds = _ds([_ep(0, x, x, names, names, fps=FPS)])
    black = np.zeros(N, dtype=bool)
    for a, b in dark:
        black[a:b] = True
    vf = VideoFeatures(camera="observation.images.wrist", t=np.arange(N) / FPS, luma=np.where(black, 1.0, 90.0),
                       luma_std=np.where(black, 0.1, 40.0), diff=np.full(N, 1.0), flow=np.full(N, 1.0),
                       kind="video", expected=None)
    (f,) = [f for f in video_checks.check_video(ds, build_context(ds), {0: [vf]}, Thresholds(), {}) if f.code == "video.black"]
    assert f.severity == severity and f.message.endswith(advice) and ("cut" in f.message) == bool(advice)


@pytest.mark.parametrize("dark, flagged", [((0, 6), False), ((0, 40), True), ((60, 63), True)])
def test_a_camera_that_wakes_up_while_recording_is_no_fault(dark, flagged):
    mon = StreamingMonitor(fps=FPS, joint_names=["a.pos"])
    picture = np.random.default_rng(0).integers(0, 255, (60, 80, 3), dtype=np.uint8)
    for i in range(90):
        mon.push_frame(t=i / FPS, state=np.array([np.sin(i / 9)]),
                       images={"observation.images.wrist": np.zeros_like(picture) if dark[0] <= i < dark[1] else np.roll(picture, i, 1)})
    assert bool([f for f in mon.findings if f.code == "video.black"]) == flagged


@pytest.mark.parametrize("hz, lost, severity", [
    (100, [(50 * k, 3) for k in range(1, 9)], "warn"),       # 40 ms at most, 24 of 1000 samples
    (100, [(300, 20)], "error"),                             # 0.2 s in one piece
    (100, [(12 * k, 3) for k in range(1, 40)], "error"),     # over 5% of the samples
    (30, [(20 * k, 3) for k in range(1, 9)], "error"),
])
def test_a_fast_stream_that_is_late_now_and_then_is_a_warning(tmp_path, hz, lost, severity):
    n = 10 * hz
    keep = np.ones(n, dtype=bool)
    for at, k in lost:
        keep[at:at + k] = False
    s, t = _walk(n), np.arange(n) / hz
    ds = load(_mcap(tmp_path / "a.mcap", {"/joint_states": (t[keep], _js(s[keep])), "/command": (t[keep], _js(s[keep]))}))
    res = run_audit(ds, video=False)
    assert [f.severity for f in res.findings if f.code == "schema.timestamp_gap"] == [severity]
    assert not _found(ds, "schema.topic_stops_early")
