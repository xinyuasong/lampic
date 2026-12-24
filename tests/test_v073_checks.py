"""0.7.3: a check that fails can't let a dataset pass, and verdicts hold for mixed frame rates, mixed tasks,
unpaired commands, slow episodes and broken stats."""

import multiprocessing
import os
import sys
import tracemalloc

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_v056 import _ds, _ep  # noqa: E402

from lampic import engine  # noqa: E402
from lampic.checks import gripper, integrity, kinematics, norm, split, stats, sync, video  # noqa: E402
from lampic.config import Thresholds  # noqa: E402
from lampic.context import build_context  # noqa: E402
from lampic.engine import run_audit  # noqa: E402
from lampic.schema import ERROR, WARN, Finding, VideoFeatures, VideoRef  # noqa: E402

J = ["a.pos", "b.pos", "c.pos"]


def _arm(idx, n=240, fps=30.0, delay=0.1, names=J, amp=20.0, speed=1.0):
    """Smooth moves that differ per episode; the reading follows the command DELAY seconds later."""
    rng = np.random.default_rng(idx)
    w, p = rng.uniform(0.3, 0.9, (len(names), 3)) * speed, rng.uniform(0, 6.28, (len(names), 3))
    t = np.arange(n) / fps

    def pose(t):
        return amp * np.sin(2 * np.pi * w[None] * t[:, None, None] + p[None]).mean(axis=2)

    return _ep(idx, pose(t - delay) + rng.normal(0, 0.01, (n, len(names))), pose(t), names, names, fps=fps)


def _found(res, code, episode=None):
    return [f for f in res.findings if f.code == code and (episode is None or f.episode == episode)]


def _codes(res):
    return {f.code for f in res.findings}


# --- a check that fails ----------------------------------------------------------------------------

@pytest.mark.parametrize("module, name", [
    (integrity, "check_schema"), (kinematics, "check_spikes"), (engine, "build_context"),
])
def test_dataset_does_not_pass_when_a_check_could_not_run(monkeypatch, module, name):
    def broken(*a, **k):
        raise IndexError("list index out of range")

    monkeypatch.setattr(module, name, broken)
    res = run_audit(_ds([_arm(i) for i in range(6)]), video=False)
    assert res.failed("error")
    assert any(f.code.endswith("check_failed") and f.severity == ERROR for f in res.findings)


def test_load_problems_are_reported_when_the_schema_check_fails(monkeypatch):
    def broken(ds, ctx):
        raise ValueError("boom")

    monkeypatch.setattr(integrity, "check_schema", broken)
    eps = [_arm(i) for i in range(6)]
    eps[3].load_findings.append(Finding("schema", "schema.missing_column", ERROR, "no such column", episode=3))
    res = run_audit(_ds(eps), video=False)
    assert 3 in res.quarantined


def test_load_problems_are_reported_once():
    eps = [_arm(i) for i in range(6)]
    eps[3].load_findings.append(Finding("schema", "schema.missing_column", ERROR, "no such column", episode=3))
    assert len(_found(run_audit(_ds(eps), video=False), "schema.missing_column")) == 1


def test_load_problems_of_an_episode_left_out_are_reported():
    eps = [_arm(i) for i in range(6)]
    eps[3] = _arm(3, n=2)
    eps[3].load_findings.append(Finding("schema", "schema.missing_column", ERROR, "no such column", episode=3))
    assert _found(run_audit(_ds(eps), video=False), "schema.missing_column", 3)


def test_fewer_joint_names_than_joints_still_gives_a_report():
    eps = [_arm(i) for i in range(6)]
    eps = [_ep(e.index, e.state, e.action, J[:2], J[:2]) for e in eps]
    res = run_audit(_ds(eps), video=False)
    assert not [f for f in res.findings if f.code.endswith("check_failed")]


@pytest.mark.parametrize("fps", [0.0, float("nan"), -30.0])
def test_unusable_frame_rate_costs_one_episode(fps):
    eps = [_arm(i) for i in range(6)]
    eps[2].fps = fps
    res = run_audit(_ds(eps), video=False)
    assert res.quarantined == [2] and _found(res, "schema.bad_fps", 2)


def _kills_its_worker(x):
    if x == 3 and multiprocessing.parent_process() is not None:
        os._exit(9)
    return x * 10


def _raises(x):
    if x == 3:
        raise ValueError("bad picture")
    return x * 10


@pytest.mark.parametrize("fn, workers, why", [
    (_kills_its_worker, 2, "stopped"), (_raises, 2, "bad picture"), (_raises, 1, "bad picture"),
])
def test_one_bad_video_costs_only_that_video(fn, workers, why):
    got = list(engine._map_jobs(fn, list(range(6)), workers))
    assert [r for r, _ in got] == [0, 10, 20, None, 40, 50]
    assert why in got[3][1] and all(e is None for i, (_, e) in enumerate(got) if i != 3)


def test_videos_are_read_here_when_no_worker_can_start(monkeypatch):
    class NoPool:
        def __init__(self, *a, **k):
            raise PermissionError("no processes here")

    monkeypatch.setattr(engine, "ProcessPoolExecutor", NoPool)
    assert [r for r, _ in engine._map_jobs(_raises, [0, 1, 2, 4, 5], 2)] == [0, 10, 20, 40, 50]


def test_video_that_stops_its_reader_is_reported(monkeypatch):
    def reader(job):
        raise RuntimeError("too big")

    monkeypatch.setattr(engine, "_video_job", reader)
    eps = [_arm(i) for i in range(5)]
    for e in eps:
        e.videos = [VideoRef(key="cam", kind="frames", frames=[])]
    res = run_audit(_ds(eps), workers=1)
    assert len(_found(res, "video.decode_error")) == 5 and "too big" in _found(res, "video.decode_error")[0].message


# --- frame rates -----------------------------------------------------------------------------------

def test_same_command_delay_at_two_frame_rates_is_fine():
    eps = [_arm(i, n=480 if i >= 12 else 240, fps=60.0 if i >= 12 else 30.0, delay=0.2) for i in range(16)]
    res = run_audit(_ds(eps), video=False)
    assert not _found(res, "sign.command_lag") and res.quarantined == []


def test_late_commands_are_reported_in_the_episodes_own_frames():
    eps = [_arm(i, n=480, fps=60.0, delay=0.1) for i in range(8)]
    eps[7] = _arm(7, n=240, fps=30.0, delay=0.4)
    (f,) = _found(run_audit(_ds(eps), video=False), "sign.command_lag")
    assert f.episode == 7 and "by 9 frames" in f.message and f.value == pytest.approx(0.3, abs=0.04)


def test_mixed_frame_rates_are_named():
    eps = [_arm(i, fps=60.0 if i >= 4 else 30.0) for i in range(6)]
    (f,) = _found(run_audit(_ds(eps), video=False), "schema.mixed_fps")
    assert f.severity == WARN and "4 at 30" in f.message and "2 at 60" in f.message


def test_small_frame_rate_differences_are_normal():
    eps = [_arm(i, fps=fps) for i, fps in enumerate([29.7, 30.0, 30.2, 29.9, 30.4])]
    assert not _found(run_audit(_ds(eps), video=False), "schema.mixed_fps")


def _view(ep, fps, still_from, moves=()):
    """What a fixed camera saw: the arm's cell moves until STILL_FROM seconds, another cell during MOVES."""
    t = np.arange(int(ep.length / ep.fps * fps)) / fps
    cells = np.full((len(t), 16), 0.01)
    cells[t < still_from, 0] = 3.0
    for a, b in moves:
        cells[(t >= a) & (t < b), 9] = 12.0
    flat = np.full(len(t), 50.0)
    return VideoFeatures(camera="top", kind="frames", t=t, luma=flat, luma_std=flat, diff=flat, flow=cells.mean(axis=1),
                         expected=None, flow_cells=cells)


def test_scene_change_is_found_by_a_camera_slower_than_the_joints():
    eps, views = [], {}
    for i in range(5):
        e = _arm(i, n=800, fps=100.0)
        for x in e.signals.values():
            x[300:] = x[300]
        eps.append(e)
        views[i] = [_view(e, 10, 3.0, [(5, 6.5)] if i == 2 else [])]
    ds = _ds(eps)
    found = video.check_scene_change(ds, build_context(ds), views, Thresholds(), {"top": "fixed"})
    assert [f.episode for f in found] == [2]


def test_camera_lag_limits_use_the_episodes_frame_rate():
    eps = [_arm(i, fps=60.0) for i in range(4)]
    ds = _ds(eps)
    ds.fps = 10.0
    ests = {e.index: _view(e, 60, 8.0) for e in eps}
    ctx = build_context(ds)
    for e in eps:
        m = ctx.motion[e.index]
        ests[e.index].flow_cells = None
        ests[e.index].flow = m
    found, _ = sync.check_lag(ds, ctx, {k: [v] for k, v in ests.items()}, Thresholds())
    (typical,) = [f for f in found if f.code == "lag.typical"]
    assert "one frame = 17 ms" in typical.message


# --- commands that don't pair with readings, or are steps --------------------------------------------

def _speeds(idx, n=240):
    """Commands are speeds; joint a stands still from second 3 to 6 while its command shakes around 0."""
    rng = np.random.default_rng(idx)
    a = np.apply_along_axis(lambda c: np.convolve(c, np.ones(9) / 9, "same"), 0, rng.normal(0, 3.0, (n, 3)))
    a[90:180, 0] = np.where(np.arange(90) % 2, 1.0, -1.0)
    s = np.cumsum(a, axis=0) / 30
    s[90:180, 0] = s[90, 0]
    s[180:, 0] += s[179, 0] - s[180, 0]
    return s, a


@pytest.mark.parametrize("anames", [J, ["x", "y", "z"]])
def test_reading_is_not_frozen_against_a_command_it_does_not_copy(anames):
    eps = [_ep(i, *_speeds(i), J, anames) for i in range(6)]
    assert not _found(run_audit(_ds(eps), video=False), "integrity.frozen_encoder")


def test_step_commands_have_no_calibration_offset():
    eps = []
    for i in range(8):
        s, a = _speeds(i)
        eps.append(_ep(i, s + (10 if i == 5 else 0), a, J, J))
    ds = _ds(eps)
    assert not [f for f in kinematics.check_sign(ds, build_context(ds)) if f.code == "sign.calibration_offset"]


# --- verdicts that held good episodes ----------------------------------------------------------------

G = [*J, "gripper.pos"]


def _task(idx, picks):
    e = _arm(idx, names=G)
    rng = np.random.default_rng(100 + idx)
    n = e.length
    wave = 15 + 9 * np.clip(3 * np.sin(np.linspace(0, 12, n)), -1, 1) if picks else np.full(n, 10.0)
    e.action[:, 3] = wave
    e.state[:, 3] = np.r_[np.full(3, wave[0]), wave[:-3]] + rng.choice([-0.05, 0, 0.05], n)
    return e


def test_using_the_gripper_is_not_another_scale():
    eps = [_task(i, picks=i >= 9) for i in range(12)]
    res = run_audit(_ds(eps), video=False)
    assert res.quarantined == [] and not [f for f in _found(res, "gripper.scale_mixed") if f.severity != "info"]


def test_gripper_logged_on_another_scale_is_still_held():
    eps = [_task(i, picks=True) for i in range(8)]
    for x in eps[5].signals.values():
        x[:, 3] *= 100
    ds = _ds(eps)
    found = gripper.check_gripper(ds, build_context(ds))
    assert [f.episode for f in found if f.code == "gripper.scale_mixed" and f.severity == ERROR] == [5]


def test_slow_episode_is_not_one_where_the_robot_never_moved():
    eps = [_arm(i, speed=2.0) for i in range(10)]
    eps[3] = _arm(3, speed=0.06, amp=30.0)
    for k, x in eps[3].signals.items():
        eps[3].signals[k] = np.round(x, 6)
    res = run_audit(_ds(eps), video=False)
    assert not _found(res, "idle.dead_episode") and res.quarantined == []


def test_robot_that_never_moves_is_still_held():
    eps = [_arm(i) for i in range(10)]
    for x in eps[3].signals.values():
        x[:] = x[0]
    assert run_audit(_ds(eps), video=False).quarantined == [3]


def test_idle_check_handles_an_episode_shorter_than_its_smoothing():
    eps = [_arm(i, n=2000, fps=1000.0) for i in range(5)] + [_arm(5, n=60, fps=1000.0)]
    ds = _ds(eps)
    stats.check_idle(ds, build_context(ds))


# --- values that are not numbers -----------------------------------------------------------------------

def _stats_of(eps, feat):
    X = np.concatenate([e.signals[feat] for e in eps])
    q01, q99 = np.percentile(X, [1, 99], axis=0)
    return {"mean": X.mean(0), "std": X.std(0), "min": X.min(0), "max": X.max(0), "q01": q01, "q99": q99}


@pytest.mark.parametrize("key, bad", [("std", np.nan), ("q01", np.nan), ("std", np.inf), ("mean", np.nan)])
def test_stats_that_are_not_numbers_are_an_error(key, bad):
    eps = [_arm(i) for i in range(6)]
    st = {f: _stats_of(eps, f) for f in ("observation.state", "action")}
    feats = {f: {"dtype": "float32", "shape": [3]} for f in st}
    assert "flat.nonfinite_stats" not in _codes(run_audit(_ds(eps, stats=st, features=feats), video=False))
    st["observation.state"][key][1] = bad
    (f,) = _found(run_audit(_ds(eps, stats=st, features=feats), video=False), "flat.nonfinite_stats")
    assert f.severity == ERROR and "b.pos" in f.message and key in f.message


def test_camera_stats_that_are_not_numbers_are_an_error():
    eps = [_arm(i) for i in range(6)]
    st = {"observation.images.top": {"mean": np.array([0.4, np.nan, 0.4]).reshape(3, 1, 1), "std": np.full((3, 1, 1), 0.2)}}
    ds = _ds(eps, stats=st, features={"observation.images.top": {"dtype": "video", "shape": [3, 8, 8]}})
    assert _found(run_audit(ds, video=False), "flat.nonfinite_stats")


def test_supplied_stats_that_are_not_numbers_are_an_error():
    eps = [_arm(i) for i in range(6)]
    ds = _ds(eps)
    ext = {"observation.state": _stats_of(eps, "observation.state")}
    ext["observation.state"]["q99"][2] = np.nan
    found = norm.check_norm(ds, build_context(ds), ext)
    assert [f.joint for f in found if f.code == "flat.nonfinite_stats" and f.severity == ERROR] == ["c.pos"]


def test_infinite_reading_in_one_episode_is_not_a_limit_setting():
    eps = [_arm(i) for i in range(6)]
    eps[3].state[:, 1] = np.inf
    assert run_audit(_ds(eps), video=False).quarantined == [3]


def test_infinite_channel_in_every_episode_is_a_limit_setting():
    eps = [_arm(i) for i in range(6)]
    for e in eps:
        e.signals["limits"], e.names["limits"] = np.full((e.length, 1), np.inf), ["max_force"]
    res = run_audit(_ds(eps), video=False)
    assert res.quarantined == [] and _found(res, "integrity.constant_inf")


def test_broken_timestamp_does_not_hide_missing_samples():
    e = _arm(0)
    e.t = np.r_[e.t[:100], np.nan, e.t[101:] + 1.9 / 30]
    (f,) = _found(run_audit(_ds([e] + [_arm(i) for i in range(1, 5)]), video=False), "schema.timestamp_gap", 0)
    assert f.value == 2


def test_picture_with_a_broken_time_is_kept():
    e = _arm(0, n=60)
    pictures = [(float(t), b"%d" % i) for i, t in enumerate(e.t) if i != 40]    # one row has no picture
    pictures[10] = (float("nan"), pictures[10][1])
    e.t[10] = np.nan
    e.videos = [VideoRef(key="cam", kind="frames", frames=pictures)]
    (v,) = integrity.with_filled_clocks(_ds([e])).episodes[0].videos
    assert [b for _, b in v.frames] == [b for _, b in pictures]
    assert v.frames[10][0] == pytest.approx(10 / 30)


def test_result_holds_the_recording_as_it_was_read():
    e = _arm(0)
    e.t[5] = np.nan
    res = run_audit(_ds([e] + [_arm(i) for i in range(1, 5)]), video=False)
    assert np.isnan(res.dataset.episodes[0].t[5])


def test_same_numbers_for_other_joints_are_not_a_duplicate():
    a, b = _arm(0), _arm(0)
    b.index, b.names = 1, {k: ["d.pos", "e.pos", "f.pos"] for k in b.names}
    ds = _ds([a, b])
    assert not integrity.check_duplicate_episodes(ds, build_context(ds))
    b.names = a.names
    assert integrity.check_duplicate_episodes(ds, build_context(ds))


# --- options and size --------------------------------------------------------------------------------

def test_gripper_name_that_is_not_there_is_named():
    eps = [_task(i, picks=True) for i in range(8)]
    ds = _ds(eps)
    found = gripper.check_gripper(ds, build_context(ds), None, ["claw_left"])
    (f,) = [f for f in found if f.code == "gripper.not_found"]
    assert f.severity == WARN and "claw_left" in f.message and "gripper.pos" in f.message
    assert "gripper.unknown" not in {f.code for f in found if "none named" in f.message}


def test_split_check_memory_does_not_grow_with_the_square_of_the_episodes():
    n = 4000
    rng = np.random.default_rng(0)
    eps = [_ep(i, rng.normal(0, 1, (4, 3)), rng.normal(0, 1, (4, 3)), J, J) for i in range(n)]
    ds = _ds(eps)
    ctx = build_context(ds)
    tracemalloc.start()
    split.check_split(ds, ctx)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 60e6      # a table of every pair holds 128 MB


@pytest.mark.parametrize("n", [40, 3000])
def test_split_check_still_finds_recording_blocks(n):
    rng = np.random.default_rng(1)
    blocks = np.repeat(rng.normal(0, 1, (n // 3 + 1, 3)), 3, axis=0)[:n]
    eps = [_ep(i, np.repeat((blocks[i] + rng.normal(0, 1e-4, 3))[None], 4, axis=0), np.zeros((4, 3)), J, J) for i in range(n)]
    ds = _ds(eps)
    assert "split.session_blocks" in {f.code for f in split.check_split(ds, build_context(ds))}
