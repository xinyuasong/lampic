"""Where a softer or a stricter rule ends: lost chunks, commands that are mostly missing, small and fast motion."""

import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_v056 import (
    _ds,  # noqa: E402
    _ep,  # noqa: E402
)
from test_v073_loaders import _found, _js, _mcap, _walk, _zarr  # noqa: E402

from lampic.engine import run_audit  # noqa: E402
from lampic.loaders import load  # noqa: E402

FPS = 30


# ---- Zarr: was a chunk that isn't there lost, or did it hold only zeros?
def _put(root, key, x, lost=(), chunk=(50, 99)):
    """As zarr writes it: chunks of only zeros are left out. Those in LOST were written and then lost."""
    d = root / "data" / key
    d.mkdir(parents=True, exist_ok=True)
    for old in d.glob("[0-9]*"):
        old.unlink()
    w = min(chunk[1], x.shape[1])
    (d / ".zarray").write_text(json.dumps({"zarr_format": 2, "shape": x.shape, "chunks": [chunk[0], w], "dtype": x.dtype.str,
                                           "compressor": None, "filters": None, "fill_value": 0, "order": "C"}))
    for r in range(0, len(x), chunk[0]):
        for c in range(0, x.shape[1], w):
            part = x[r:r + chunk[0], c:c + w]
            if part.any() and (r // chunk[0], c // w) not in lost:
                (d / f"{r // chunk[0]}.{c // w}").write_bytes(part.tobytes())


def _missing(root):
    return [(f.episode, f.severity) for f in _found(load(str(root), fps=10), "schema.missing_file")]


@pytest.mark.parametrize("key", ["action", "keypoint"])
def test_a_lost_chunk_is_an_error_although_the_array_has_zeros_elsewhere(tmp_path, key):
    root = _zarr(tmp_path, [100, 200, 300])
    x = _walk(300).astype("<f4") + 1
    x[[0, 1, 2, 100, 101, 102, 200]] = 0
    _put(root, key, x, lost=[(3, 0)])                                  # rows 150 to 199, the end of an episode
    assert _missing(root) == [(1, "error")]


@pytest.mark.parametrize("key, said", [("action", [(1, "warn")]), ("keypoint", [])])
def test_zeros_that_reach_over_the_edge_of_a_chunk_were_left_out(tmp_path, key, said):
    root = _zarr(tmp_path, [100, 200, 300])
    x = _walk(300).astype("<f4") + 1
    x[140:200] = 0
    _put(root, key, x)
    assert _missing(root) == said


def test_an_arm_that_is_never_commanded_has_no_lost_chunks(tmp_path):
    """Commands of two arms in chunks of their own: the one that rests is left out, a lost one of the other is an error."""
    root = _zarr(tmp_path, [100, 200, 300])
    x = np.hstack([_walk(300) + 1, np.zeros((300, 2))]).astype("<f4")
    x[140:160, 2:] = 1
    _put(root, "action", x, chunk=(50, 2))
    assert {s for _, s in _missing(root)} == {"warn"}
    _put(root, "action", x, lost=[(1, 0)], chunk=(50, 2))
    assert (0, "error") in _missing(root)


def test_an_array_without_values_is_named_once(tmp_path):
    root = _zarr(tmp_path, [100, 200, 300])
    _put(root, "keypoint", np.zeros((300, 6), "<f4"))
    ds = load(str(root), fps=10)
    assert not _found(ds, "schema.missing_file")
    assert len([f for f in ds.load_findings if "data/keypoint has no file" in f.message and f.severity == "info"]) == 1


# ---- MCAP: how much of the recording has a command?
def _commands(tmp_path, a, b, n=240):
    """8 s at 30 Hz with the commands of ticks A to B."""
    s, t = _walk(n), np.arange(n) / FPS
    path = _mcap(tmp_path / "a.mcap", {"/joint_states": (t, _js(s)), "/command": (t[a:b], _js(s[a:b]))})
    return [f.severity for f in _found(load(path), "schema.topic_stops_early")]


@pytest.mark.parametrize("a, b, severity", [(108, 132, "error"), (60, 200, "warn"), (0, 140, "warn"), (0, 10, "error"), (0, 5, "error")])
def test_a_late_start_and_an_early_end_of_the_commands_add_up(tmp_path, a, b, severity):
    assert _commands(tmp_path, a, b) == [severity]


@pytest.mark.parametrize("ticks", [[0], [0, 1], [0, 30, 60, 90], [0, 1, 2, 40, 41], [0, 90]])
def test_goals_sent_one_by_one_are_no_stream_that_died(tmp_path, ticks):
    s, t = _walk(240), np.arange(240) / FPS
    path = _mcap(tmp_path / "a.mcap", {"/joint_states": (t, _js(s)), "/command": (t[ticks], _js(s[ticks]))})
    assert not _found(load(path), "schema.topic_stops_early")


# ---- small and fast motion on a robot with many joints
NAMES = [f"{side}_{part}_{k}.pos" for side in ("left", "right") for part in ("arm", "leg") for k in range(7)] + ["waist_yaw.pos"]
TICK = 2 * np.pi / 2 ** 17


def _last_take(move, n=300):
    """Five takes in which all but the waist work, and one in which only MOVE(rows, x) moves something."""
    rng, eps = np.random.default_rng(0), []
    t = np.arange(n)[:, None] / FPS
    for i in range(6):
        x = np.zeros((n, 29)) + 0.1 + rng.normal(0, 2e-4, (n, 29))
        if i < 5:
            x[:, :28] += 0.5 * np.sin(2 * np.pi * rng.uniform(0.2, 0.6, 28) * t + rng.uniform(0, 6.28, 28))
        x[:, 28] = TICK * (1000 + (rng.random(n) < 0.03))
        if i == 5:
            move(t[:, 0], x)
        eps.append(_ep(i, x, np.vstack([x[1:], x[-1:]]), NAMES, NAMES, fps=FPS))
    return {f.code for f in run_audit(_ds(eps), video=False).findings if f.episode == 5 and f.code.startswith("idle.")}


def _sag(ticks):
    def move(t, x):
        x[:, 28] = TICK * np.round(1000 + ticks * np.clip((t - 3) / 1.2, 0, 1))
    return move


def _shake(hz):
    def move(t, x):
        x[:, 6] = 0.4 * np.sin(2 * np.pi * hz * t)
    return move


@pytest.mark.parametrize("move, dead", [
    (lambda t, x: None, True), (_sag(6), True), (_sag(18), True), (_sag(40), True),          # up to 0.1 degrees
    (_shake(0.5), False), (_shake(1), False), (_shake(2), False), (_shake(3), False),
])
def test_a_waist_that_sags_is_no_motion_and_a_wrist_that_shakes_is(move, dead):
    assert ("idle.dead_episode" in _last_take(move)) == dead


# ---- holes in a fast stream
@pytest.mark.parametrize("holes, width, severity", [(8, 8, "error"), (8, 3, "warn"), (16, 3, "error"), (4, 5, "error")])
def test_only_small_holes_in_a_fast_stream_are_a_warning(tmp_path, holes, width, severity):
    s, t = _walk(1500), np.arange(1500) / 100
    keep = np.ones(1500, dtype=bool)
    for h in range(holes):
        keep[100 + h * 80:100 + h * 80 + width] = False
    path = _mcap(tmp_path / "a.mcap", {"/joint_states": (t[keep], _js(s[keep])), "/command": (t, _js(s))})
    assert [f.severity for f in run_audit(load(path), video=False).findings if f.code == "schema.timestamp_gap"] == [severity]
