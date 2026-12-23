"""False alarms: a gripper that nobody named one, a robot that rests, and a label column without values."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_v056 import (
    _ds,  # noqa: E402
    _ep,  # noqa: E402
)

from lampic.engine import run_audit  # noqa: E402

FPS = 30.0
STEP = 3.34e-6               # one count of the gripper's encoder, in metres
NAMES = [f"left_joint_{i}" for i in range(7)]


def _findings(ds, code, **kw):
    return [f for f in run_audit(ds, video=False, **kw).findings if f.code == code]


def _grasps(n=10, dead=None, rest=None, jaws=0.0139):
    """Six joints and jaws that stop at the object (JAWS wide) while the command goes on to close.
    DEAD: (episode, joint) whose encoder freezes. REST: the episode in which the robot does nothing."""
    eps = []
    for i in range(n):
        rng = np.random.default_rng(i)
        t = np.arange(300) / FPS
        arm = 0.5 * np.sin(2 * np.pi * rng.uniform(0.1, 0.3, 6) * t[:, None] + rng.uniform(0, 6, 6))
        cmd = np.interp(t, [0, 1, 2, 3.5, 6, 7, 10], [0, 0.034, 0.034, 0.004, 0.006, 0.034, 0.034])
        a = np.c_[arm, cmd]
        if i == rest:
            a[:] = a[0] + rng.integers(-1, 2, a.shape) * STEP
        s = np.r_[a[:2], a[:-2]] + np.c_[rng.normal(0, 1e-4, (300, 6)), rng.integers(-1, 2, 300) * STEP]
        if i != rest:
            shut = np.flatnonzero((s[:, 6] < jaws) & (t > 2))
            s[shut, 6] = jaws + rng.integers(-60, 61) * STEP
            s[shut[:3], 6] += STEP * np.array([3, 2, 1])
        if dead and dead[0] == i:
            s[60:160, dead[1]] = s[60, dead[1]]
        eps.append(_ep(i, s, a, NAMES, NAMES))
    return _ds(eps)


def test_jaws_that_stop_on_an_object_are_no_dead_sensor():
    ds = _grasps()
    assert not _findings(ds, "integrity.frozen_encoder")
    (note,) = _findings(ds, "integrity.acts_like_gripper")
    assert "--gripper left_joint_6" in note.message and note.severity == "info"


@pytest.mark.parametrize("joint", [0, 3])
def test_a_dead_sensor_beside_them_is_still_found(joint):
    found = _findings(_grasps(dead=(4, joint)), "integrity.frozen_encoder")
    assert [(f.episode, f.joint) for f in found] == [(4, NAMES[joint])]


def test_a_sensor_that_dies_in_many_episodes_is_no_gripper():
    ds = _grasps()
    for e in ds.episodes[:6]:
        e.signals["observation.state"][60:160, 2] = e.signals["observation.state"][60, 2]
    assert [f.episode for f in _findings(ds, "integrity.frozen_encoder")] == [0, 1, 2, 3, 4, 5]


@pytest.mark.parametrize("flag", ["left_joint_6", "6"])
def test_a_joint_named_with_the_gripper_flag_is_one_for_every_check(flag):
    ds = _grasps(2)                      # too few to tell by itself
    assert _findings(ds, "integrity.frozen_encoder")
    assert not _findings(_grasps(2), "integrity.frozen_encoder", grippers=[flag])


def test_a_gripper_that_rests_closed_is_not_on_another_scale():
    assert not [f for f in _findings(_grasps(rest=5), "gripper.scale_mixed", grippers=["left_joint_6"]) if f.severity == "error"]


@pytest.mark.parametrize("scale", [1000, 100, 57.3, 12])
def test_a_gripper_logged_smaller_is_on_another_scale(scale):
    ds = _grasps()
    for k in ("observation.state", "action"):
        ds.episodes[5].signals[k][:, 6] /= scale
    assert [f.episode for f in _findings(ds, "gripper.scale_mixed", grippers=["left_joint_6"]) if f.severity == "error"] == [5]


def _with_column(name, value, episodes=range(10)):
    ds = _grasps()
    ds.fmt = "lerobot"
    for e in ds.episodes:
        e.signals[name] = np.full((e.length, 1), value if e.index in episodes else 0.5)
        e.names[name] = [name]
    return ds


@pytest.mark.parametrize("episodes", [range(10), [3]])
def test_a_label_column_without_values_does_not_hold_the_episode(episodes):
    found = _findings(_with_column("complementary_info.progress", np.nan, episodes), "integrity.nan_inf")
    assert found and {f.severity for f in found} == {"warn"}
    assert [f.episode for f in found] == ([None] if len(episodes) == 10 else [3])


@pytest.mark.parametrize("name", ["observation.force", "action.gripper"])
def test_a_column_that_a_model_reads_still_does(name):
    found = _findings(_with_column(name, np.nan), "integrity.nan_inf")
    assert [f.episode for f in found if f.severity == "error"] == list(range(10))
