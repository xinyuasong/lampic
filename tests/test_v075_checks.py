"""Faults that 0.7.3 and 0.7.4 no longer found: a dead arm, a frozen encoder and a gripper on another scale."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_v056 import (
    _ds,  # noqa: E402
    _ep,  # noqa: E402
)

from lampic.checks._util import action_is_delta, paired_spaces  # noqa: E402
from lampic.engine import run_audit  # noqa: E402

FPS = 30.0
TICK = 0.088                 # degrees per step of a 12-bit encoder
ARM = ["shoulder.pos", "elbow.pos", "wrist.pos"]


def _found(ds, code):
    return [f.episode for f in run_audit(ds, video=False).findings if f.code == code]


def _moves(seed, late=0.1, speed=1.0, n=240, joints=3):
    """Smooth moves of each joint: what it reads, LATE seconds behind the command, and the command."""
    rng = np.random.default_rng(seed)
    hz, start = rng.uniform(0.3, 0.9, (joints, 3)) * speed, rng.uniform(0, 6.28, (joints, 3))
    t = np.arange(n) / FPS

    def at(t):
        return 20 * np.sin(2 * np.pi * hz * t[:, None, None] + start).mean(axis=2)

    return at(t - late) + rng.normal(0, 0.01, (n, joints)), at(t)


@pytest.mark.parametrize("flicker", [True, False])
@pytest.mark.parametrize("dead", [True, False])
def test_an_arm_that_never_moves_is_held_beside_a_gripper_that_only_flickers(flicker, dead):
    names = [f"joint{i}.pos" for i in range(1, 8)] + ["gripper.pos"]
    eps = []
    for i in range(10):
        rng = np.random.default_rng(100 + i)
        s, a = (np.round(x / TICK) * TICK for x in _moves(i, joints=8))
        if dead and i == 3:
            a[:] = s[0]
            s = s[0] + TICK * (rng.random(s.shape) < 0.03)
        a[:, 7] = 1.76
        s[:, 7] = 1.76 + flicker * TICK * (rng.random(len(s)) < 0.03)
        eps.append(_ep(i, s, a, names, names))
    assert _found(_ds(eps), "idle.dead_episode") == ([3] if dead else [])


def _frozen(late, speed, commands=ARM):
    eps = []
    for i in range(8):
        s, a = _moves(i, late, speed)
        if i == 5:
            s[100:200, 1] = s[100, 1]
        eps.append(_ep(i, s, a, ARM, commands))
    return _ds(eps)


@pytest.mark.parametrize("late, speed", [(0.1, 1.0), (0.2, 1.0), (0.25, 1.0), (0.2, 1.5), (0.35, 1.0), (0.5, 1.0)])
def test_a_frozen_encoder_is_found_when_the_arm_follows_late(late, speed):
    ds = _frozen(late, speed)
    assert not action_is_delta(ds)
    assert _found(ds, "integrity.frozen_encoder") == [5]


@pytest.mark.parametrize("ending", [".cmd", "_goal", ".target", ".pos.cmd", "_position_command"])
def test_a_frozen_encoder_is_found_when_commands_have_their_own_names(ending):
    ds = _frozen(0.1, 1.0, [n.removesuffix(".pos") + ending for n in ARM])
    assert _found(ds, "integrity.frozen_encoder") == [5]


@pytest.mark.parametrize("commands", [
    ["shoulder.vel", "elbow.vel", "wrist.vel"],
    ["elbow.cmd", "shoulder.cmd", "wrist.cmd"],          # another order: column 0 is not the same joint
    ["x.cmd", "y.cmd", "z.cmd"],
])
def test_other_commands_are_not_paired_with_the_readings(commands):
    assert not paired_spaces(ARM, commands)


@pytest.mark.parametrize("per_second", [1.0, 1 / FPS, 0.3, 0.1])
@pytest.mark.parametrize("speed", [0.2, 1.0, 2.0])
def test_speed_commands_are_still_told_from_positions(per_second, speed):
    eps = []
    for i in range(6):
        s, _ = _moves(i, 0.0, speed)
        eps.append(_ep(i, s, np.gradient(_moves(i, 0.0, speed)[1], 1 / FPS, axis=0) * per_second, list("abc"), list("abc")))
    assert action_is_delta(_ds(eps))


@pytest.mark.parametrize("other_scale, held", [(None, []), (2, [2]), (10, [10])])
def test_a_resting_gripper_on_another_scale_is_held(other_scale, held):
    names = ["shoulder.pos", "elbow.pos", "gripper.pos"]
    eps = []
    for i in range(12):
        s, a = _moves(i)
        # few episodes pick something up, the others leave the gripper alone
        grip = 15 + 9 * np.clip(3 * np.sin(np.linspace(0, 12, len(s))), -1, 1) if i >= 9 else np.full(len(s), 10.0)
        scale = 100 if i == other_scale else 1
        s[:, 2] = scale * (np.r_[np.full(3, grip[0]), grip[:-3]] + np.random.default_rng(i).choice([-0.05, 0, 0.05], len(s)))
        a[:, 2] = scale * grip
        eps.append(_ep(i, s, a, names, names))
    assert sorted(set(_found(_ds(eps), "gripper.scale_mixed"))) == held
