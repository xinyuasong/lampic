"""Jaws whose command stands a little past open, and joints that rest at exactly 0."""
import numpy as np
import pytest

from lampic.checks import gripper, integrity
from lampic.context import build_context
from lampic.schema import Dataset, Episode

FPS = 30.0


def _ds(eps):
    return Dataset(root="mem", fmt="lerobot", version="3.0", fps=FPS, episodes=eps)


def _episode(i, state, action, names, anames=None):
    t = np.arange(len(state)) / FPS
    return Episode(index=i, fps=FPS, t=t, frame_index=np.arange(len(state)), videos=[],
                   signals={"observation.state": state, "action": action},
                   names={"observation.state": names, "action": anames or names})


def _follow(u, stop, top):
    """Jaws that follow the command 2 frames late, but no lower than STOP (an object) and no higher than TOP (their end)."""
    x = np.concatenate([u[:1], u[:1], u[:-2]])
    return np.clip(x, stop, top)


def _jaws(grasps, open_cmd=1.04, top=0.996, closed_cmd=0.0, flip=()):
    """Mostly open, one grasp of 3 s. GRASPS: where the object stops the jaws, None for an episode that grasps nothing."""
    rng = np.random.default_rng(0)
    eps = []
    for i, stop in enumerate(grasps):
        n = 600
        u = np.full(n, open_cmd)
        if stop is not None:
            u[200:290] = closed_cmd
            u[185:200], u[290:305] = np.linspace(open_cmd, closed_cmd, 15), np.linspace(closed_cmd, open_cmd, 15)
        x = _follow(u, 0.0 if stop is None else stop, top)
        if i in flip:
            x, u = 1 - x, 1 - u
        arm = np.sin(np.linspace(0, 9, n) + i) + rng.normal(0, 1e-3, n)
        eps.append(_episode(i, np.stack([arm, x], 1), np.stack([arm, u], 1), ["shoulder.pos", "gripper.pos"]))
    return _ds(eps)


def _read(ds):
    ctx = build_context(ds)
    return gripper.infer(ds, ctx)["gripper.pos"], gripper.check_gripper(ds, ctx)


@pytest.mark.parametrize("open_cmd", [1.04, 1.06, 1.08])
def test_a_command_a_little_past_open_is_not_a_grasp(open_cmd):
    read, found = _read(_jaws([0.45, 0.42, 0.47, 0.44, 0.46, 0.43, 0.45, 0.4], open_cmd))
    assert read["closing"] == -1 and read["down"] == 8
    assert not [f for f in found if f.code == "gripper.polarity_flip"]


def test_episodes_without_a_grasp_do_not_vote_with_the_open_end():
    read, found = _read(_jaws([0.41, None, 0.47, None, 0.38, None, 0.45, None, None, None], 1.07))
    assert read["closing"] == -1 and read["up"] == 0
    assert not [f for f in found if f.code == "gripper.polarity_flip"]


def test_a_real_flip_is_still_found_beside_a_command_past_open():
    _, found = _read(_jaws([0.45, 0.42, 0.47, 0.44, 0.46, 0.43, 0.45, 0.4, 0.44, 0.45], 1.07, flip=(3,)))
    assert [f.episode for f in found if f.code == "gripper.polarity_flip"] == [3]


def test_a_gentle_grasp_still_votes():
    # it squeezes only 0.1 past the object, and the jaws open 2 frames after they are told to
    read, _ = _read(_jaws([0.45, 0.42, 0.47, 0.44, 0.46], 0.99, closed_cmd=0.33))
    assert read["closing"] == -1 and read["down"] == 5


def _resting(glide=True, commanded=False, moves_on=False):
    """An arm whose joint mostly rests a little off 0, and passes through it in three episodes. In episode 5 it stands at exactly 0 for 3 s: it glides there, or
    jumps there from far away."""
    rng = np.random.default_rng(1)
    eps = []
    for i in range(12):
        n = 400
        x = np.full(n, 0.054 if i % 2 else 0.0072)
        x[n // 2:] += 0.0004
        if i in (3, 7, 9):
            x = 0.3 * np.sin(np.linspace(0, 6.3, n)) + 0.05
            x[np.abs(x) < 0.005] = 0.0          # its driver reports that as 0
        if i == 5:
            x = np.full(n, 0.0078 if glide else 0.3)
            x[200:290] = 0.0
            if glide:
                x[199] = x[290] = 0.0058
        other = np.sin(np.linspace(0, 9, n) + i) + rng.normal(0, 1e-3, n)
        u = x.copy()
        if moves_on and i == 5:
            u[200:290] = np.linspace(0, 0.4, 90)
        if commanded:
            action, cmds = np.stack([u, other], 1), ["left_a", "left_b"]
        else:
            action, cmds = np.stack([other, other, other], 1), ["cmd_x", "cmd_y", "cmd_z"]
        eps.append(_episode(i, np.stack([x, other], 1), action, ["left_a", "left_b"], cmds))
    return _ds(eps)


def _stuck(ds):
    return [f.episode for f in integrity.check_frozen_encoder(ds, build_context(ds)) if f.code == "integrity.stuck_zero"]


def test_a_joint_that_glides_to_0_rests_there():
    assert _stuck(_resting()) == []


def test_a_joint_that_jumps_to_0_has_lost_its_reading():
    assert _stuck(_resting(glide=False)) == [5]


def test_a_joint_that_stands_at_0_while_its_command_moves_on_is_lost():
    assert _stuck(_resting(commanded=True, moves_on=True)) == [5]


@pytest.mark.parametrize(("stays", "found"), [(True, []), (False, [5])])
def test_an_arm_parked_at_0_where_other_episodes_come_to_rest(stays, found):
    # passing through 0 is not enough: that says nothing about a joint that reads 0 from the first frame to the last
    eps = _resting().episodes
    for e in eps:
        x = e.signals["observation.state"][:, 0]
        if e.index == 5:
            x[:] = 0.0
        elif e.index in (3, 7, 9) and stays:
            x[150:210] = 0.0
            x[[149, 210]] = 0.006, -0.006
    ds = _ds(eps)
    assert [f.episode for f in integrity.check_frozen_encoder(ds, build_context(ds)) if f.code == "integrity.zero_episode"] == found


def _dead_band(lost=None, zero=None):
    """A driver that reports everything within 0.005 rad as 0, on a joint that hardly travels (0.2 rad)."""
    rng = np.random.default_rng(2)
    eps = []
    for i in range(12):
        n = 400
        x = np.full(n, 0.0252 if i % 2 else 0.027)
        x[n // 2:] += 0.0004
        if i >= 7:
            x = 0.1 * np.sin(np.linspace(0, 12.6, n) + i)
            x[150:210] = np.linspace(-0.0097, -0.0136, 60)
            x[151:209] = 0.0
        x = np.where(np.abs(x) < 0.005, 0.0, x)
        if i == lost:
            x[300:350], x[299], x[350] = 0.0, 0.08, 0.08
        if i == zero:
            x[:] = 0.0
        other = np.sin(np.linspace(0, 9, n) + i) + rng.normal(0, 1e-3, n)
        eps.append(_episode(i, np.stack([x, other], 1), np.stack([other] * 3, 1), ["left_a", "left_b"], ["cmd_x", "cmd_y", "cmd_z"]))
    return _ds(eps)


def test_a_driver_that_reports_small_readings_as_0_loses_none():
    assert _stuck(_dead_band()) == []
    ds = _dead_band(zero=4)
    assert not [f for f in integrity.check_frozen_encoder(ds, build_context(ds)) if f.code.startswith("integrity.zero")]


def test_beside_such_a_dead_band_a_lost_reading_is_still_found():
    assert _stuck(_dead_band(lost=8)) == [8]
