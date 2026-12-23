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
    held = {"integrity.frozen_encoder", "integrity.at_limit"}
    assert held & {f.code for f in run_audit(ds, video=False).findings}
    assert not held & {f.code for f in run_audit(_grasps(2), video=False, grippers=[flag]).findings}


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


def _reach(n=8, frames=300):
    """N episodes of six joints that follow their commands, two frames late."""
    out = []
    for i in range(n):
        rng = np.random.default_rng(100 + i)
        t = np.arange(frames) / FPS
        a = np.sin(2 * np.pi * rng.uniform(0.1, 0.3, 6) * t[:, None] + rng.uniform(0, 6, 6))
        out.append((np.r_[a[:2], a[:-2]] + rng.normal(0, 1e-4, a.shape), a))
    return out


def test_a_torque_of_zero_is_a_reading():
    """A gripper that touches nothing pushes with 0."""
    names = [*NAMES[:6], "gripper.tau"]
    eps = []
    for i, (s, a) in enumerate(_reach()):
        rng = np.random.default_rng(i)
        tau = np.where(np.arange(len(s)) % 200 < 120, 0.0, rng.uniform(0.63, 1.25, len(s)))
        eps.append(_ep(i, np.c_[s, tau], a, names, NAMES[:6]))
    assert not _findings(_ds(eps), "integrity.stuck_zero")


def _walking(depth=0.2):
    """The sideways speed of a walking robot: a stick with a dead zone, so 0 or at least 0.032."""
    names = [*NAMES[:6], "nav_y"]
    eps = []
    for i, (s, a) in enumerate(_reach()):
        y = np.zeros(len(s))
        y[100:290] = 0.032 + (depth - 0.032) * np.sin(np.linspace(0, np.pi, 190))
        if i == 1:
            y[102:104] = 0.0
        eps.append(_ep(i, np.c_[s, y], np.c_[a, y], names, names))
    return eps


def test_a_stick_at_the_edge_of_its_dead_zone_drops_nothing():
    assert not [f for f in _findings(_ds(_walking()), "spikes.zero_dropout") if f.message.startswith("action")]


def test_a_command_lost_in_the_middle_of_a_push_is_still_found():
    eps = _walking()
    eps[3].signals["action"][190:192, 6] = 0.0
    found = [f for f in _findings(_ds(eps), "spikes.zero_dropout") if f.message.startswith("action")]
    assert [(f.episode, f.frames) for f in found] == [(3, (190, 191))]


def test_a_short_push_on_a_stick_that_mostly_rests_is_no_glitch():
    """How fast the arm moves says nothing about a walking command that is 0 most of the time."""
    names = [*NAMES[:6], "base_vx"]
    eps = []
    for i, (s, a) in enumerate(_reach(75)):
        rng = np.random.default_rng(i)
        x = np.zeros(len(s))
        if i % 12 == 0:
            x[150:190] = np.repeat(rng.uniform(0.05, 0.5, 20), 2)
        if i == 4:
            x[60:62] = 0.1
        eps.append(_ep(i, np.c_[s, np.zeros(len(s))], np.c_[a, x], names, names))
    assert not _findings(_ds(eps), "spikes.glitch")
    eps[12].signals["action"][100, 6] = 30.0
    assert [(f.episode, f.frames) for f in _findings(_ds(eps), "spikes.glitch")] == [(12, (100, 100))]


HANDS = [f"{side}_{part}" for side in ("left", "right") for part in ("wrist_x", "wrist_y", "wrist_z", "grip")]


@pytest.mark.parametrize("half", [False, True])
def test_a_hand_marked_as_not_found_loses_no_message(half):
    """The flag may also say 0.5, "one of my two cameras sees it"."""
    eps = []
    for i in range(8):
        rng = np.random.default_rng(i)
        t = np.arange(300) / FPS
        x = 2 + 0.3 * np.sin(2 * np.pi * rng.uniform(0.1, 0.3, 8) * t[:, None] + rng.uniform(0, 6, 8))
        seen = np.ones((300, 2))
        seen[100:130] = 0
        if half:
            seen[140:170, 0] = 0.5
        x[seen[:, 0] == 0, :4] = 0
        x[seen[:, 1] == 0, 4:] = 0
        e = _ep(i, x, x.copy(), HANDS, HANDS)
        e.signals["observation.hand_valid"], e.names["observation.hand_valid"] = seen, ["left", "right"]
        eps.append(e)
    assert not _findings(_ds(eps), "spikes.zero_frame")


def _stalled(wakes_with_a_jump):
    """Joint 2 stands still for 1.7 s while its command is far away, then goes on."""
    eps = []
    for i, (s, a) in enumerate(_reach()):
        a[:, 2] = np.interp(np.arange(300), [0, 100, 140, 200, 299], [-0.8, 0, 0.6, 0.6, 0.6])
        s[2:, 2] = a[:-2, 2]
        if i == 5:
            stop = s[104, 2]
            s[104:155, 2] = stop
            if not wakes_with_a_jump:
                s[155:, 2] = np.minimum(stop + 0.01 * np.arange(1, 146), 0.6)
        eps.append(_ep(i, s, a, NAMES[:6], NAMES[:6]))
    return _ds(eps)


def test_a_joint_that_moves_on_from_where_it_stood_was_held_not_frozen():
    ds = _stalled(wakes_with_a_jump=False)
    assert not _findings(ds, "integrity.frozen_encoder")
    (f,) = _findings(ds, "integrity.at_limit")
    assert (f.episode, f.joint, f.severity) == (5, NAMES[2], "warn") and "moves on from there" in f.message


def test_a_joint_that_leaves_its_stop_with_its_command_was_blocked():
    """The joint can go no lower than -0.4 in this episode: it follows again as soon as the command is back."""
    eps = []
    for i, (s, a) in enumerate(_reach()):
        low = -0.4 if i == 5 else -1.0
        s[2:, 2] = np.maximum(a[:-2, 2], low)
        eps.append(_ep(i, s, a, NAMES[:6], NAMES[:6]))
    ds = _ds(eps)
    assert not _findings(ds, "integrity.frozen_encoder")
    assert {(f.episode, f.joint) for f in _findings(ds, "integrity.at_limit")} == {(5, NAMES[2])}


def test_a_sensor_that_wakes_up_somewhere_else_was_frozen():
    ds = _stalled(wakes_with_a_jump=True)
    assert [(f.episode, f.joint) for f in _findings(ds, "integrity.frozen_encoder")] == [(5, NAMES[2])]


def test_two_quaternions_in_one_column_are_read_one_by_one():
    names = [f"{side}_q{c}" for side in ("left", "right") for c in "xyzw"]
    eps = []
    for i, (s, a) in enumerate(_reach()):
        half = np.pi / 4 + 0.1 * s[:, :2]
        q = np.c_[np.sin(half[:, 0]), 0 * half, np.cos(half[:, 0]), 0 * half, np.sin(half[:, 1]), np.cos(half[:, 1])]
        e = _ep(i, s, a, NAMES[:6], NAMES[:6])
        e.signals["observation.tcp"], e.names["observation.tcp"] = q, names
        eps.append(e)
    assert not _findings(_ds(eps), "schema.not_quaternion")


def test_a_reading_and_its_command_may_differ_in_that_word():
    sn, an = [*NAMES[:6], "left_gripper"], [*NAMES[:6], "left_gripper_cmd"]
    eps = [_ep(i, np.c_[s, s[:, 0] > 0], np.c_[a, a[:, 0] > 0], sn, an) for i, (s, a) in enumerate(_reach())]
    assert not _findings(_ds(eps), "schema.name_order")
