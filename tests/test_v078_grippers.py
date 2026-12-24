"""Gripper errors only with proof. Each harmless recording here is the shape of one from a public dataset that 0.7.7 held,
and each has a partner with the real fault, which still has to be held."""
import numpy as np
import pytest
from test_v075_false_alarms import _ds, _ep

from lampic.checks.gripper import check_gripper
from lampic.context import build_context

FPS = 30
NAMES = ["shoulder.pos", "elbow.pos", "gripper.pos"]
STEP = 0.0117                                  # one step of the encoder


def _grasps(n=12, blocked=0.35, unit=lambda u: u, lo=0.0, hi=1.0):
    """N episodes of three grasps. The jaws stop at BLOCKED of their travel while the command goes on to closed (0). The
    first grasp of each episode closes on nothing.
    UNIT turns the command into the units it is saved in."""
    eps = []
    for i in range(n):
        rng = np.random.default_rng(i)
        t = np.arange(300) / FPS
        arm = np.c_[np.sin(t + i), np.cos(0.7 * t + i)]
        u = np.clip(0.5 + 1.5 * np.sin(2 * np.pi * t / 3.17 + rng.uniform(0, 1)), 0, 1)
        x = np.maximum(np.r_[np.full(3, u[0]), u[:-3]], np.where(t < 3.17, 0, blocked))
        x = np.round((lo + (hi - lo) * x) / STEP) * STEP
        s = np.c_[np.r_[arm[:1], arm[:-1]] + 1e-4 * rng.normal(size=arm.shape), x]
        eps.append(_ep(i, s, np.c_[arm, unit(u)], NAMES, NAMES))
    return _ds(eps)


def _errors(ds):
    return [(f.episode, f.code) for f in check_gripper(ds, build_context(ds)) if f.severity == "error"]


def _flip(ds, i, state=1.0, action=1.0):
    """Episode I has open and closed the wrong way round, in the reading and in the command. STATE and ACTION are the sum
    of the two ends of each."""
    for k, ends in (("observation.state", state), ("action", action)):
        ds.episodes[i].signals[k][:, 2] = ends - ds.episodes[i].signals[k][:, 2]
    return ds


def _set(ds, i, state=None, action=None):
    e = ds.episodes[i]
    if state is not None:
        e.signals["observation.state"][:, 2] = state
    if action is not None:
        e.signals["action"][:, 2] = action
    return ds


# ---- which way it closes

def test_one_flipped_episode_is_held():
    assert _errors(_grasps()) == []
    assert _errors(_flip(_grasps(), 4)) == [(4, "gripper.polarity_flip")]


def test_a_flip_is_held_when_the_command_says_only_open_or_closed():
    def open_or_closed(u):
        return np.where(u > 0.5, 1.0, -1.0)
    assert _errors(_grasps(unit=open_or_closed, hi=0.96)) == []
    assert _errors(_flip(_grasps(unit=open_or_closed, hi=0.96), 4, 0.96, 0)) == [(4, "gripper.polarity_flip")]


def _slow_to_open(ds, i):
    """Episode I holds one thing after another, so its jaws are never seen closed, and they start to open 7 frames after
    the order. Those frames are the only ones in which the command and the reading of this episode alone disagree."""
    n = ds.episodes[i].length
    x = np.full(n, 0.96)
    u = np.full(n, 1.0)
    for a in (20, 110, 200):
        u[a:a + 50] = -1
        x[a:a + 8] = np.linspace(0.96, 0.4, 8)
        x[a + 8:a + 57] = 0.4
        x[a + 57:a + 65] = np.linspace(0.4, 0.96, 8)
    return _set(ds, i, state=x, action=u)


def test_jaws_that_never_close_on_nothing_are_not_flipped():
    def build():
        return _slow_to_open(_grasps(unit=lambda u: np.where(u > 0.5, 1.0, -1.0), hi=0.96), 4)
    assert _errors(build()) == []
    assert _errors(_flip(build(), 4, 0.96, 0)) == [(4, "gripper.polarity_flip")]


def test_no_direction_is_read_from_a_command_on_a_scale_of_its_own():
    """The command takes every position, from 0 to 900, and the reading goes from 0 to 1. Half of the command is not half open."""
    ds = _flip(_grasps(unit=lambda u: 900 * u ** 3), 4, action=900)
    found = [f for f in check_gripper(ds, build_context(ds)) if f.code == "gripper.polarity_flip"]
    assert found == []
    (f,) = [f for f in check_gripper(ds, build_context(ds)) if f.code == "gripper.unknown"]
    assert "different ranges" in f.message


def test_a_command_on_a_scale_of_its_own_is_read_when_the_jaws_follow_it_on_one_line():
    """The same, and half of the command is half open."""
    assert _errors(_grasps(unit=lambda u: 900 * u)) == []
    assert _errors(_flip(_grasps(unit=lambda u: 900 * u), 4, action=900)) == [(4, "gripper.polarity_flip")]


def test_a_command_that_only_trembles_says_nothing_about_direction():
    """Episode 5 leaves the jaws half open, and they are pushed once. Its command moves by a thousandth of its range."""
    ds = _grasps(unit=lambda u: np.where(u > 0.5, 1.0, -1.0))
    n = ds.episodes[5].length
    rest, command = np.full(n, 0.5), np.full(n, 1.0)
    rest[100:140] += 0.4 * np.sin(np.linspace(0, 2 * np.pi, 40))
    command[::50] -= 0.002
    _set(ds, 5, state=rest, action=command)
    assert [f for f in check_gripper(ds, build_context(ds)) if f.code == "gripper.polarity_flip"] == []


def _same_object(stops, takes=12, sticks=0, n=8, unit=lambda x: x):
    """N episodes with one grasp each. 1 is open, and the jaws stop on the object at STOPS (one place, or one per episode),
    so nobody sees them closed. The command TAKES that many frames to open or close, and the jaws follow after 2 more, or STICKS more."""
    eps = []
    for i, stop in zip(range(n), np.resize(stops, n), strict=True):
        rng = np.random.default_rng(i)
        t = np.arange(210) / FPS
        arm = np.c_[np.sin(t + i), np.cos(0.7 * t + i)]
        a, u, x, at = int(rng.integers(45, 70)), np.ones(210), np.empty(210), 1.0
        u[a:a + 62] = 0
        if takes > 1:
            u[a:a + takes], u[a + 62:a + 62 + takes] = np.linspace(1, 0, takes), np.linspace(0, 1, takes)
        for k, to in enumerate(np.r_[np.full(2 + sticks, u[0]), u[:210 - 2 - sticks]]):
            at = x[k] = max(at + np.clip(to - at, -0.1, 0.1), stop)
        x = unit(x + rng.normal(0, 0.002, 210))
        s = np.c_[np.r_[arm[:1], arm[:-1]] + 1e-4 * rng.normal(size=arm.shape), x]
        eps.append(_ep(i, s, np.c_[arm, u], NAMES, NAMES))
    return _ds(eps)


def _direction(ds, target=None):
    """What is said of the way it closes: open or closed (for bigger values), or None. And the errors."""
    found = check_gripper(ds, build_context(ds), target=target)
    said = [f.message.split("bigger value = more ")[1].split()[0] for f in found if f.code == "gripper.convention"]
    return (said or [None])[0], [f.code for f in found if f.severity == "error"]


@pytest.mark.parametrize("unit", [lambda x: x, lambda x: 0.08 * x, lambda x: 100 * x], ids=["same", "metres", "percent"])
@pytest.mark.parametrize("takes, sticks", [(1, 0), (1, 6), (12, 0), (30, 0)])
@pytest.mark.parametrize("stop", [0.55, 0.6, 0.8])
def test_the_same_wide_object_every_time_does_not_turn_the_direction_round(stop, takes, sticks, unit):
    """The only frames in which the jaws stand still away from their command are those before they start to open."""
    said, errors = _direction(_same_object(stop, takes, sticks, unit=unit), "openvla")
    assert said in (None, "open")
    assert errors == []


@pytest.mark.parametrize("turned", [False, True])
@pytest.mark.parametrize("stop", [35, 38, 40, 42, 45])
def test_a_rest_half_way_is_no_squeeze(stop, turned):
    """The gripper runs from 12 to 54 and the object stops it at STOP. Before each grasp the jaws wait at 46, right where
    the command wants them. Stretched onto the travel that was seen, that command lies elsewhere."""
    eps = []
    for i in range(8):
        rng = np.random.default_rng(i)
        t = np.arange(210) / FPS
        arm = np.c_[np.sin(t + i), np.cos(0.7 * t + i)]
        a = int(rng.integers(10, 30))
        u = np.interp(np.arange(210), [a, a + 10, a + 50, a + 65, a + 115, a + 130], [54, 46, 46, 12, 12, 54])
        x = np.maximum(np.r_[np.full(2, u[0]), u[:-2]], stop) + rng.normal(0, 0.05, 210)
        s = np.c_[np.r_[arm[:1], arm[:-1]] + 1e-4 * rng.normal(size=arm.shape), x]
        eps.append(_ep(i, s, np.c_[arm, u], NAMES, NAMES))
    ds = _ds(eps)
    if turned:
        for i in range(8):
            _flip(ds, i, 66, 66)
    said, errors = _direction(ds, None if turned else "openvla")
    assert said in (None, "closed" if turned else "open")
    assert errors == []


@pytest.mark.parametrize("unit", [lambda x: x, lambda x: 0.08 * x], ids=["same", "metres"])
def test_objects_of_several_widths_show_the_direction(unit):
    ds = _same_object([0.55, 0.65, 0.75, 0.85], takes=1, unit=unit)
    assert _direction(ds) == ("open", [])
    for i in range(8):
        _flip(ds, i, unit(1.0))
    assert _direction(ds) == ("closed", [])


# ---- which scale it is on

def test_jaws_that_stay_open_are_not_on_another_scale():
    """Most episodes start open, close at once and stay nearly shut. One never closes."""
    def build():
        ds = _grasps()
        for i, e in enumerate(ds.episodes):
            u = 0.02 + 0.01 * np.sin(np.arange(e.length) / 9)
            u[:2] = 1
            _set(ds, i, state=u, action=u)
        return ds
    ds = build()
    _set(ds, 0, state=np.full(ds.episodes[0].length, 1.0), action=np.full(ds.episodes[0].length, 1.0))
    assert (0, "gripper.scale_mixed") not in _errors(ds)
    ds = build()
    _set(ds, 0, state=np.full(ds.episodes[0].length, 100.0), action=np.full(ds.episodes[0].length, 100.0))
    assert (0, "gripper.scale_mixed") in _errors(ds)


def test_an_unused_gripper_that_reads_what_the_others_read_is_on_their_scale():
    """Episode 7 rests nearly closed, on three steps of the encoder, while its command trembles by 2%."""
    ds = _grasps(blocked=0.0)
    n = ds.episodes[7].length
    rng = np.random.default_rng(1)
    _set(ds, 7, state=STEP * rng.choice([5, 6, 7], n), action=0.07 + rng.uniform(0, 0.02, n))
    assert _errors(ds) == []


def test_readings_rounded_to_two_digits_meet_on_every_scale():
    """Eleven episodes run from 0 to 100 and one from 0 to 1, all rounded to 0.01, so that one reads 0.37 and so do others."""
    ds = _grasps(blocked=0.0)
    for e in ds.episodes:
        for k in ("observation.state", "action"):
            x = e.signals[k][:, 2]
            slow = np.linspace(0, 1, 100)            # the others pass slowly through 0 to 1
            x[:] = np.round(x, 2) if e.index == 7 else np.round(np.r_[slow, 100 * x[100:]], 2)
    assert _errors(ds) == [(7, "gripper.scale_mixed")]


@pytest.mark.parametrize("scale", [0.01, 1 / 57.3, 57.3, 100])
def test_a_used_gripper_on_another_scale_is_held(scale):
    ds = _grasps()
    for k in ("observation.state", "action"):
        ds.episodes[3].signals[k][:, 2] *= scale
    assert _errors(ds) == [(3, "gripper.scale_mixed")]


@pytest.mark.parametrize("episodes, wrong", [(10, 1), (10, 3), (10, 4), (20, 7), (20, 9)])
@pytest.mark.parametrize("scale", [100, 57.3, 0.01])
def test_episodes_on_another_scale_do_not_excuse_each_other(episodes, wrong, scale):
    """Two sets were merged, and one of them logs the gripper from 0 to 100 instead of 0 to 1."""
    ds = _grasps(n=episodes)
    for e in ds.episodes[:wrong]:
        for k in ("observation.state", "action"):
            e.signals[k][:, 2] *= scale
    assert _errors(ds) == [(i, "gripper.scale_mixed") for i in range(wrong)]


@pytest.mark.parametrize("wrong", [1, 3, 4])
def test_the_same_few_readings_on_another_scale_excuse_nothing(wrong):
    """Jaws that only ever stand in three places read the same three numbers in every episode of their set."""
    ds = _grasps(n=10)
    for e in ds.episodes:
        x = np.select([np.arange(e.length) % 90 < 30, np.arange(e.length) % 90 < 60], [0.913, 0.421], 0.037)
        _set(ds, e.index, state=x * (1 if e.index < wrong else 100), action=x * (1 if e.index < wrong else 100))
    assert _errors(ds) == [(i, "gripper.scale_mixed") for i in range(wrong)]


@pytest.mark.parametrize("name, severity", [("gripper.pos", "error"), ("motor_6", "warn")])
def test_small_numbers_on_a_joint_that_only_acts_like_a_gripper_are_a_warning(name, severity):
    """It snaps between two places, as a gripper does. A flag that is off for a whole episode looks the same."""
    ds = _grasps()
    for e in ds.episodes:
        u = e.signals["action"][:, 2]
        e.signals["observation.state"][:, 2] = np.where(u > 0.5, 1 - 0.02 * u, 0.05 * u)
        for k in ("observation.state", "action"):
            e.names[k] = ["shoulder.pos", "elbow.pos", name]
            e.signals[k][:, 2] *= 1 if e.index != 3 else 0.01
    found = [f for f in check_gripper(ds, build_context(ds)) if f.code == "gripper.scale_mixed"]
    assert [(f.episode, f.severity) for f in found] == [(3, severity)]
