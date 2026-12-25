"""A robot that ignores its command for the whole episode shows nothing, whatever the command does."""
import numpy as np
import pytest

from lampic.checks.stats import check_idle
from lampic.context import build_context
from lampic.live.supervisor import format_one_line
from lampic.schema import Dataset, Episode

FPS = 15.0
NAMES = ["joint_0", "joint_1", "joint_2", "gripper"]


def _take(i, n=90, hold=30):
    """An arm that waits, reaches and closes its gripper, two rows behind its command."""
    k = np.arange(n)
    u = np.column_stack([.6 * np.sin(np.clip(k - 8, 0, None) / 25 + j) + .1 * j for j in range(3)] + [(k > hold).astype(float)])
    x = np.vstack([u[:1], u[:1], u[:-2]])
    return x + np.random.default_rng(i).normal(0, 1e-5, x.shape), u


def _found(last, names=NAMES, good=_take):
    takes = [good(i) for i in range(8)] + [last]
    eps = [Episode(i, FPS, np.arange(len(x)) / FPS, np.arange(len(x)), {"observation.state": x, "action": u},
                   {"observation.state": names, "action": names}, []) for i, (x, u) in enumerate(takes)]
    ds = Dataset("mem", "mcap", "1", FPS, eps)
    return [(f.episode, f.code) for f in check_idle(ds, build_context(ds)) if f.severity != "info"], ds


def _stuck(n=60, far=.12, start=10):
    """The command walks away from the arm, which stays where it is."""
    x, u = np.tile([.2, .3, .4, 0.0], (n, 1)), np.tile([.2, .3, .4, 0.0], (n, 1))
    u[start:, 0] += np.linspace(0, far, n - start)
    return x + np.random.default_rng(9).normal(0, 1e-5, x.shape), u


IGNORED = (8, "idle.command_ignored")


@pytest.mark.parametrize(("n", "far", "start"), [(60, .12, 10), (90, .2, 40), (17, .04, 6), (300, .3, 5)])
def test_a_robot_that_ignores_its_command(n, far, start):
    # 17 rows: it was "still at the start, trim it", which left only the part in which the command was ignored
    assert _found(_stuck(n, far, start))[0] == [IGNORED]


def test_the_command_may_come_back_to_the_arm():
    x, u = _stuck(17, .04, 6)
    u[-2:] = u[0]
    assert _found((x, u))[0] == [IGNORED]


def test_what_it_says():
    ds = _found(_stuck())[1]
    f = next(f for f in check_idle(ds, build_context(ds)) if f.code == IGNORED[1])
    assert f.joint == "joint_0" and "told to go 0.12" in f.message and "Look at the video" in f.message and f.severity == "warn"
    assert format_one_line(f, FPS) == "robot never moved, but its command did"


def _late():
    x, u = _stuck(60, .3)
    x[40:, 0] += np.linspace(0, .05, 20)
    return x, u


def _only_the_gripper():
    x, u = _stuck()
    x[30:, 3] = u[30:, 3] = 1.0
    return x, u


def _only_the_gripper_is_told():
    # holds something from the first row to the last and squeezes a little more
    x, u = _stuck(far=0.0)
    u[20:, 3] = 1.0
    return x, u


def _one_wrong_row():
    x, u = _stuck(far=0.0)
    u[30, 0] += .3
    return x, u


def _no_reading():
    x, u = _stuck()
    x[:, 1] = np.nan
    return x, u


def _snaps_shut_in_one_row():
    # presses on something with the arm. A gripper that knows only open and closed never travels
    x, u = _stuck()
    x[30:, 3], u[30:, 3] = 1.0, 1.0
    return x, u


def _a_small_order_carried_out():
    x, u = _stuck(far=.02)
    x[:, 0] += u[:, 0] - .2
    return x, u


@pytest.mark.parametrize("take", [_snaps_shut_in_one_row, _a_small_order_carried_out, _late, _only_the_gripper, _only_the_gripper_is_told, _one_wrong_row, _no_reading])
def test_other_takes_are_left_to_the_other_rules(take):
    assert IGNORED not in _found(take())[0]


def test_steps_and_speeds_are_no_places():
    def good(i):
        x, u = _take(i)
        return x, np.diff(x, axis=0, append=x[-1:])
    x, u = _stuck()
    assert IGNORED not in _found((x, u * .1), good=good)[0]


def test_a_robot_that_drives_does_move():
    names = [*NAMES, "base_vx"]

    def drive(take, speed):
        x, u = take
        v = np.full((len(x), 1), speed)
        return np.hstack([x, 0 * v]), np.hstack([u, v])
    found = _found(drive(_stuck(), .3), names, good=lambda i: drive(_take(i), .3 * (i % 2)))[0]
    assert IGNORED not in found
