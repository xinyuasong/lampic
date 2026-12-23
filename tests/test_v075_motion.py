"""0.7.5: a robot that moves is not called still because of its joint names or its number of joints."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_v056 import _ds  # noqa: E402
from test_v056 import _ep as _paired  # noqa: E402

from lampic.checks import stats  # noqa: E402
from lampic.context import base_columns, build_context, is_rate  # noqa: E402
from lampic.engine import run_audit  # noqa: E402
from lampic.live.stream import StreamingMonitor  # noqa: E402

FPS = 30


def _ep(idx, state, action, snames, anames, fps=30.0):
    """An episode; one without a command when ACTION is None."""
    e = _paired(idx, state, state if action is None else action, snames, snames if action is None else anames, fps=fps)
    if action is None:
        del e.signals["action"], e.names["action"]
    return e


def _idle(eps):
    ds = _ds(eps)
    return {(f.code, f.episode) for f in stats.check_idle(ds, build_context(ds)) if f.code != "idle.share"}


def _moves(rng, n, width, amp=0.5):
    t = np.arange(n)[:, None] / FPS
    return amp * np.sin(2 * np.pi * rng.uniform(0.2, 0.6, width) * t + rng.uniform(0, 6.28, width))


def _noise(rng, n, width):
    return rng.normal(0, 2e-4, (n, width))


# --- names -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["robot_q_current.q_7", "robot_q_current.robot_q_current_7", "current_pose[3]", "qpos_current[0]",
                                  "currentPos.elbow", "current_joint_angles[2]", "elbow.pos", "q_3"])
def test_current_next_to_a_position_word_is_the_present_position(name):
    assert not is_rate(name)


@pytest.mark.parametrize("name", ["motor_current.elbow", "current.q_0", "joint_current[4]", "elbow.current", "present_current",
                                  "Current", "elbow.vel", "joint_torque[1]", "robot_q_current.vel_3", "current_pos_velocity",
                                  "q_axis_current", "motor_q_current_3"])
def test_amperes_and_other_rates_are_still_rates(name):
    assert is_rate(name)


def test_humanoid_that_walks_with_still_hands_moves():
    """The joints are under 'robot_q_current'; the hands (another part of the state) stay open."""
    rng = np.random.default_rng(0)
    names = [f"robot_q_current.q_{j}" for j in range(36)] + [f"hand_state.finger_{j}" for j in range(12)]
    eps = []
    for i in range(6):
        hands = np.zeros((300, 12))
        if i:
            hands[140:160] = 0.8
        eps.append(_ep(i, np.hstack([_moves(rng, 300, 36), hands]), None, names, []))
    assert _idle(eps) == set()
    # the same robot standing still is still caught
    eps[2] = _ep(2, np.hstack([_noise(rng, 300, 36), np.zeros((300, 12))]), None, names, [])
    assert _idle(eps) == {("idle.dead_episode", 2)}


# --- one joint out of many ---------------------------------------------------------------------------------

ARMS = [f"{s}_{j}.pos" for s in ("left", "right") for j in range(14)]


def _lift_take(rng, i, lift_first=True, other=ARMS, last="lift.pos", n=360, wait=150):
    """WAIT frames in which only the last joint moves (or nothing does), then the arms work."""
    arms = _noise(rng, n, len(other))
    arms[wait:] += _moves(rng, n - wait, len(other)) * np.minimum(np.arange(n - wait) / 15, 1)[:, None]
    lift = np.full(n, 0.2)
    if lift_first:
        lift[:wait] = np.linspace(0.8, 0.2, wait)
    x = np.column_stack([arms, lift])
    return _ep(i, x, np.vstack([x[1:], x[-1:]]), [*other, last], [*other, last], fps=FPS)


def test_lift_that_moves_alone_is_not_idle():
    rng = np.random.default_rng(1)
    eps = [_lift_take(rng, i, lift_first=i != 3) for i in range(6)]
    assert _idle(eps) == {("idle.leading", 3)}      # only the take where nothing moves at first


def test_a_take_where_only_the_lift_moves_is_a_demonstration():
    rng = np.random.default_rng(2)
    eps = [_lift_take(rng, i) for i in range(5)]
    x = np.column_stack([_noise(rng, 300, 28), 0.5 + 0.3 * np.sin(np.arange(300) / 40)])
    eps.append(_ep(5, x, x.copy(), eps[0].names["action"], eps[0].names["action"]))
    eps.append(_ep(6, np.column_stack([_noise(rng, 300, 28), np.full(300, 0.5)]), None, eps[0].names["action"], []))
    assert _idle(eps) == {("idle.dead_episode", 6)}


@pytest.mark.parametrize("frames", range(3, 10))
def test_reading_that_leaves_and_comes_back_is_not_motion(frames):
    """Leaving and returning are two short moves, also when one follows right after the other."""
    rng = np.random.default_rng(9)
    eps = [_lift_take(rng, i, lift_first=i != 2) for i in range(5)]
    x = eps[2].signals["observation.state"]
    x[50:50 + frames, 3] += 2 * np.percentile(np.abs(np.diff(x[150:, 3])), 95)
    assert _idle(eps) == {("idle.leading", 2)}


@pytest.mark.parametrize("where", ["state", "action"])
def test_noise_glitch_and_twitch_on_a_still_robot_stay_still(where):
    rng = np.random.default_rng(3)
    eps = [_lift_take(rng, i) for i in range(5)]
    n, names = 360, eps[0].names["action"]
    x = np.column_stack([_noise(rng, n, 28), np.full(n, 0.2)])
    y = x.copy()
    y[60, 4] += 0.4              # one bad reading
    y[200:, 7] += 0.05           # a bump that stays
    eps.append(_ep(5, y if where == "state" else x, y if where == "action" else x, names, names))
    assert _idle(eps) == {("idle.dead_episode", 5)}


def test_joint_that_only_ever_flickers_does_not_count_as_moving():
    """A locked head reads one of two neighbouring values all the time: its typical step is that flicker."""
    rng = np.random.default_rng(4)
    eps = []
    for i in range(6):
        e = _lift_take(rng, i, lift_first=False)
        e.signals["observation.state"][:, -1] = 0.2 + 1e-4 * (rng.random(360) < 0.5)
        eps.append(e)
    assert _idle(eps) == {("idle.leading", i) for i in range(6)}


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("deadband", [0.02, 0.05, 0.15])
def test_arms_of_up_to_six_joints_get_the_same_answer_as_before(seed, deadband, monkeypatch):
    """One joint of six at 6 x the deadband of its step already lifts the mean to the deadband."""
    rng = np.random.default_rng(seed)
    width, names = int(rng.integers(2, 7)), "abcdef"
    names = [f"{c}.pos" for c in names[:width]]
    eps = []
    for i in range(5):
        x = np.cumsum(rng.normal(0, 0.01, (240, width)) * (rng.random((240, 1)) < 0.6) * (rng.random((1, width)) < 0.6), axis=0)
        x[: int(rng.integers(0, 120))] = x[0]
        eps.append(_ep(i, x, None, names, []))
    ds = _ds(eps)
    ctx = build_context(ds)
    new = [f.to_json() for f in stats.check_idle(ds, ctx, deadband)]
    monkeypatch.setattr(stats, "lone_motion", lambda ep, *_: np.zeros(ep.length, dtype=bool))
    assert new == [f.to_json() for f in stats.check_idle(ds, ctx, deadband)]


def test_joint_with_no_reading_at_all_does_not_stop_the_check():
    rng = np.random.default_rng(5)
    eps = [_lift_take(rng, i) for i in range(4)]
    for e in eps:
        e.signals["observation.state"][:, 2] = np.nan
    assert _idle(eps) == set()


# --- a base that drives ------------------------------------------------------------------------------------

def test_twist_names_are_a_base_command():
    assert base_columns(["a.pos", "linear_x", "angular_z", "base.linear.y", "linear_xyz", "nonlinear_x"]) == [1, 2, 3]


def test_twist_that_moves_an_arm_is_not_a_base_command():
    """With six parts it steers a tool in space; taking it for a base would blank the camera lag check."""
    assert base_columns(["linear_x", "linear_y", "linear_z", "angular_x", "angular_y", "angular_z", "gripper"]) == []
    assert base_columns(["left_arm.linear.x", "ee_twist_linear_x"]) == []


def test_constant_drive_is_not_waiting():
    rng = np.random.default_rng(6)
    eps = [_lift_take(rng, i, lift_first=False, last="linear_x") for i in range(5)]
    for i, e in enumerate(eps):
        for f in ("observation.state", "action"):
            e.signals[f][:, -1] = 0.0
            if i < 4:
                e.signals[f][3:160, -1] = 0.3
    assert _idle(eps) == {("idle.leading", 4)}


# --- while recording ---------------------------------------------------------------------------------------

def _live(state, names=None):
    mon = StreamingMonitor(fps=FPS, joint_names=names or [f"j{i}.pos" for i in range(state.shape[1])])
    for i, s in enumerate(state):
        mon.push_frame(t=i / FPS, state=s)
    return [f for f in mon.findings if f.code == "idle.live_stretch"]


def test_live_lift_that_moves_alone_is_not_idle():
    rng = np.random.default_rng(7)
    arms = np.vstack([_moves(rng, 150, 20), np.zeros((210, 20))])
    arms[150:] = arms[149]
    lift = np.concatenate([np.full(150, 0.2), 0.2 + np.arange(210) * 0.01])
    assert _live(np.column_stack([arms, lift])) == []
    assert len(_live(np.column_stack([arms, np.full(360, 0.2)]))) == 1


def _stopped(rng, n=360, width=20):
    x = np.vstack([_moves(rng, 150, width), np.zeros((n - 150, width))])
    x[150:] = x[149]
    return x


def test_live_twitch_does_not_restart_the_idle_clock():
    x = _stopped(np.random.default_rng(10), width=28)
    step = np.percentile(np.abs(np.diff(x[:150, 0])), 95)
    for k in range(160, 360, 45):
        x[k:, 0] += step
        x[k + 1:, 0] += step
    assert len(_live(x)) == 1


def test_live_effort_that_creeps_is_not_motion():
    x = _stopped(np.random.default_rng(11))
    effort = np.concatenate([np.zeros(150), np.arange(210) * 0.02])
    names = [f"j{i}.pos" for i in range(20)]
    assert len(_live(np.column_stack([x, effort]), [*names, "j0.effort"])) == 1
    assert _live(np.column_stack([x, effort]), [*names, "lift.pos"]) == []


def test_whole_audit_passes_the_two_robots():
    rng = np.random.default_rng(8)
    res = run_audit(_ds([_lift_take(rng, i) for i in range(6)]), video=False)
    assert res.quarantined == [] and not [f for f in res.findings if f.check == "idle" and f.severity != "info"]
