"""False alarms on good recordings, each beside the real fault that looks like it. Small made-up copies of what public
datasets hold."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_v056 import (
    _ds,  # noqa: E402
    _ep,  # noqa: E402
)

from lampic.checks import integrity  # noqa: E402
from lampic.context import build_context  # noqa: E402
from lampic.engine import run_audit  # noqa: E402
from lampic.schema import VideoFeatures  # noqa: E402

FPS = 30.0
NAMES = [f"joint_{i}" for i in range(6)]


def _found(ds, code, **kw):
    return [f for f in run_audit(ds, video=False, **kw).findings if f.code == code]


def _arm(seed, n=300, width=6):
    """(reading, command) of joints that follow their commands two frames late, with a little noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / FPS
    a = 0.5 * np.sin(2 * np.pi * rng.uniform(0.15, 0.3, width) * t[:, None] + rng.uniform(0, 6, width))
    return np.r_[a[:2], a[:-2]] + rng.normal(0, 1e-4, a.shape), a


# --- a slow drift is not standing still ---------------------------------------------------------------------------

def _ending(creep_s, still_s, how_far=0.12):
    """Eight episodes. The last one ends with a slow creep of one joint, and then with nothing at all."""
    eps = []
    for i in range(8):
        s, a = _arm(i)
        if i == 7:
            k, r = int(creep_s * FPS), int(still_s * FPS)
            tail = np.zeros((k + r, 6))
            tail[:, 1] = np.r_[np.linspace(0, how_far, k), np.full(r, how_far)]
            a = np.r_[a, a[-1] + tail]
            s = np.r_[s, a[-len(tail):] + np.random.default_rng(9).normal(0, 1e-4, tail.shape)]
        eps.append(_ep(i, s, a, NAMES, NAMES))
    return _ds(eps)


def test_an_arm_that_creeps_to_its_end_is_not_still():
    assert not _found(_ending(3, 0), "idle.trailing")


@pytest.mark.parametrize("creep", [0, 3])
def test_only_the_part_in_which_nothing_moves_is_reported(creep):
    (f,) = _found(_ending(creep, 3), "idle.trailing")
    assert f.episode == 7 and 2.8 <= f.value <= 3.6, f.message


def test_an_arm_that_sags_under_a_command_at_rest_is_waiting():
    ds = _ending(0, 4)
    s = ds.episodes[7].signals["observation.state"]
    s[-120:, 1] -= np.linspace(0, 0.1, 120)
    (f,) = _found(ds, "idle.trailing")
    assert f.value > 3.5


# --- a robot that waits and then does its task --------------------------------------------------------------------

def _waiting(last):
    """Six episodes that wait 20 s for something and then reach out for 1.5 s. LAST: how far the last one reaches."""
    eps = []
    for i in range(6):
        far = 0.8 if i < 5 else last
        a = np.zeros((645, 6)) + 0.3
        a[600:] += far * np.sin(np.linspace(0, np.pi / 2, 45))[:, None]
        eps.append(_ep(i, a + np.random.default_rng(i).normal(0, 1e-5, a.shape), a, NAMES, NAMES))
    return _ds(eps)


def test_a_short_task_after_a_long_wait_is_a_demonstration():
    ds = _waiting(0.6)
    assert not _found(ds, "idle.dead_episode")
    assert 5 in [f.episode for f in _found(ds, "idle.mostly_still")]


def test_a_reading_that_jumps_is_no_demonstration():
    """The last robot shakes a little for a second, and then its reading is moved by a new zero point."""
    ds = _waiting(0.0)
    x = ds.episodes[5].signals["observation.state"]
    x[100:140] += 0.03 * np.sin(np.arange(40) * 0.8)[:, None]
    x[300:] += 0.8
    assert [f.episode for f in _found(ds, "idle.dead_episode")] == [5]


def test_a_robot_that_only_twitches_has_shown_nothing():
    assert [f.episode for f in _found(_waiting(0.1), "idle.dead_episode")] == [5]


# --- one arm of two is parked -------------------------------------------------------------------------------------

SIDES = [f"{s}_{j}" for s in ("left", "right") for j in ("a", "b", "c", "d")]


def _two_arms(noise=0.0, left_command=False):
    """The left arm reads the same numbers in every episode. The right arm rests for 2 s and then works. NOISE: of the
    right arm's sensors, zero in a simulator."""
    eps = []
    for i in range(6):
        s = np.zeros((240, 8)) + [0.1, 1.3, -0.5, 1.2, 0, 0, 0, 0]
        s[60:, 4:] = 0.5 * np.sin(np.linspace(0, 6, 180) + i)[:, None] - 0.5 * np.sin(i)
        a = s.copy()
        s[:, 4:] += np.random.default_rng(i).normal(0, noise, (240, 4)) if noise else 0
        if left_command:
            a[60:, :4] += 0.4 * np.sin(np.linspace(0, 6, 180))[:, None]
        eps.append(_ep(i, s, a, SIDES, SIDES))
    return _ds(eps)


def test_an_arm_that_nobody_moves_in_a_simulator_is_parked():
    ds = _two_arms()
    assert not _found(ds, "integrity.arm_frozen")
    (note,) = _found(ds, "integrity.arm_parked")
    assert note.severity == "info" and note.episode is None and "6 episodes" in note.message


@pytest.mark.parametrize("fault", [{"left_command": True}, {"noise": 1e-3}])
def test_an_arm_that_was_told_to_move_or_should_flicker_is_not(fault):
    ds = _two_arms(**fault)
    assert [f.episode for f in _found(ds, "integrity.arm_frozen")] == list(range(6))
    assert not _found(ds, "integrity.arm_parked")


def test_every_joint_of_the_parked_arm_needs_a_command_at_rest():
    ds = _two_arms()
    for e in ds.episodes:
        e.signals["action"][60:, 3] += np.linspace(0, 1, 180)
        e.names["action"] = [*SIDES[:3], "wrist", *SIDES[4:]]
    assert [f.episode for f in _found(ds, "integrity.arm_frozen")] == list(range(6))


@pytest.mark.parametrize("fault", ["elsewhere", "stutter"])
def test_a_parked_arm_is_where_its_command_says_and_the_recorder_runs(fault):
    ds = _two_arms(noise=1e-3 if fault == "stutter" else 0.0)
    for e in ds.episodes:
        if fault == "elsewhere":
            e.signals["action"][:, :4] = 0.0                            # told to go to 0, and it stands at 1.3
        else:
            s = e.signals["observation.state"]
            s[120:160] = s[120]                                         # the same row for 1.3 s, under a moving command
    assert [f.episode for f in _found(ds, "integrity.arm_frozen")] == list(range(6))


def test_one_recording_that_rests_says_nothing_about_the_others():
    ds = _two_arms(noise=1e-3)
    quiet = _two_arms().episodes[2]
    ds.episodes[2] = quiet
    assert [f.episode for f in _found(ds, "integrity.arm_frozen")] == [0, 1, 3, 4, 5]


def test_a_wrist_camera_that_moves_still_holds_the_episode():
    ds, z = _two_arms(), np.zeros(3)
    cam = VideoFeatures(camera="left_wrist", kind="mp4", t=z, luma=z, luma_std=z, diff=z, flow=z, expected=3, changing=0.97)
    out = integrity.check_frozen_arm(ds, build_context(ds), {2: [cam]})
    assert [f.episode for f in out if f.severity == "error"] == [2]


# --- quaternions named w, wx, wy, wz ------------------------------------------------------------------------------

POSE = [f"r_{c}" for c in ("x", "y", "z", "w", "wx", "wy", "wz", "g")]


def _poses(flip=None, invert=None, size=1.0):
    """A hand's place, its rotation and its gripper. FLIP: (episode, first row, last row) in which the reading has the
    other sign. INVERT: an episode whose command for r_y runs backwards."""
    eps = []
    for i in range(8):
        p, c = _arm(i, width=4)
        ang = 1.4 + c[:, 3]
        q = np.c_[np.cos(ang / 2), 0.6 * np.sin(ang / 2), 0.8 * np.sin(ang / 2), 0 * ang] * size
        s, a = np.c_[p[:, :3], q, p[:, 3]], np.c_[c[:, :3], q, c[:, 3]]
        if flip and flip[0] == i:
            s[flip[1]: flip[2], 3:7] *= -1
        if invert == i:
            a[:, 1] *= -1
        eps.append(_ep(i, s, a, POSE, POSE))
    return _ds(eps)


def test_a_place_and_a_rotation_named_alike_are_told_apart():
    assert not _found(_poses(), "schema.not_quaternion")


def test_names_of_a_quaternion_over_other_numbers_are_still_found():
    assert {f.severity for f in _found(_poses(size=2.0), "schema.not_quaternion")} == {"warn"}


def test_a_rotation_that_changes_its_sign_is_said_to_do_that():
    ds = _poses(flip=(3, 100, 170), invert=5)
    assert [(f.episode, f.value) for f in _found(ds, "spikes.quat_sign_flip")] == [(3, 2.0)]
    # the same numbers used to be called a command that runs backwards. One that really does is found
    assert {f.episode for f in _found(ds, "sign.inverted")} == {5}


@pytest.mark.parametrize("rows", [1, 10])
def test_the_other_sign_at_the_start_does_not_turn_the_rest_over(rows):
    ds = _poses(flip=(3, 0, rows))
    assert [f.episode for f in _found(ds, "spikes.quat_sign_flip")] == [3]
    assert not _found(ds, "sign.inverted")


def test_a_hand_of_zeros_is_no_other_layout():
    ds = _poses()
    for e in ds.episodes:
        for k in ("observation.state", "action"):
            e.signals[k] = np.c_[e.signals[k], np.zeros((e.length, 4))]
            e.names[k] = [*POSE, "left_w", "left_wx", "left_wy", "left_wz"]
    assert not _found(ds, "schema.not_quaternion")


def test_a_command_that_turns_the_other_way_is_not_a_change_of_sign():
    """The command is the inverse rotation. Its numbers are those of the reading with three signs changed, not four."""
    names, eps = ["hand_w", "hand_wx", "hand_wy", "hand_wz"], []
    for i in range(6):
        t = np.linspace(0, 2 * np.pi, 300) + i
        s = np.c_[np.full(300, 0.2), 0.96 ** 0.5 * np.cos(t), 0.96 ** 0.5 * np.sin(t), np.zeros(300)]
        eps.append(_ep(i, s, s * [1, -1, -1, -1], names, names))
    assert {f.joint for f in _found(_ds(eps), "sign.dataset_inverted")} == {"hand_wx", "hand_wy"}


# --- what a jump is called ----------------------------------------------------------------------------------------

def _jump(where, names=NAMES):
    """Episode 4 of 8 gets a jump at row 150: in one command, one reading, all of both, or one angle that wraps."""
    eps = []
    for i in range(8):
        s, a = _arm(i, width=len(names))
        if i == 4:
            step = {"wrap": 2 * np.pi}.get(where, 1.5)
            if where in ("command", "cut", "both"):
                a[150:, slice(None) if where == "cut" else slice(2, 3)] += step
            if where in ("reading", "cut", "wrap", "both"):
                s[150:, slice(2, 3) if where != "cut" else slice(None)] += step
        eps.append(_ep(i, s, a, names, names))
    return {f.message for f in _found(_ds(eps), "spikes.step") if f.episode == 4}


@pytest.mark.parametrize("where, words", [("command", "the command jumps, not the robot"), ("reading", "jumps on its own"),
                                          ("cut", "the recording skips"), ("both", "jump together"),
                                          ("wrap", "wrapping around a full turn")])
def test_a_jump_is_called_what_it_is(where, words):
    said = _jump(where)
    assert said and all(words in m for m in said), said
    assert not any("teleport" in m for m in said)


def _stick(rows=None, names=NAMES):
    """A walking robot. Its forward speed comes from a stick that is let go in every episode. ROWS: (first, last, value) of
    the command in episode 4."""
    eps = []
    for i in range(8):
        s, a = _arm(i)
        v = np.zeros(300)
        v[80:200] = 0.05 + 0.002 * np.minimum(np.arange(120), 60)
        if i == 4 and rows:
            v[rows[0]: rows[1]] = rows[2]
        eps.append(_ep(i, s, np.c_[a, v], names, [*names, "kNavVx.cmd"]))
    return {(f.code, f.episode) for f in run_audit(_ds(eps), video=False).findings if f.check == "spikes" and f.episode is not None}


def test_a_stick_that_is_let_go_is_no_jump():
    assert _stick() == set()


@pytest.mark.parametrize("rows, code", [((150, 152, 0.0), "spikes.zero_dropout"), ((150, 200, 0.3), "spikes.step"),
                                        ((150, 165, 0.0), "spikes.step")])
def test_a_speed_that_drops_out_or_jumps_while_it_drives_is(rows, code):
    assert _stick(rows) == {(code, 4)}


def test_a_rotation_vector_that_turns_over_did_not_move():
    names = ["tcp_x", "tcp_y", "tcp_z", "tcp_rx", "tcp_ry", "tcp_rz"]
    eps = []
    for i in range(8):
        s, a = _arm(i)
        axis = np.array([0.3, 0.72, -0.62]) / np.linalg.norm([0.3, 0.72, -0.62])
        turn = 2.6 + 0.4 * np.sin(np.linspace(0, 3, 300))
        s[:, 3:] = turn[:, None] * axis
        if i == 4:
            s[150:, 3:] -= 2 * np.pi * axis
        eps.append(_ep(i, s, a, names, names))
    said = [f.message for f in _found(_ds(eps), "spikes.step") if f.episode == 4]
    assert said and all("the same rotation written the other way round" in m for m in said), said


def test_two_rotations_a_full_turn_apart_in_numbers_can_differ():
    from lampic.checks.kinematics import _turned_over
    axis = np.array([0.6, 0.8, 0.0])
    assert _turned_over(3.0 * axis, (3.0 - 2 * np.pi) * axis)
    assert not _turned_over(np.array([1.0, 0, 0]), np.array([1.0, 2 ** 0.5 * np.pi, 2 ** 0.5 * np.pi]))
    assert not _turned_over(3.0 * axis, (3.25 - 2 * np.pi) * axis)


# --- columns without numbers --------------------------------------------------------------------------------------

def _with_nan(name, episodes, rows=slice(0, 2), channels=slice(None), width=2):
    eps = []
    for i in range(6):
        s, a = _arm(i)
        x = np.random.default_rng(i).normal(0, 1, (len(s), width))
        if i in episodes:
            x[rows, channels] = np.nan
        eps.append(_ep(i, s, a, NAMES, NAMES, extra={name: (x, [f"{name}[{c}]" for c in range(width)])}))
    return _ds(eps)


def test_a_score_that_starts_late_in_every_episode_is_said_once():
    (f,) = _found(_with_nan("safety.margin", range(6)), "integrity.nan_inf")
    assert f.episode is None and f.severity == "warn" and "NaN in every episode" in f.message


def test_another_hole_in_that_score_is_still_named():
    ds = _with_nan("safety.margin", range(6), slice(0, 2), slice(0, 1))
    ds.episodes[2].signals["safety.margin"][50:70, 1] = np.inf
    once, own = sorted(_found(ds, "integrity.nan_inf"), key=lambda f: f.episode is not None)
    assert once.episode is None and "safety.margin[1]" not in once.message
    assert (own.episode, own.frames, own.joint) == (2, (50, 69), "safety.margin[1]")


def test_a_score_missing_in_some_episodes_names_them():
    assert [f.episode for f in _found(_with_nan("safety.margin", [2, 4]), "integrity.nan_inf")] == [2, 4]


def test_an_episode_that_lacks_far_more_of_that_score_is_named_too():
    ds = _with_nan("safety.margin", range(6))
    ds.episodes[4].signals["safety.margin"][100:200] = np.nan
    assert [f.episode for f in _found(ds, "integrity.nan_inf")] == [None, 4]


def test_channels_that_never_hold_a_number_are_said_once():
    ds = _with_nan("observation.second_person", range(6), slice(None), slice(3, 9), 9)
    ds.episodes[1].signals["observation.second_person"][50, 0] = np.nan       # and this one has a hole of its own
    found = _found(ds, "integrity.nan_inf")
    assert sorted(f.episode for f in found if f.severity == "error") == [1]
    (once,) = [f for f in found if f.episode is None]
    assert once.severity == "warn" and "observation.second_person: 6 of 9 channels" in once.message
    assert "No episode is held for it" in once.message


@pytest.mark.parametrize("name", ["observation.state", "action"])
def test_a_joint_that_never_holds_a_number_holds_every_episode(name):
    ds = _with_nan("observation.gaze", [])
    for e in ds.episodes:
        e.signals[name] = e.signals[name].copy()
        e.signals[name][:, 1] = np.nan
    found = _found(ds, "integrity.nan_inf")
    assert sorted(f.episode for f in found if f.severity == "error") == list(range(6))


def test_nan_rows_that_a_model_reads_are_named_per_episode():
    found = _found(_with_nan("observation.gaze", range(6)), "integrity.nan_inf")
    assert [(f.episode, f.severity, f.frames) for f in found] == [(i, "error", (0, 1)) for i in range(6)]


def test_stats_of_a_table_without_numbers_are_said_once():
    ds = _with_nan("observation.second_person", range(6), slice(None), slice(3, 9), 9)
    bad = np.r_[np.zeros(3), np.full(6, np.nan)]
    ds.stats = {"observation.second_person": {"mean": bad, "std": np.where(np.isnan(bad), bad, 1.0)}}
    (f,) = _found(ds, "flat.nonfinite_stats")
    assert f.severity == "error" and "6 of its channels" in f.message and "mean, std of channel 3-8" in f.message


# --- fingers ------------------------------------------------------------------------------------------------------

def _finger(unused=None, scale=None, asked=False):
    """A hand's middle finger, 0.002 open and 0.93 closed. UNUSED: an episode in which it stays open and its command
    creeps from 0.0021 to 0. SCALE: a factor for another episode. ASKED: the command of the
    unused finger closes it all the same."""
    names = [*NAMES[:5], "middle_finger"]
    eps = []
    for i in range(10):
        s, a = _arm(i)
        t = np.arange(300) / FPS
        cmd = np.interp(t, [0, 2, 3, 6, 7, 10], [0, 0, 0.95, 0.95, 0, 0])
        cmd = np.convolve(np.pad(cmd, 7, mode="edge"), np.hanning(15) / np.hanning(15).sum(), mode="valid")
        count = np.round((0.002 + 0.977 * np.r_[cmd[:2], cmd[:-2]]) / 0.0003) + np.random.default_rng(i).integers(0, 2, 300)
        read = count * 0.0003
        if i == unused:
            cmd, read = cmd if asked else np.linspace(0.0021, 0, 300), np.where(np.arange(300) % 90 < 60, 0.0021, 0.0024)
        s[:, 5], a[:, 5] = read, cmd
        if scale and i == 6:
            s[:, 5] *= scale
            a[:, 5] *= scale
        eps.append(_ep(i, s, a, names, names))
    return [f.episode for f in _found(_ds(eps), "gripper.scale_mixed") if f.severity == "error"]


def test_a_finger_that_only_flickers_is_not_on_another_scale():
    assert _finger(unused=3) == []


@pytest.mark.parametrize("scale", [0.01, 0.001, 1 / 57.3])
def test_a_finger_on_another_scale_is_found_beside_it(scale):
    assert _finger(unused=3, scale=scale) == [6]


def test_a_finger_that_does_not_do_what_it_is_told_is_not_just_unused():
    assert _finger(unused=3, asked=True) == [3]


def _open_finger(fault=None):
    """A finger that reads 30 to 50 while it holds and 0 when it is open all the way, ten times a second. FAULT: the
    rows of episode 1 in which its sensor drops out in the middle of a grasp."""
    eps = []
    for i in range(10):
        rng = np.random.default_rng(i)
        s, _ = _arm(i, n=300)
        x = 40 + 8 * np.sin(np.linspace(0, 9, 300) + i) + rng.normal(0, 0.1, 300)
        if i < 4:               # open for 6 s, a few readings one step above 0, then it closes fast
            x[:60] = 0.0
            x[60:66] = [0.1, 0.2, 20, 25, 30, 35]
            if i == 1:
                x[60:62] = 20
        if i == 1 and fault:
            x[slice(*fault)] = 0.0
        eps.append(_ep(i, np.c_[s, x], s, [*NAMES, "r_index_oc.pos"], NAMES, fps=10.0))
    return [(f.episode, f.frames) for f in _found(_ds(eps), "integrity.stuck_zero")]


def test_an_open_finger_reads_zero():
    assert _open_finger() == []


def test_the_same_finger_dropping_out_of_a_grasp_is_a_dead_reading():
    assert _open_finger((150, 175)) == [(1, (150, 174))]


def test_single_readings_near_zero_do_not_excuse_a_dead_one():
    eps = []
    for i in range(8):
        s, _ = _arm(i)
        x = 40 + 8 * np.sin(np.linspace(0, 9, 300) + i)
        if i < 4:
            x[50] = 0.2
        if i == 6:
            x[99], x[100:125], x[125] = 20, 0.0, 20
        eps.append(_ep(i, np.c_[s, x], s, [*NAMES, "elbow.pos"], NAMES, fps=10.0))
    assert [(f.episode, f.frames) for f in _found(_ds(eps), "integrity.stuck_zero")] == [(6, (100, 124))]


# --- a blocked joint at the end of the episode --------------------------------------------------------------------

def _stalled(back=True, away=18, both_ways=False, all_dead=False):
    """What the audit says about episode 5, and whether it says to look at the video. Joint 3 stops 2.3 s before the end. Its command goes 0.4 away for AWAY rows. BACK: and comes back."""
    eps = []
    for i in range(8):
        s, a = _arm(i)
        if i == 5:
            s[230:, 3] = s[230, 3]
            a[228:, 3] = s[230, 3] + 0.004
            a[240: 240 + away if back else None, 3] += 0.3
            if both_ways:
                a[262:275, 3] -= 0.3
            if all_dead:
                s[230:] = s[230]
                a[228:, [0, 1, 2, 4, 5]] = s[230, [0, 1, 2, 4, 5]]
        eps.append(_ep(i, s, a, NAMES, NAMES))
    return {(f.code, f.episode, f.severity, "Look at the video" in f.message) for f in run_audit(_ds(eps), video=False).findings
            if f.code in ("integrity.frozen_encoder", "integrity.at_limit")}


def test_a_push_that_the_joint_did_not_follow_before_the_end_is_held_and_says_to_look():
    """A blocked joint and a dead sensor give the same numbers here."""
    assert _stalled() == {("integrity.frozen_encoder", 5, "error", True)}


@pytest.mark.parametrize("fault", [{"back": False}, {"away": 45}, {"both_ways": True}, {"all_dead": True}])
def test_a_sensor_that_stays_dead_to_the_end_holds_the_episode(fault):
    assert _stalled(**fault) == {("integrity.frozen_encoder", 5, "error", False)}
