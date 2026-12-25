"""Recordings on which the checks for frozen readings and wrong signs once said too much, or hid another fault."""
import numpy as np
import pytest

from lampic.context import no_place
from lampic.engine import run_audit
from lampic.live.stream import StreamingMonitor
from lampic.live.supervisor import LiveSupervisor
from lampic.schema import Dataset, Episode

S, A = "observation.state", "action"
FROZE, DEAD = "integrity.froze_then_jumped", "integrity.frozen_encoder"
ZERO = "spikes.zero_frame"
ONE = [f"joint_{j}_deg" for j in range(3)]
TWO = [f"{side}_{n}" for side in ("left", "right") for n in ONE]


def takes(make, names, fps=20.0, anames=None, count=7):
    """MAKE(i, rng) -> the reading and the command of recording I. The last one is the odd one."""
    out = []
    for i in range(count):
        x, u = make(i, np.random.default_rng(i))
        out.append(Episode(i, fps, np.arange(len(x)) / fps, np.arange(len(x)), {S: x, A: u}, {S: names, A: anames or names}, []))
    return out


def audit(eps, **more):
    return run_audit(Dataset("mem", "mcap", "1", eps[0].fps, eps), workers=1, video=False, **more).findings


def codes(found, last=6):
    return {f.code for f in found if f.episode == last and f.severity != "info"}


def reach(i, rng, width=3, n=320):
    """Joints in degrees that all move slowly the whole time."""
    u = 30.0 + 15 * np.arange(width) + 0.2 * i + np.arange(n)[:, None] * np.resize([0.05, -0.035, 0.04], width)
    return u + rng.normal(0, 5e-4, u.shape), u


def test_an_encoder_that_died_before_all_the_others_is_named_too():
    def make(i, rng):
        x, u = reach(i, rng)
        if i == 6:
            x[80:210, 2], x[115:195, :2] = x[80, 2], x[115, :2]
        return x, u
    found = [f for f in audit(takes(make, ONE)) if f.episode == 6 and f.severity == "error"]
    assert any(f.joint == ONE[2] and f.frames[0] < 115 for f in found)


def test_a_jump_of_the_other_arm_is_not_part_of_the_stop():
    """One row after the left arm's readings are back, another joint jumps and stays there."""
    def make(i, rng):
        x, u = reach(i, rng, 6)
        if i == 6:
            x[100:150, :3] = x[100, :3]
            x[151:, 3] += 35.0
        return x, u
    found = audit(takes(make, TWO))
    assert codes(found) >= {FROZE, "spikes.step"}
    assert {f.joint for f in found if f.code == "spikes.step"} == {TWO[3]}


def test_a_coarse_encoder_that_moves_on_by_one_count():
    """Two motors cross the edge between two counts in one row, after a slow stretch."""
    def make(i, rng):
        k, mid = np.arange(600), np.array([1950.0, 2010.0, 2130.0, 2040.0])
        if i < 6:
            u = mid + 24 * np.sin(0.67 * k[:, None] / 50 + 0.13 * i + np.arange(4))
        else:
            u = mid + np.interp(k, [0, 150, 250, 290, 420, 599], [-24, -0.405, 0.395, 0.795, 0.795, 24])[:, None] * [1, -1, 0.25, -0.25]
        return np.rint(u + rng.uniform(-0.003, 0.003, u.shape)), u
    assert not codes(audit(takes(make, [f"joint_{j}" for j in range(4)], fps=50.0))) & {FROZE, DEAD}


def test_a_slow_sensor_and_a_small_move_after_a_rest():
    """The sensor has a new number in every fifth row, and it is a quarter of a second old."""
    def make(i, rng):
        k = np.arange(320)
        u = [20.0, 40.0, 60.0] + 4 * np.sin(0.021 * k[:, None] + [0, 1, 2] + 0.3 * i)
        if i == 6:
            u = [20.0, 40.0, 60.0] + np.interp(k, [0, 95, 131, 135, 175, 319], [-6.0, 0, 0, 1, 1, 6])[:, None] * [1.0, -0.8, 0.6]
        u = u + rng.uniform(-1e-3, 1e-3, u.shape)
        return np.round(u[np.maximum(0, k // 5 * 5 - 5)], 2), u
    assert not codes(audit(takes(make, ONE)))


def test_one_arm_presses_while_the_other_moves_a_little():
    """The command of the left arm goes on and the right arm jumps: that is no stop of either."""
    def make(i, rng):
        k = np.arange(300)
        q = 30.0 + 10 * np.arange(6) + 6 * np.sin(0.025 * k[:, None] + 0.8 * np.arange(6) + 0.2 * i)
        u = q.copy()
        if i == 6:
            q = 30.0 + 10 * np.arange(6) + np.interp(k, [0, 100, 180, 299], [-5.0, 0, 0, 5])[:, None] * [1.0, -0.8, 0.6, 0.7, 1.0, -1.0]
            q[140:, 3:5] += [1.7, -1.5]
            u = q.copy()
            u[138:140, 3:5] = q[140, 3:5]
            u[:, 0] += 0.4 * np.clip(1 - np.abs(k - 120) / 20, 0, 1)
        return np.round(q + rng.uniform(-1e-3, 1e-3, q.shape), 2), u
    assert FROZE not in codes(audit(takes(make, TWO)))


def test_a_driver_that_only_sends_what_changed_enough():
    """No joint is sent before one of them is 3% of its way further, so every stop ends in a step."""
    def make(i, rng):
        k = np.arange(600)[:, None]
        u = 40 * np.sin(0.012 * k + np.arange(3) + 0.3 * i)
        if i == 6:
            u[200:300] = u[200] + np.linspace(0, 2.3, 100)[:, None]
            u[300:] += u[299] - u[300]
        x = u + rng.normal(0, 1e-3, u.shape)
        for r in range(1, len(x)):
            if np.abs(x[r] - x[r - 1]).max() < 2.4:
                x[r] = x[r - 1]
        return x, u
    assert FROZE not in codes(audit(takes(make, ONE)))


def test_a_driver_that_sends_what_is_two_degrees_further():
    """One limit for all joints is half of the way of a joint that hardly moves, and a small part of the others' way."""
    def make(i, rng):
        way = np.interp(np.arange(600), [0, 200, 290, 600], [0, 200, 202, 512]) / 20 if i == 6 else np.arange(600) / 20
        u = np.column_stack([60 * np.sin(0.5 * way + i), 45 * np.sin(0.4 * way + 1 + i), 0.3 * np.sin(0.9 * way + i), 40 * np.cos(0.6 * way + i)])
        if i == 6:      # it works on with one joint only for a few seconds
            u[:, 2] += np.interp(np.arange(600), [0, 200, 290, 400, 600], [0, 0, 2.6, 0, 0])
        x = u + rng.normal(0, 1e-3, u.shape)
        for r in range(1, len(x)):
            if np.abs(x[r] - x[r - 1]).max() < 2.0:
                x[r] = x[r - 1]
        return x, u
    assert FROZE not in codes(audit(takes(make, [f"joint_{j}_deg" for j in range(4)])))


@pytest.mark.parametrize("beside", [["waist_yaw", "waist_roll", "waist_pitch"], ["object_x", "object_y", "object_z"]])
def test_a_hand_given_as_a_pose_that_froze_beside_a_waist_or_an_object(beside):
    """Three numbers that are no pose of the hand once took its place."""
    hand = [f"left_tcp_{n}" for n in ("x", "y", "z", "rx", "ry", "rz")]

    def make(i, rng):
        t = np.arange(320) / 20
        u = [0.4, 0.1, 0.3, 0.2, -0.3, 0.5] + 0.15 * np.sin(t[:, None] * [0.5, 0.7, 0.9, 0.4, 0.6, 0.8] + np.arange(6) + i)
        x = u + rng.normal(0, 1e-5, u.shape)
        if i == 6:
            x[100:150] = x[100]
        return np.column_stack([x, 0.1 * np.sin(t[:, None] * [0.3, 0.5, 0.4] + i + np.arange(3))]), u
    assert FROZE in codes(audit(takes(make, hand + beside, anames=hand)))


def test_readings_with_a_number_only_in_every_second_row():
    def make(i, rng):
        x, u = reach(i, rng)
        if i == 6:
            x[::2] = np.nan
        return x, u
    found = audit(takes(make, ONE))
    assert not [f for f in found if f.code.endswith("check_failed")] and FROZE not in codes(found)


def test_an_arm_that_was_let_go_and_catches_up():
    """The person lets go of the clutch for 2.5 s. The arm holds its place, and then it is there in one row."""
    def make(i, rng):
        x, u = reach(i, rng)
        on = np.ones((len(x), 1))
        if i == 6:
            x[100:150], on[100:150] = x[100], 0
        return x, np.hstack([u, on])
    eps = takes(make, ONE, anames=[*ONE, "enabled"])
    assert FROZE not in codes(audit(eps))
    eps[6].signals[A][:, 3] = 1.0
    assert FROZE in codes(audit(eps))


def test_an_arm_that_rolls_on_for_a_moment_after_it_was_let_go():
    def make(i, rng):
        x, u = reach(i, rng)
        on = np.ones((len(x), 1))
        if i == 6:
            x[100:150], on[96:150] = x[100], 0
        return x, np.hstack([u, on])
    assert FROZE not in codes(audit(takes(make, ONE, anames=[*ONE, "enabled"])))


def test_a_steady_speed_as_the_command():
    """A command that never changes takes the arm somewhere as well, when it is a speed."""
    def make(i, rng, moves=1.0):
        t = np.arange(600) / 50.0
        u = np.clip(np.minimum(t, 12 - t) / 3, 0, 1)[:, None] * [0.18, 0.13, -0.12] * (1 + 0.01 * i)
        x = [0.2, -0.9, 1.2] + np.cumsum(u, axis=0) / 50 + rng.normal(0, 2e-6, (600, 3))
        if i == 6:
            x[200:300] = x[200]
            u[200:294] *= moves
        return x, u
    plain = [f"joint_{j}" for j in range(3)]
    speeds = [f"{n}_vel" for n in plain]
    assert FROZE in codes(audit(takes(make, plain, fps=50.0, anames=speeds)))
    assert FROZE not in codes(audit(takes(lambda i, rng: make(i, rng, 0.0), plain, fps=50.0, anames=speeds))), "told to stand"


@pytest.mark.parametrize("which", ["lift", "joint"])
def test_a_command_that_jumps_by_itself_right_after_a_stop(which):
    """All joint readings are back in row 150. In row 151 one command moves away for good: a fault of its own."""
    def make(i, rng):
        x, u = reach(i, rng)
        lift = 220 + 6 * np.sin(0.03 * np.arange(len(x)) + 0.3 * i) + rng.normal(0, 1e-3, len(x))
        if i == 6:
            x[100:150] = x[100]
            if which == "lift":
                lift[151:] += 75
            else:
                u[151:, 2] += 35.0
        return x, np.column_stack([u, lift])
    found = [f for f in audit(takes(make, ONE, anames=[*ONE, "lift_height_mm"])) if f.episode == 6]
    assert [(f.joint, f.frames) for f in found if f.code == "spikes.step"] == [("lift_height_mm" if which == "lift" else ONE[2], (150, 151))]
    assert FROZE in {f.code for f in found}


def test_how_far_an_arm_in_degrees_jumped_when_that_looks_like_a_turn_in_radians():
    def make(i, rng):
        u = np.array([25.0, 42.0, 65.0]) + 0.15 * i + np.arange(300)[:, None] / 20 * [3.1, 1.8, -1.25]
        x = u + rng.uniform(-2e-4, 2e-4, u.shape)
        if i == 6:
            x[80:120] = x[80]
        return x, u
    f, = [f for f in audit(takes(make, ONE)) if f.code == FROZE]
    assert f.joint == ONE[0] and "jumped 6 degrees" in f.message


def with_pose(i, rng, hangs):
    """Three joints, the place of the hand that belongs to them, and in the last recording joints that hang for 2.5 s."""
    t = np.arange(320) / 20
    u = 0.6 * np.sin(t[:, None] * [0.5, 0.7, 0.9] + [0, 1, 2] + i)
    x = u + rng.normal(0, 1e-4, u.shape)
    pose = np.column_stack([0.4 * np.cos(x[:, 0]), 0.4 * np.sin(x[:, 0] + x[:, 1]), 0.3 + 0.2 * np.sin(x[:, 2])])
    if i == 6:
        x[100:150] = x[100]
        if hangs:
            pose[100:150] = pose[100]
    return np.hstack([x, pose]), u


@pytest.mark.parametrize("hangs", [False, True])
def test_joints_that_froze_while_the_pose_beside_them_goes_on(hangs):
    joints = [f"joint_{j}" for j in range(3)]
    found = audit(takes(lambda i, rng: with_pose(i, rng, hangs), [*joints, "ee_x", "ee_y", "ee_z"], anames=joints))
    assert FROZE in codes(found)
    assert "spikes.step" not in codes(found), "the jump of the pose is part of it"


def test_a_command_that_is_sent_twice_a_second():
    def make(i, rng):
        x, u = reach(i, rng)
        if i == 6:
            x[100:150] = x[100]
        return x, np.repeat(u[::10], 10, axis=0)
    assert FROZE in codes(audit(takes(make, ONE)))


def test_a_gripper_that_only_the_command_gives_away():
    """motor_3 is told to open or close and reads anything between, while the arm stands still."""
    def make(i, rng):
        x, u = reach(i, rng)
        k = np.arange(len(x))
        told = (np.sin(0.05 * k + i) > 0) * 1.0
        jaw = np.convolve(np.r_[np.full(19, told[0]), told], np.ones(20) / 20, "valid") + 0.02 * np.sin(0.21 * k) + rng.normal(0, 1e-3, len(x))
        if i == 6:
            x[100:150] = x[100]
        return np.column_stack([x, jaw]), np.column_stack([u, told])
    assert FROZE in codes(audit(takes(make, [f"motor_{j}" for j in range(4)])))


def test_an_arm_that_comes_home_while_its_readings_hang():
    """The readings jump to where the recording began, because the command had gone there. After a reset it jumps along."""
    def make(i, rng, reset=False):
        way = np.interp(np.arange(320), [0, 100, 200, 240, 320], [0, 1, 1, 0, 0]) if not reset else np.interp(np.arange(320), [0, 100, 320], [0, 1, 1])
        u = np.array([30.0, 45.0, 60.0]) + 0.2 * i + way[:, None] * [12, -9, 10] + 0.02 * np.sin(np.arange(320) / 9)[:, None]
        if reset:
            u[262:] = u[0]
        x = u + rng.normal(0, 5e-4, u.shape)
        if i == 6:
            x[205:262] = x[205]
        return x, u
    assert FROZE in codes(audit(takes(make, ONE)))
    assert FROZE not in codes(audit(takes(lambda i, rng: make(i, rng, True), ONE)))


def test_fewer_commands_than_names_stop_no_check():
    def make(i, rng):
        x, u = reach(i, rng, 4)
        if i == 1:
            x[80:120, 0] = 0.0
        if i == 6:
            x[100:150] = x[100]
        return x, u[:, :3]
    found = audit(takes(make, [f"joint_{j}_deg" for j in range(4)]))
    assert not [f for f in found if f.code.endswith("check_failed")]
    assert codes(found, 1) >= {"integrity.stuck_zero"} and FROZE in codes(found)


def test_one_arm_of_two_whose_names_run_together():
    """kLeftShoulderPitch.q beside kRightShoulderPitch.q, and the right one goes on."""
    def make(i, rng):
        x, u = reach(i, rng, 6)
        if i == 6:
            x[100:150, :3] = x[100, :3]
        return x, u
    names = [f"k{side}{n}.q" for side in ("Left", "Right") for n in ("ShoulderPitch", "Elbow", "WristRoll")]
    f, = [f for f in audit(takes(make, names)) if f.code == FROZE]
    assert "left arm" in f.message


def test_small_steps_as_the_command():
    """0.003 rad a row at 100 Hz is no switch with one position."""
    def make(i, rng):
        u = 0.003 * np.cos(0.005 * np.arange(1200)[:, None] + np.arange(4) * 0.5 + 0.03 * i)
        x = [1.2, -0.8, 0.6, 1.5] + np.cumsum(u, axis=0) + rng.normal(0, 2e-6, u.shape)
        if i == 6:
            x[400:600] = x[400]
        return x, u
    names = [f"joint_{j}" for j in range(4)]
    assert FROZE in codes(audit(takes(make, names, fps=100.0, anames=[n + "_delta" for n in names])))


def test_an_arm_that_froze_while_its_fingers_go_on():
    arm = [f"left_joint_{j}" for j in range(6)]

    def make(i, rng):
        t = np.arange(240) / 15
        q = 0.3 * np.sin(0.7 * t[:, None] + np.arange(6) * 0.7 + 0.1 * i) + [0.3, -0.8, 0.9, -1.2, 0.5, 1.4]
        g = 0.35 + 0.14 * np.sin(1.2 * t + 0.1 * i)
        x = np.column_stack([q, g, 0.8 * g]) + rng.normal(0, 1e-5, (240, 8))
        if i == 6:
            x[60:105, :6] = x[60, :6]
        return x, np.column_stack([q, g])
    fingers = ["left_index_proximal_joint", "left_middle_proximal_joint"]
    assert FROZE in codes(audit(takes(make, arm + fingers, fps=15.0, anames=[*arm, "left_gripper"])))


def test_rows_that_are_gone_from_a_stop_count_as_well():
    """50 rows of a 50 Hz recording read the same, and ten more are lost: 1.2 s."""
    eps = takes(lambda i, rng: reach(i, rng, 4, 600), [f"joint_{j}_deg" for j in range(4)], fps=50.0)
    late = np.clip((np.arange(600) - 148) // 5, 0, 10)
    e = eps[6]
    e.t = (np.arange(600) + late) / 50.0
    e.signals[A] = (30.0 + 15 * np.arange(4) + 50 * e.t[:, None] * [0.05, -0.035, 0.04, 0.05])
    e.signals[S] = e.signals[A] + np.random.default_rng(6).normal(0, 5e-4, (600, 4))
    e.signals[S][150:200] = e.signals[S][150]
    f, = [f for f in audit(eps) if f.code == FROZE]
    assert "from 3.0 s to 4.2 s" in f.message and f.value == pytest.approx(1.2, abs=0.03), "by the clock, not by the rows"
    sup = LiveSupervisor("mem", video=False)
    assert "froze 1.2 s, then jumped at 00:04" in [sup.audit_episode(e, fmt="mcap") for e in eps][-1].reason


# ---- a sign that is wrong, and a hand that is late

def turned(yaw, pitch):
    c, s, p, q = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    return np.column_stack([c * p, s * p, -q, -s, c, 0 * c])


@pytest.mark.parametrize("hz, late", [(2.4, 0.2), (2.0, 0.25), (1.6, 0.3), (1.4, 0.36)])
def test_a_wrist_that_shakes_and_follows_half_a_beat_late(hz, late):
    def make(i, rng):
        t = np.arange(420) / 30.0
        yaw, u, x = 0.75 + 0.25 * np.sin(0.7 * t + 0.3 * i), 0.04 * np.sin(np.pi * t), 0.04 * np.sin(np.pi * t)
        if i == 6:
            def shake(t):
                return 0.04 * np.clip(2 * np.minimum(t - 4, 9 - t), 0, 1) * np.sin(2 * np.pi * hz * (t - 4))
            on = (t >= 4) & (t < 10)
            u, x = np.where(on, shake(t), u), np.where(on, 0.92 * shake(t - late), x)
        return turned(yaw + rng.normal(0, 3e-5, 420), x + rng.normal(0, 3e-5, 420)), turned(yaw + 0.05, u)
    assert "sign.inverted" not in codes(audit(takes(make, [f"arm_r{j}" for j in range(1, 7)], fps=30.0)))


@pytest.mark.parametrize("fps, hz, late", [(25.0, 2.0, 0.25), (27.0, 2.0, 0.25), (40.0, 1 / 0.7, 0.55)])
def test_a_wrist_that_is_later_or_by_a_part_of_a_row(fps, hz, late):
    def make(i, rng):
        t = np.arange(int(12 * fps)) / fps
        yaw, u, x = 0.6 + 0.035 * np.sin(0.8 * t + 0.3 * i), 0.05 * np.sin(np.pi * t), 0.05 * np.sin(np.pi * t)
        if i == 6:
            def nod(t):
                return 0.05 * np.clip(2 * np.minimum(t - 2, 10 - t), 0, 1) * np.sin(2 * np.pi * hz * (t - 2))
            on = (t >= 2) & (t < 11)
            u, x = np.where(on, nod(t), u), np.where(on, nod(t - late), x)
        return turned(yaw + rng.normal(0, 2e-5, len(t)), x + rng.normal(0, 2e-5, len(t))), turned(yaw + 0.05, u)
    assert "sign.inverted" not in codes(audit(takes(make, [f"arm_r{j}" for j in range(1, 7)], fps=fps)))


def test_a_step_of_the_same_name_has_no_sign_to_compare():
    def make(i, rng):
        t = np.arange(400) / 20
        x = 0.3 * np.sin(t[:, None] * [0.8, 1.1, 1.3] + np.arange(3) + 0.3 * i)
        return np.column_stack([x, rng.normal(0, 1, 400)]), -30 * np.gradient(x, axis=0) + 0.2 * x
    assert "sign.inverted" not in {f.code for f in audit(takes(make, ["x", "y", "z", "extra"], anames=["x", "y", "z"]))}


# ---- while recording

def test_watch_looks_for_the_command_of_a_joint_once(monkeypatch):
    """At 500 rows a second it has 2 ms for all of them."""
    from lampic.live import stream
    real, asked = stream.own_command, []
    monkeypatch.setattr(stream, "own_command", lambda j, *names: asked.append(j) or real(j, *names))
    names = [f"joint_{j}" for j in range(6)]
    m = StreamingMonitor(30.0, names)
    m.action_names = names
    for i in range(50):
        x = np.sin(i / 30 + np.arange(6))
        m.push_frame(i / 30, x, x)
    assert sorted(asked) == sorted(set(asked))


def test_watch_knows_the_gripper_that_was_named():
    def make(i, rng):
        k, mid = np.arange(300), np.array([20.0, 35.0, 45.0, 40.0])
        q = mid + np.sin(0.025 * k[:, None] + np.arange(4) + 0.2 * i) * [6, 6, 6, 12]
        u = q.copy()
        if i == 6:
            q = mid + np.interp(k, [0, 100, 180, 299], [-5.0, 0, 0, 5])[:, None] * [1.0, -0.8, 0.6, -2.0]
            q[140:, :2] += [1.7, -1.5]
            u = q.copy()
            u[138:140, :2] = q[140, :2]
            u[:, 3] -= 0.7 * np.clip(1 - np.abs(k - 120) / 20, 0, 1)
        return np.round(q + rng.uniform(-1e-3, 1e-3, q.shape), 2), u
    eps = takes(make, [*ONE, "jaw"])
    sup = LiveSupervisor("mem", video=False, grippers=["jaw"])
    assert [sup.audit_episode(e).verdict for e in eps][-1] != "fail"
    assert FROZE not in codes(audit(eps, grippers=["jaw"]))


def test_the_live_line_says_when_it_jumped_and_never_calls_millimetres_degrees():
    def make(i, rng):
        u = np.array([160.0, 240.0, 310.0]) + 0.3 * i + np.arange(220)[:, None] * [0.25, -0.2, 0.15]
        x = u + rng.normal(0, 5e-4, u.shape)
        if i == 6:
            x[60:120] = x[60]
        return x, u
    sup = LiveSupervisor("mem", video=False)
    said = [sup.audit_episode(e, fmt="mcap") for e in takes(make, [f"joint_{j}_mm" for j in range(3)])][-1]
    assert "jumped at 00:06" in said.reason
    assert not [f for f in said.findings if "degrees" in f.message]


def test_a_robot_that_rests_with_a_speed_of_0_is_no_dead_encoder():
    names, told = ONE, [f"joint_{j}_vel" for j in range(3)]

    def make(i, rng):
        k = np.arange(240)
        x = 30 + 5 * np.sin(0.03 * k[:, None] + [0, 1, 2] + 0.2 * i)
        x = np.round(x, 2)[k - np.clip(k - 100, 0, 40) if i == 6 else k]
        return x, 20.0 * np.diff(x, axis=0, append=x[-1:])
    sup, blind = LiveSupervisor("mem", video=False), StreamingMonitor(fps=20.0, joint_names=names)
    knows = StreamingMonitor(fps=20.0, joint_names=names, action_names=told)
    for e in takes(make, names, anames=told):
        for m in (blind, knows):
            m.reset(e.index)
            for r in range(e.length):
                m.push_frame(e.t[r], e.signals[S][r], e.signals[A][r])
        last = sup.audit_episode(e, stream_findings=blind.findings)
    assert DEAD not in {f.code for f in knows.findings} | {f.code for f in last.findings}


@pytest.mark.parametrize("told", [("pos", "vel"), ("pos", "vel", "torque")])
def test_a_dead_encoder_whose_command_also_has_a_speed(told):
    """The speeds can't be compared with a place, and the places can."""
    def make(i, rng):
        k = np.arange(300)
        q = 30 + 8 * np.sin(0.03 * k[:, None] + [0, 1, 2] + 0.2 * i)
        parts = {"pos": q, "vel": 20 * np.gradient(q, axis=0), "torque": 0.1 * q}
        x = q + rng.normal(0, 1e-3, q.shape)
        if i == 6:
            x[100:200, 1] = x[100, 1]
        return x, np.stack([parts[p] for p in told], 2).reshape(300, -1)
    names, anames = [f"joint_{j}.pos" for j in range(3)], [f"joint_{j}.{p}" for j in range(3) for p in told]
    mon, sup = StreamingMonitor(fps=20.0, joint_names=names, action_names=anames), LiveSupervisor("mem", video=False)
    for e in takes(make, names, anames=anames):
        mon.reset(e.index)
        for r in range(e.length):
            mon.push_frame(e.t[r], e.signals[S][r], e.signals[A][r])
        last = sup.audit_episode(e, stream_findings=list(mon.findings))
    assert DEAD in {f.code for f in last.findings} and last.verdict == "fail"


def test_two_arms_that_froze_at_different_times():
    """The first one was dead for four seconds longer, and those rows have to go as well."""
    def make(i, rng):
        x, u = reach(i, rng, 6)
        if i == 6:
            x[60:190, :3], x[140:190, 3:] = x[60, :3], x[140, 3:]
        return x, u
    f, = [f for f in audit(takes(make, TWO)) if f.code == FROZE]
    assert f.frames == (60, 189) and "all left arm joint readings" in f.message and "Also the right arm from 7.0 s to 9.5 s" in f.message


@pytest.mark.parametrize("ft", ["ft.fx ft.fy ft.fz", "ft_tare.fx ft_tare.ty ft_tare.tz", "wrist_ft_0 wrist_ft_1 wrist_ft_2"])
def test_an_arm_that_froze_while_its_force_sensor_goes_on(ft):
    def make(i, rng):
        x, u = reach(i, rng)
        if i == 6:
            x[100:150] = x[100]
        return np.hstack([x, rng.normal(0, 3, (len(x), 3))]), u
    assert FROZE in codes(audit(takes(make, [*ONE, *ft.split()], anames=ONE)))


@pytest.mark.parametrize("full", [360.0, 2 * np.pi])
def test_watch_lets_an_angle_pass_the_end_of_its_numbers_for_one_row(full):
    """179.99, -179.99, 179.99 degrees. A place or a motor that jumps by half as much is still a spike."""
    def spikes(x):
        mon = StreamingMonitor(fps=30.0, joint_names=[f"arm.pose_{j}" for j in range(6)])
        rest = 0.3 * np.sin(np.arange(300)[:, None] / 30 * np.linspace(0.6, 1.4, 5))
        for r in range(300):
            mon.push_frame(r / 30, np.insert(rest[r], 3, x[r]))
        return [f for f in mon.findings if f.code == "spikes.glitch"]
    roll = full * (0.4999 - 0.02 * (1 - np.cos((np.arange(300) - 150) * 0.03)))
    roll[150] = -0.4999 * full
    assert not spikes(roll)
    roll[150] = 0.1 * full
    assert spikes(roll)


def test_watch_leaves_rotations_to_the_audit():
    """q and -q are one rotation, and so are two vectors a full turn apart."""
    for names in (["x", "y", "z", "qx", "qy", "qz", "qw"], ["x", "y", "z", "rx", "ry", "rz"]):
        mon = StreamingMonitor(fps=30.0, joint_names=[f"tcp_{n}" for n in names])
        rest = 0.3 * np.sin(np.arange(200)[:, None] / 30 * np.linspace(0.6, 1.4, len(names) - 3))
        for r in range(200):
            turn = 1 + 0.1 * rest[r]
            turn *= (1 if len(turn) == 4 else np.pi - 0.02) / np.linalg.norm(turn)
            if r == 150:
                turn *= -1 if len(turn) == 4 else 1 - 2 * np.pi / np.linalg.norm(turn)
            x = np.concatenate([0.4 + 0.01 * np.sin(r / 20 + np.arange(3)), turn])
            mon.push_frame(r / 30, x)
        assert not [f for f in mon.findings if f.code == "spikes.glitch"]
        mon.push_frame(200 / 30, x + 0.8 * (np.arange(len(x)) == len(x) - 1))
        mon.push_frame(201 / 30, x)
        assert [f for f in mon.findings if f.code == "spikes.glitch"], "one that is another rotation is a spike"


# ---- rows in which only the gripper was read

def lost_rows(at, width=7, names=None, more=0, feat=S, value=0.0, count=4):
    """A slow arm whose joints all read 0 in the rows AT of the last recording, and its gripper doesn't."""
    eps = []
    for i in range(count):
        t, rng = np.arange(400) / 20, np.random.default_rng(i)
        q = 0.4 * np.sin(0.8 * t[:, None] + np.arange(width) + i) + np.resize([0.4, -0.7, 1.1, -2.2, 0.6, 2.4, 1.0], width) + rng.normal(0, 1e-3, (400, width))
        x = np.column_stack([q, 0.04 + 0.03 * np.sin(t), *(0.9 * np.cos(0.4 * t + k) for k in range(more))])
        u = np.column_stack([np.gradient(q, axis=0), np.sign(np.sin(t))])
        if i == count - 1:
            x[at, :width] = value
        names = names or [f"motor_{j}" for j in range(x.shape[1])]
        eps.append(Episode(i, 20.0, t, np.arange(400), {S: x, A: u}, {S: names, A: [f"d{j}" for j in range(width + 1)]}, []))
    return eps


@pytest.mark.parametrize("at", [[200], [43, 87, 186, 187, 201, 327, 340, 366, 380], [100, 101, 102, 103, 104]])
@pytest.mark.parametrize("more", [0, 5])
def test_rows_in_which_all_joints_are_0_and_the_gripper_is_not(at, more):
    """Many such rows once hid each other: they were all taken for usual steps."""
    found = [f for f in audit(lost_rows(at, more=more)) if f.severity == "error"]
    f, = [f for f in found if f.code == "spikes.zero_frame"]
    assert f.episode == 3 and f.frames[0] == at[0] and "7 of" in f.message and "dropped message" in f.message
    assert not [f for f in found if f.code in ("spikes.zero_dropout", "spikes.glitch")], "one fault is one finding"


def test_rows_of_0_that_are_no_lost_message():
    fingers = [f"finger_{j}_force" for j in range(8)]
    assert not [f for f in audit(lost_rows([200], names=fingers)) if f.code == "spikes.zero_frame"]
    cube = [f"cube_pose_{j}" for j in range(7)] + ["joint_0"]
    assert not [f for f in audit(lost_rows([200], names=cube)) if f.code == "spikes.zero_frame"], "not seen for a moment"
    assert not [f for f in audit(lost_rows([200], value=0.01)) if f.code == "spikes.zero_frame"]

    def rests(i, rng):      # small speeds that are 0 for a moment
        x = np.round(0.02 * np.sin(0.3 * np.arange(300)[:, None] + np.arange(8)) + rng.normal(0, 0.01, (300, 8)), 2)
        x[50::40] = 0.0
        return np.column_stack([np.full(300, 0.04) + 0.01 * np.sin(np.arange(300)), x]), x
    assert not [f for f in audit(takes(rests, [f"motor_{j}" for j in range(9)], anames=[f"motor_{j}" for j in range(8)])) if f.code == "spikes.zero_frame"]


@pytest.mark.parametrize("name", ["left_hand_{}", "left_hand_joint_{}"])
def test_a_hand_that_opens_for_less_than_a_second(name):
    """Some hands read exactly 0 when they are open, and get there in steps they often make."""
    def make(i, rng):
        x, u = reach(i, rng, 7, 600)
        k, shut = np.arange(600), np.ones(600)
        for at in (150 + 5 * i, 330 + 7 * i, 480):
            shut = np.minimum(shut, np.clip((np.abs(k - at) - 6) / 6, 0, 1))
        hand = np.round(shut[:, None] * [80, 85, 85, 80, 60, 40])
        return np.column_stack([x, hand]), np.column_stack([u, hand])
    names = [f"left_arm_joint_{j}" for j in range(7)] + [name.format(j) for j in range(6)]
    assert not [f for f in audit(takes(make, names)) if f.code == "spikes.zero_frame"]


def test_one_arm_of_two_that_are_not_called_left_and_right():
    """Six joints of 14 numbers."""
    f, = [f for f in audit(lost_rows(np.arange(200, 212), width=6, more=7)) if f.code == "spikes.zero_frame"]
    assert (f.episode, f.frames) == (3, (200, 211)) and "6 of 14" in f.message


@pytest.mark.parametrize("rows", [5, 8])
def test_an_arm_that_moved_on_while_its_readings_were_lost(rows):
    """It goes to and fro at 2 rad/s, so after a few rows it is somewhere else."""
    def make(i, rng):
        t = np.arange(400) / 20
        x = 1.2 * np.sin(1.7 * t[:, None] + [0.2, 0.4, 0.1, 0.3, 0.6, 0.5]) + [0.4, -0.7, 1.1, -2.2, 0.6, 2.4] + rng.normal(0, 1e-3, (400, 6))
        jaw = 0.5 + 0.3 * np.sin(t)
        if i == 6:
            at = 60 + int(np.argmax(np.linalg.norm(x[60 + rows:200] - x[60: 200 - rows], axis=1)))
            where.append((at + 1, at + rows))
            x[at + 1: at + rows + 1] = 0.0
        return np.column_stack([x, jaw]), np.zeros((400, 2)) + t[:, None]
    where = []
    found = audit(takes(make, [f"motor_{j}" for j in range(7)], anames=["a", "b"]))
    assert [f.frames for f in found if f.code == "spikes.zero_frame"] == where


@pytest.mark.parametrize("name", ["pressure", "taxel", "fsr"])
def test_pads_that_hold_nothing_for_a_moment(name):
    def make(i, rng):
        x, u = reach(i, rng)
        k = np.arange(len(x))
        held = ((k > 60) & (k < 130)) | ((k > 140) & (k < 290))
        return np.column_stack([x, held[:, None] * (1 + np.arange(8) / 8 + 0.02 * rng.normal(size=(len(x), 8)))]), u
    assert not [f for f in audit(takes(make, [*ONE, *(f"{name}_{j}" for j in range(8))], anames=ONE)) if f.code == "spikes.zero_frame"]


@pytest.mark.parametrize("name", ["pressure", "taxel", "fsr", "tof", "distance", "proximity", "contact", "left_pad", "range", "left_gripper_joint"])
def test_sensors_that_feel_or_see_nothing_for_half_a_second(name):
    """What they measure is 0, and it never lasts for long in this recording."""
    def make(i, rng):
        x, u = reach(i, rng)
        held = np.ones(len(x))
        held[[*range(80 + i, 90 + i), *range(200, 208)]] = 0.0
        return np.column_stack([x, held[:, None] * (1 + np.arange(8) / 8 + 0.02 * rng.normal(size=(len(x), 8)))]), u
    assert not [f for f in audit(takes(make, [*ONE, *(f"{name}_{j}" for j in range(8))], anames=ONE)) if f.code == "spikes.zero_frame"]


def test_lost_rows_of_a_hand_that_hangs_at_180_degrees():
    """Its number goes from 3.14 to -3.14 again and again, and that is no fast hand."""
    names = [f"joint_{j}" for j in range(6)] + [f"tcp_{n}" for n in ("x", "y", "z", "rx", "ry", "rz")] + ["gripper"]
    def make(i, rng):
        t = np.arange(400) / 20
        x = 0.3 * np.sin(0.8 * t[:, None] + np.arange(12) + i) + np.resize([0.5, -0.7, 1.1, -0.9], 12) + rng.normal(0, 1e-3, (400, 12))
        x[:, 9] = (np.pi + 0.02 * np.sin(3 * t + i) + rng.normal(0, 0.01, 400) + np.pi) % (2 * np.pi) - np.pi
        if i == 6:
            x[200] = 0.0
        return np.column_stack([x, 0.5 + 0.3 * np.sin(t)]), np.column_stack([np.sin(t), np.cos(t)])
    f, = [f for f in audit(takes(make, names, anames=["a", "b"])) if f.code == "spikes.zero_frame"]
    assert (f.episode, f.frames) == (6, (200, 200))


def test_a_recording_shorter_than_the_longest_delay():
    from lampic.checks.kinematics import _lag_frames
    a = np.sin(np.arange(30) / 5)
    assert _lag_frames(a, np.concatenate([a[:2], a[:-2]]), 50)[0] == 2
    assert _lag_frames(a[:8], a[:8], 50) == (0, -2.0)


def test_a_switch_that_says_off_in_the_last_part_of_a_stop():
    """The arm rests for a second, then the operator lets go of the clutch, moves the leader a little and takes hold again."""
    def make(i, rng):
        k = np.arange(320)
        r, on = k.astype(float), np.ones(320)
        if i == 6:
            r, on[122:140] = np.minimum(k, 100) + np.maximum(k - 121, 0.0), 0
        u = np.array([30.0, 45.0, 60.0]) + 0.2 * i + r[:, None] * [0.05, -0.04, 0.035]
        x = u + rng.normal(0, 3e-4, u.shape)
        if i == 6:
            x[100:140] = u[100]
        return x, np.column_stack([u, on])
    assert FROZE not in codes(audit(takes(make, ONE, anames=[*ONE, "enabled"])))


@pytest.mark.parametrize("name", ["tool_force_x", "wrench_fx", "ft.fx"])
def test_an_arm_that_froze_beside_a_force_that_shakes(name):
    def make(i, rng):
        k = np.arange(800)
        u = np.array([30.0, -45.0, 65.0]) + 0.1 * i + k[:, None] / 50 * [3.0, 1.7, -2.0]
        x = u + rng.normal(0, 3e-4, u.shape)
        if i == 6:
            x[200:300] = x[200]
        return np.column_stack([x, 4 * np.sin(np.pi * k / 2) + rng.normal(0, 5e-3, 800)]), u
    assert FROZE in codes(audit(takes(make, [*ONE, name], fps=50.0, anames=ONE)))


def test_fingers_that_only_the_user_names():
    """Four of them open to 0 together in one row, and are called like the joints of the arm."""
    def make(i, rng):
        t, g = np.arange(200) / 10, np.ones((200, 4))
        for a in (30 + i, 80 + i, 135 + i):
            g[a: a + 6] = 0
        q = [0.8, 1.2, 1.6] + 0.25 * np.sin(t[:, None] * [0.5, 0.7, 0.9] + 0.3 * i)
        return np.column_stack([q + rng.normal(0, 1e-4, q.shape), g]), np.column_stack([q, g])
    names = [f"joint_{j}" for j in range(7)]
    assert not [f for f in audit(takes(make, names, fps=10.0), grippers=names[3:]) if f.code == ZERO]


def test_pads_whose_names_begin_like_a_pose():
    eps = lost_rows(slice(200, 208), names=[*(f"left_ee_pressure_{j}" for j in range(6)), "elbow", "gripper"])
    assert ZERO not in codes(audit(eps), 3)


@pytest.mark.parametrize("hand", ["left_tcp", "left_hand", "gripper"])
def test_lost_rows_of_a_pose_that_is_called_like_a_hand(hand):
    eps = lost_rows(slice(200, 205), width=6, names=[*(f"{hand}_{p}" for p in ("x", "y", "z", "rx", "ry", "rz")), "gripper_width"])
    assert ZERO in codes(audit(eps), 3)


def test_lost_rows_while_a_wrist_passes_180_degrees():
    def make(i, rng):
        t = np.arange(360) / 20
        q = [15.0, -20.0, 30.0, -25.0, 20.0] + 3 * np.sin(0.7 * t[:, None] + np.arange(5) + 0.1 * i) + rng.normal(0, 2e-3, (360, 5))
        wrist = (10 * np.sin(np.pi * (t - 5) / 3) + 360) % 360 - 180        # 178 to -178
        x = np.column_stack([wrist, q, 0.04 + 0.01 * np.cos(t + i)])
        if i == 6:
            x[97:104, :6] = 0
        return x, np.diff(x, axis=0, append=x[-1:])
    found = audit(takes(make, [*(f"joint_{j}_deg" for j in range(6)), "gripper"], anames=[f"d{j}" for j in range(7)]))
    assert [f.frames for f in found if f.code == ZERO and f.episode == 6] == [(97, 103)]


@pytest.mark.parametrize("what, lost", [("cup", False), ("peg", False), ("left_arm", True)])
def test_a_thing_that_a_camera_does_not_see_for_a_moment(what, lost):
    eps = lost_rows(slice(200, 212), width=6, names=[*(f"{what}_{p}" for p in ("x", "y", "z", "roll", "pitch", "yaw")), "gripper"])
    assert (ZERO in codes(audit(eps), 3)) is lost


@pytest.mark.parametrize("name, place", [("wrist_swivel", True), ("travel.pos", True), ("wrist.vel", False), ("base_x_vel", False), ("delta_x", False)])
def test_a_swivel_is_no_velocity(name, place):
    assert no_place(name) is not place
