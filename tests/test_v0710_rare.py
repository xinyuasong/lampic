"""Rare recordings on which a check of 0.7.10 once said more, or less, than 0.7.9 did."""
import numpy as np
import pytest

from lampic.engine import run_audit
from lampic.live.stream import StreamingMonitor, own_command
from lampic.live.supervisor import LiveSupervisor, format_one_line
from lampic.schema import ERROR, Dataset, Episode, Finding

S, A = "observation.state", "action"
GLITCH, ZERO, STEP, FROZE, DEAD = "spikes.glitch", "spikes.zero_frame", "spikes.step", "integrity.froze_then_jumped", "integrity.frozen_encoder"


def takes(make, names, anames=None, fps=20.0, count=5):
    """MAKE(i, rng) -> the reading, or the reading and the command, of recording I. The last one is the odd one."""
    out = []
    for i in range(count):
        made = make(i, np.random.default_rng(70 + i))
        x, u = made if anames else (made, None)
        signals, called = ({S: x, A: u}, {S: names, A: anames}) if anames else ({S: x}, {S: names})
        out.append(Episode(i, fps, np.arange(len(x)) / fps, np.arange(len(x)), signals, called, []))
    return out


def audit(eps, code):
    """What the audit says with that CODE about the last recording."""
    found = run_audit(Dataset("mem", "mcap", "1", eps[0].fps, eps), workers=1, video=False).findings
    return [f for f in found if f.code == code and f.episode == eps[-1].index]


def watch(eps):
    """What the live check says about the last recording, after the ones before it."""
    one = eps[0]
    live, desk = StreamingMonitor(fps=one.fps, joint_names=one.names[S], action_names=one.names.get(A)), LiveSupervisor("mem", video=False)
    for e in eps:
        live.reset(e.index)
        for r in range(e.length):
            live.push_frame(e.t[r], state=e.state[r], action=None if e.action is None else e.action[r])
        last = desk.audit_episode(e, fmt="mcap", stream_findings=list(live.findings))
    return last


@pytest.mark.parametrize("name", ["dq_{}", "qd_{}", "joint_{}_dq", "omega_{}"])
def test_an_arm_whose_speeds_are_0_for_half_a_second(name):
    def make(i, rng):
        k = np.arange(300)
        x = (0.6 + 0.1 * np.arange(4)) * (1 + 0.1 * np.sin(k[:, None] / 40 + i)) + rng.normal(0, 1e-4, (300, 4))
        x[150:160] = 0
        return np.column_stack([x, 0.03 + 0.01 * np.sin(k / 30)])
    assert not audit(takes(make, [*(name.format(j) for j in range(4)), "gripper"]), ZERO)


@pytest.mark.parametrize("center", [180.0, 360.0])
def test_a_wrist_that_turns_back_right_at_the_end_of_its_numbers(center):
    """179.993, -179.994, 179.993 degrees, and no recording ever goes on from there."""
    def make(i, rng):
        k = np.arange(240)
        a = center - 11 + 10 * np.cos(0.05 * (k - 120)) + (1.005 if i == 4 else 0) + rng.uniform(-1e-3, 1e-3, 240)
        a = (a + 180) % 360 - 180 if center == 180 else a % 360
        return np.column_stack([30 + 8 * np.sin(k[:, None] * [0.033, 0.047] + i), a])
    assert not audit(takes(make, ["shoulder_pan", "elbow_flex", "wrist_roll.pos"], fps=15.0), GLITCH)


def test_the_number_in_brackets_alone_is_no_name():
    told = ["qpos[0]", "qpos[1]"]
    assert own_command(2, [*told, "temperature[0]"], told) == 2
    assert own_command(0, ["qpos[0]", "qpos[1]"], ["motor_1", "motor_2", "base_vel[0]"]) == 0
    assert own_command(0, ["qpos[1]", "qpos[0]"], told) == 1
    assert own_command(2, ["force", "observation.state[0]", "observation.state[1]"], ["action[0]", "action[1]"]) == 1


def test_watch_a_current_beside_joints_that_are_numbered():
    told = [f"qpos[{j}]" for j in range(3)]
    def make(i, rng):
        k = np.arange(240)
        u = 30 + 10 * np.arange(3) + 4 * np.sin(0.03 * k[:, None] + np.arange(3) + 0.3 * i)
        return np.column_stack([u + rng.normal(0, 1e-3, u.shape), np.round(0.4 + 0.04 * np.cos((k - 100) / 40), 2)]), u
    assert DEAD not in {f.code for f in watch(takes(make, [*told, "current[0]"], told)).findings}


def test_an_arm_that_brakes_after_it_was_let_go():
    """It stands a second later, and is caught up in the row in which the clutch is on again."""
    names = [f"joint_{j}_deg" for j in range(3)]
    def make(i, rng):
        k, s, on, step = np.arange(240), np.arange(240.0), np.ones(240), np.array([0.05, -0.04, 0.03])
        u = np.array([30.0, 45.0, 60.0]) + 0.2 * i + k[:, None] * step
        if i == 4:
            d = np.minimum(k[70:100] - 70.0, 10.0)
            on[70:100], s[70:100] = 0, 70 + d - d ** 2 / 20
        x = u + (s - k)[:, None] * step + rng.uniform(-2e-4, 2e-4, u.shape)
        if i == 4:
            x[80:100] = u[75]
        return x, np.column_stack([u, on])
    assert not audit(takes(make, names, [*names, "enabled"], fps=10.0), FROZE)


def test_a_short_recording_of_a_slow_driver_that_goes_home():
    def make(i, rng):
        k = np.arange(90)
        far = np.maximum(np.abs(k // 3 - (12 + i)) - 1, 0)
        return np.column_stack([far[:, None] * [0.1, -0.2, 0.3, -0.1], 0.035 + 0.008 * np.sin(0.09 * k + i) + rng.uniform(-1e-5, 1e-5, 90)])
    assert not audit(takes(make, [*(f"motor_{j}" for j in range(1, 5)), "gripper_width"], fps=15.0), ZERO)


def test_a_quick_move_while_a_wrist_swings_around_180():
    def make(i, rng):
        k = np.arange(400)
        a = 180 + 0.3 * np.sin((k - 120) * np.pi / 40 + 0.2 * (i - 4)) + rng.uniform(-1e-4, 1e-4, 400)
        if i == 4:
            a += 0.8 * np.maximum(1 - ((k - 100) / 2) ** 2, 0) ** 2
        return np.column_stack([30 + 5 * np.sin(k[:, None] * [0.033, 0.041] + i), (a + 180) % 360 - 180])
    assert not audit(takes(make, ["joint_1_deg", "joint_2_deg", "joint_6_deg"], fps=15.0), GLITCH)


def test_a_pause_of_an_arm_that_is_told_speeds_and_places():
    """The two places stay the same, and that is no speed."""
    names = [f"joint_{j}.pos" for j in range(5)]
    def make(i, rng):
        k = np.arange(240)
        s = k - (np.clip(k - 80, 0, 20) if i == 5 else 0.0)
        q = 20 + 8 * np.arange(5) + 0.2 * i + s[:, None] * [0.05, -0.04, 0.06, -0.05, 0.04]
        if i == 5:
            q[101:, 3:] += [-0.5, 0.4]
        then, x = q[np.minimum(k + 1, 239)], q + rng.uniform(-1e-3, 1e-3, q.shape)
        if i == 5:
            x[80:101] = q[80]
        return x, np.column_stack([10 * (then - q)[:, :3], then[:, 3:]])
    assert not audit(takes(make, names, [f"joint_{j}_vel" for j in range(3)] + names[3:], fps=10.0, count=6), FROZE)


def test_more_names_than_columns_beside_an_arm_that_froze():
    """One name has no numbers. The dead encoder in another recording is still found."""
    names = [f"joint_{j}_deg" for j in range(3)]
    def make(i, rng):
        u = 30.0 + 15 * np.arange(3) + 0.2 * i + np.arange(320)[:, None] * [0.05, -0.035, 0.04]
        x = u + rng.normal(0, 5e-4, u.shape)
        if i == 4:
            x[100:150] = x[100]
        if i == 3:
            x[120:220, 1] = x[120, 1]
        return x, u
    eps = takes(make, [*names, "tcp_x", "tcp_y", "tcp_z"], names)
    assert audit(eps, FROZE)
    assert {(f.code, f.episode) for f in run_audit(Dataset("mem", "mcap", "1", 20.0, eps), workers=1, video=False).findings} >= {(FROZE, 4), (DEAD, 3)}


def test_a_lost_reading_where_a_fast_wrist_turns_back():
    """350, 0, 350 degrees. The wrist hardly moves there, so 0 is far away, however fast it is elsewhere."""
    def make(i, rng):
        k = np.arange(300)
        wrist = (315 if i == 0 else 300) + 50 * np.cos(0.04 * (k - 150) + (0 if i == 4 else 0.17 * i))
        x = np.column_stack([35 + 8 * np.sin(k / 50 + i), 55 + 9 * np.cos(1.3 * k / 50 + i), wrist % 360]) + rng.normal(0, 1e-3, (300, 3))
        if i == 4:
            x[150, 2] = 0
        return x
    eps = takes(make, ["joint_1", "joint_2", "joint_6"], fps=50.0)
    found = run_audit(Dataset("mem", "mcap", "1", 50.0, eps), workers=1, video=False).findings
    assert [f.severity for f in found if f.episode == 4 and f.joint == "joint_6" and f.frames == (150, 150)] == [ERROR]


def test_a_rotation_in_degrees_is_never_read_as_radians():
    """3.17, -3.17, 3.17 degrees."""
    def make(i, rng):
        x = np.array([3.17, 0.0, 0.0]) + np.array([0.28, 0.035, 0.045]) * np.sin((np.arange(400) - 200)[:, None] * [0.02, 0.016, 0.023] + 0.15 * (i - 4))
        x += rng.normal(0, 1.5e-4, x.shape)
        if i == 4:
            x[200, 0] *= -1
        return x
    eps = takes(make, ["tcp_deg_rx", "tcp_deg_ry", "tcp_deg_rz"], fps=100.0)
    assert audit(eps, GLITCH) and GLITCH in {f.code for f in watch(eps).findings}


def test_a_rotation_vector_is_not_three_angles():
    """Two of its numbers change places. As roll, pitch and yaw near 90 degrees that would nearly be the same rotation."""
    def make(i, rng):
        v = np.array([0.8, np.pi / 2, -0.5]) + np.array([0.045, 0.015, 0.045]) * np.sin((np.arange(300) - 150)[:, None] * [0.021, 0.017, 0.026] + 0.2 * (i - 4))
        v += rng.normal(0, 1e-4, v.shape)
        if i == 4:
            v[150, [0, 2]] = v[150, [2, 0]]
        return v
    names = ["tcp_rotvec_rx", "tcp_rotvec_ry", "tcp_rotvec_rz"]
    assert {f.joint for f in audit(takes(make, names, fps=50.0), GLITCH)} == {names[0], names[2]}


def test_watch_a_quaternion_that_is_wrong_by_20_degrees_and_turned_over():
    def make(i, rng):
        half = np.radians(20 + 5 * np.sin(np.arange(300) / 40 + i)) / 2
        q = np.column_stack([np.zeros(300), np.zeros(300), np.sin(half), np.cos(half)])
        if i == 4:
            q[150] = -np.array([0, 0, np.sin(half[150] + np.radians(10)), np.cos(half[150] + np.radians(10))])
        return np.column_stack([0.4 + 0.05 * np.sin(np.arange(300)[:, None] / 30 + np.arange(3)), q])
    names = [f"tcp_{p}" for p in ("x", "y", "z", "qx", "qy", "qz", "qw")]
    assert GLITCH in {f.code for f in watch(takes(make, names, fps=30.0)).findings}


def test_the_live_line_says_when_a_camera_went_black_by_the_camera():
    """Rows of the joints are missing before it. The pictures aren't."""
    clock = np.arange(200) / 10.0
    clock[30:] += 2.0
    black = Finding("video", "video.black", ERROR, "", episode=0, frames=(50, 69), camera="top")
    assert format_one_line(black, 10.0, clock).endswith("2.0 s at 00:05")


def test_both_arms_that_lost_a_message_are_named():
    names = [f"{side}_arm_{j}" for side in ("left", "right") for j in range(6)]
    def make(i, rng):
        x = 0.9 + 0.07 * np.arange(12) + 0.18 * np.sin(np.arange(400)[:, None] / 50 * np.linspace(0.6, 1.4, 12) + 0.3 * i + np.arange(12))
        x += rng.normal(0, 2e-4, x.shape)
        if i == 4:
            x[[80, 300], :6] = x[220:222, 6:] = 0
        return x
    found = audit(takes(make, names, fps=50.0), ZERO)
    assert [f.frames for f in found] == [(80, 80), (220, 221)] and "'left_arm_0'" in found[0].message and "2 times" in found[0].message
    assert "'right_arm_0'" in found[1].message and "times" not in found[1].message


def test_other_commands_that_jump_right_after_a_stop():
    """A lift and a head have a controller of their own."""
    names = [f"joint_{j}_deg" for j in range(3)]
    def make(i, rng):
        k = np.arange(320)
        q = np.array([30.0, 45.0, 60.0]) + 0.2 * i + k[:, None] * [0.05, -0.035, 0.04]
        x, u = q + rng.normal(0, 5e-4, q.shape), np.column_stack([q, 220 + 6 * np.sin(0.03 * k + 0.2 * i), 25 + 3 * np.cos(0.025 * k + 0.3 * i)])
        if i == 4:
            x[100:150] = x[100]
            u[151:, 3:] += [75.0, 18.0]
        return x, u
    eps = takes(make, names, [*names, "lift_height_mm", "head_pan_deg"], fps=15.0)
    assert audit(eps, FROZE) and {f.joint for f in audit(eps, STEP)} == {"lift_height_mm", "head_pan_deg"}


def test_how_far_a_wrist_in_radians_jumped_that_went_round_many_times():
    names = ["joint_1_rad", "joint_2_rad", "joint_6_rad"]
    def make(i, rng):
        u = np.array([0.4, 0.9, 110.0]) + 0.002 * i + np.arange(300)[:, None] * [0.003, -0.002, 0.02]
        x = u + rng.normal(0, 1e-5, u.shape)
        if i == 4:
            x[80:180] = x[80]
        return x, u
    found = audit(takes(make, names, names, fps=50.0), FROZE)
    assert "115 degrees" in found[0].message


def test_a_joint_that_snaps_across_the_end_of_its_numbers():
    """It rests, and then makes one of its ordinary quick steps to the other side of 0 and back."""
    def make(i, rng):
        a = np.repeat(rng.choice([-9.0, 1.0], 40), 9)
        if i == 4:
            a[180:200], a[190] = 1.0, -9.0
        return np.column_stack([30 + 5 * np.sin(np.arange(360)[:, None] * [0.033, 0.041] + i), (a + rng.normal(0, 0.02, 360)) % 360])
    assert not audit(takes(make, ["joint_1_deg", "joint_2_deg", "joint_6_deg"], fps=30.0), GLITCH)


@pytest.mark.parametrize("name", ["wrist_twist.pos", "forearm_twist_position"])
def test_a_pause_of_a_wrist_that_is_called_twist(name):
    """Its command is a place."""
    names = ["shoulder.pos", "elbow.pos", name]
    def make(i, rng):
        k = np.arange(240)
        s = k - (np.clip(k - 80, 0, 19) - 10.0 * (k >= 100) if i == 3 else 0.0)
        q = np.array([30.0, 50.0, 65.0]) + 0.3 * i + s[:, None] * [0.1, -0.08, 0.07]
        x = q + rng.uniform(-0.002, 0.002, q.shape)
        if i == 3:
            x[80:100] = q[80]
        return x, q[np.minimum(k + 1, 239)]
    assert not audit(takes(make, names, names, fps=10.0, count=4), FROZE)


def test_two_lost_readings_close_together_do_not_excuse_each_other():
    def make(i, rng):
        k = np.arange(400)
        wrist = (340.05 + 0.1 * k) % 360 if i == 0 else 350 + 2 * np.sin(0.02 * (k - 200) + 0.3 * (i - 4))
        x = np.column_stack([35 + 0.02 * k + i, 55 - 0.03 * k + 0.4 * i, wrist]) + rng.uniform(-1e-3, 1e-3, (400, 3))
        if i == 4:
            x[[190, 210], 2] = 0.0
        return x
    eps = takes(make, ["shoulder_deg", "elbow_deg", "joint_6_deg"], fps=100.0)
    found = run_audit(Dataset("mem", "mcap", "1", 100.0, eps), workers=1, video=False).findings
    assert {f.frames for f in found if f.episode == 4 and f.joint == "joint_6_deg" and f.severity == ERROR} == {(190, 190), (210, 210)}


@pytest.mark.parametrize("name", ["wheel_{}_rpm", "wheel_{}", "motor_{}_rpm", "wheel_{}_spd"])
@pytest.mark.parametrize("rounds", [30, 50])
def test_a_base_that_brakes(name, rounds):
    def make(i, rng):
        r = np.arange(rounds)
        speed = np.where(r < 14, 20 + 3 * (13 - r), 28 + 3 * (r - 16)) + 0.2 * i
        wheels = speed[:, None] + rng.uniform(-0.04, 0.04, (rounds, 4))
        wheels[14:16] = 0.0
        return np.column_stack([np.repeat(wheels, 3, axis=0), 24 + 0.04 * np.sin(np.arange(3 * rounds) / 13 + i) + rng.normal(0, 0.002, 3 * rounds)])
    assert not audit(takes(make, [*(name.format(j) for j in range(4)), "battery_v"], fps=15.0, count=4), ZERO)


@pytest.mark.parametrize("names", [["valve_{}"], ["dq[{}]", "valve_{}"], ["DO_{}"], ["relay_{}"]])
@pytest.mark.parametrize("on", [1.0, 255.0])
def test_four_outputs_that_switch_off_together(names, on):
    def make(i, rng):
        phase = 0.02 * np.arange(400)[:, None] + np.arange(6) + 0.3 * i
        q, dq, valves = 1.6 + 0.2 * np.sin(phase), 0.2 * np.cos(phase), np.full((400, 4), on)
        valves[180 + 5 * i: 188 + 5 * i] = 0.0
        return np.column_stack([q, *([dq] if len(names) > 1 else []), valves]) + 0.0
    called = [n.format(j) for n, count in zip(["q[{}]", *names], [6, *([6] if len(names) > 1 else []), 4], strict=True) for j in range(count)]
    assert not audit(takes(make, called, fps=50.0, count=4), ZERO)


def test_watch_a_gripper_that_is_given_by_its_number():
    """It holds a cup. Its name doesn't say that it is a gripper, but the person did."""
    told = ["qpos[0]", "effort[0]"]
    def make(i, rng):
        k = np.arange(240)
        target = 40 - 30 * (np.clip((k - 40) / 40, 0, 1) - np.clip((k - 140) / 40, 0, 1))
        jaw = np.maximum(target, 23.4 + 0.2 * i)
        return np.column_stack([0.3 + 0.25 * (jaw - target) + rng.normal(0, 3e-3, 240), 0.15 + 0.04 * (jaw - target) + rng.normal(0, 1e-3, 240), jaw]), \
            np.column_stack([target, np.full(240, 5.0)])
    names = ["force_N", "motor_current", "qpos[0]"]
    live = StreamingMonitor(fps=50.0, joint_names=names, gripper_names=["2"], action_names=told)
    for e in takes(make, names, told, fps=50.0, count=4):
        live.reset(e.index)
        for r in range(e.length):
            live.push_frame(e.t[r], state=e.state[r], action=e.action[r])
        assert DEAD not in {f.code for f in live.findings}


def test_a_quick_move_past_180_while_it_is_still():
    def make(i, rng):
        t = np.arange(300) - 150
        a = 179 + 3 * np.sin(0.2 * np.sign(t) * np.maximum(np.abs(t) - 8, 0) + 0.1 * (i - 3))
        if i == 3:
            a[150] += 2.4
        return np.column_stack([(a + 180) % 360 - 180, a]) + rng.uniform(-2e-3, 2e-3, (300, 2))
    assert not audit(takes(make, ["joint_6_deg", "motor_6_unwrapped_deg"], fps=10.0, count=4), GLITCH)


@pytest.mark.parametrize("name, middle, way, lost", [("lift_height_mm", 345.0, 14.95, 0.0), ("elbow_flex.pos", 85.0, 14.95, -100.0), ("elbow_flex.pos", 85.0, 14.5, -100.0)])
def test_a_lost_reading_near_the_end_of_the_numbers(name, middle, way, lost):
    """359.95, 0, 359.95 mm, or 99.95, -100, 99.95 in the unit of LeRobot. That row alone is no proof that it is an angle."""
    def make(i, rng):
        k = np.arange(400)
        x = np.column_stack([middle + way * np.cos(0.02 * (k - 180)), 15 + 0.04 * k]) + rng.uniform(-1e-3, 1e-3, (400, 2))
        x[180, 0] = lost
        return x
    eps = takes(make, [name, "shoulder_deg"], fps=50.0, count=1)
    found = run_audit(Dataset("mem", "mcap", "1", 50.0, eps), workers=1, video=False).findings
    assert [f.severity for f in found if f.joint == name and f.code.startswith("spikes.")] == [ERROR]


def test_one_wrong_sign_in_a_rotation_near_half_a_turn():
    """The way there would do as a rotation vector and the way back as three angles, but it is one or the other."""
    def make(i, rng):
        phase = 0.1 * (np.arange(300) - 150) + 0.4 * (i - 3)
        x = np.column_stack([np.full(300, 0.108), np.full(300, 0.005), 3.12 - 0.6 * np.sin(phase)]) + rng.uniform(-1e-5, 1e-5, (300, 3))
        if i == 3:
            x[150, 2] *= -1
        return x
    assert [f.frames for f in audit(takes(make, ["tcp_rx", "tcp_ry", "tcp_rz"], fps=15.0, count=4), GLITCH) if f.joint == "tcp_rz"] == [(150, 150)]


def test_watch_a_gripper_by_number_whose_command_runs_the_other_way():
    """The command says how far closed and the reading how far open. A number tells which column it is, not which way it runs."""
    names = [f"qpos[{j}]" for j in range(4)]
    def make(i, rng):
        k = np.arange(400)
        q = 0.5 + 0.2 * np.sin(k[:, None] / 30 + np.arange(3) + i)
        close = np.clip(5 * np.sin(k / 40 + i), 0, 1)
        return np.column_stack([q + rng.normal(0, 1e-4, q.shape), 0.08 * (1 - close) + rng.normal(0, 1e-5, 400)]), np.column_stack([q, close])
    live = StreamingMonitor(fps=30.0, joint_names=names, gripper_names=["3"], action_names=names)
    for e in takes(make, names, names, fps=30.0):
        live.reset(e.index)
        for r in range(e.length):
            live.push_frame(e.t[r], state=e.state[r], action=e.action[r])
        assert not [f for f in live.findings if f.severity == ERROR]


@pytest.mark.parametrize("digits", [0, 1, 2])
def test_a_wrist_that_touches_the_start_of_its_numbers(digits):
    """359.9, 0.0, 359.9 degrees from an encoder that counts in steps of 0.1."""
    def make(i, rng):
        k = np.arange(300)
        a = 330 + (i + 1) * (30 / 5) * np.cos(0.04 * (k - 150))
        if i == 4:
            a = np.minimum(330 + 30 * np.cos(0.04 * (k - 150)), 360 - 10.0 ** -digits)
            a[150] = 360.0
        return np.column_stack([30 + 5 * np.sin(k[:, None] * [0.033, 0.041] + i), np.round(a, digits) % 360])
    def low(i, rng):
        x = make(i, rng)
        x[:20, 2] = np.linspace(2, 40, 20).round(digits)      # it goes round once, before the arm moves
        return x
    eps = takes(low, ["joint_1_deg", "joint_2_deg", "joint_6_deg"], fps=30.0)
    found = run_audit(Dataset("mem", "mcap", "1", 30.0, eps), workers=1, video=False).findings
    assert not [f for f in found if f.episode == 4 and f.severity == ERROR and f.frames == (150, 150)]


def test_a_reading_that_is_cut_off_at_both_ends_does_not_go_round():
    """From one end of the numbers exactly to the other is what a cut-off reading does."""
    def make(i, rng):
        k = np.arange(300)
        z = 2.5 * np.sin(0.05 * k + i) + rng.normal(0, 0.01, 300)
        if i == 4:
            z = 2.8 + 0.5 * np.sin(0.05 * k) + rng.normal(0, 0.01, 300)
            z[150] = -9
        return np.column_stack([0.5 + 0.1 * np.sin(k[:, None] * [0.033, 0.041] + i), np.clip(z, -np.pi, np.pi)])
    eps = takes(make, ["joint_1", "joint_2", "joint_6"], fps=30.0)
    from lampic.checks.kinematics import _turning
    ds = Dataset("mem", "mcap", "1", 30.0, eps)
    assert (np.abs(np.diff(eps[4].state[:, 2])) == 2 * np.pi).any()
    assert not _turning(ds, "observation.state")


def test_four_motors_that_get_no_power():
    def make(i, rng):
        k = np.arange(300)
        x = np.column_stack([90 + 20 * np.sin(k[:, None] / 40 + np.arange(4) + i), 24 + 0.04 * np.sin(k / 13 + i)]) + rng.normal(0, 0.01, (300, 5))
        x[150:156, :4] = 0
        return x
    assert not audit(takes(make, [*(f"motor_{j}_pwm" for j in range(4)), "battery_v"], fps=30.0), ZERO)
