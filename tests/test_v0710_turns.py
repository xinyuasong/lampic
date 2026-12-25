"""An angle that goes once round and is back a moment later, beside a reading that really jumps."""
import numpy as np
import pytest

from lampic.engine import run_audit
from lampic.live.stream import StreamingMonitor
from lampic.schema import Dataset, Episode

S, A = "observation.state", "action"
NAMES = [f"arm.pose_{i}" for i in range(6)]       # the last three are angles, and nothing says so
FULL = {"radians": 2 * np.pi, "degrees": 360.0}


def spikes(change, unit="radians", from_zero=False, n=300, names=NAMES):
    """A hand in 4 recordings, whose roll moves about a little below the place where its numbers start again: half a turn,
    or a full one when they count FROM_ZERO. CHANGE does something to the roll of recording 1."""
    full, eps = FULL[unit], []
    for i in range(4):
        rng, t = np.random.default_rng(i), np.arange(n) / 30.0
        x = 0.3 * np.sin(t[:, None] * np.linspace(0.6, 1.4, 6) + i) + rng.normal(0, 1e-4, (n, 6))
        x[:, 3] = full * ((1.0 if from_zero else 0.5) - 0.12 + 0.1 * np.sin(0.9 * t + i) + rng.normal(0, 1e-5, n))
        if i == 1:
            change(x[:, 3], full)
        eps.append(Episode(i, 30.0, t, np.arange(n), {S: x, A: x.copy()}, {S: names, A: names}, []))
    found = run_audit(Dataset("mem", "mcap", "1", 30.0, eps), workers=1).findings
    return sorted({(f.code, f.severity) for f in found if f.code.startswith("spikes.") and f.episode == 1}), found


def round_and_back(rows, past=0.002):
    """The hand turns a little past that place for some ROWS and comes back."""
    def change(roll, full):
        edge = np.max(np.abs(roll)) > 0.7 * full
        k = int(np.argmax(roll[20:-20])) + 20
        top = full if edge else full / 2
        roll[k - 3: k + rows + 3] = top - past * full
        roll[k: k + rows] = top + past * full - full
    return change


@pytest.mark.parametrize("unit", ["radians", "degrees"])
@pytest.mark.parametrize("from_zero", [False, True])
@pytest.mark.parametrize("rows", [1, 2, 3])
def test_once_round_and_back_is_the_same_place(unit, from_zero, rows):
    seen, found = spikes(round_and_back(rows), unit, from_zero)
    assert seen == [("spikes.step", "warn")]
    text = next(f.message for f in found if f.code == "spikes.step" and f.episode == 1)
    assert "full turn" in text and "without returning" not in text


def test_the_pose_of_a_hand_turns_too():
    assert spikes(round_and_back(1), names=[f"hand.pose_{i}" for i in range(6)])[0] == [("spikes.step", "warn")]


def test_a_speed_does_not_turn():
    """A speed may lie between -180 and 180 as well, but 179 and -179 degrees a second are not the same."""
    assert ("spikes.glitch", "error") in spikes(round_and_back(1), "degrees", names=[f"arm.vel_{i}" for i in range(6)])[0]


def test_turns_with_and_without_a_way_back_are_one_finding():
    def change(roll, full):
        round_and_back(1)(roll, full)
        roll[200:] = np.where(roll[200:] > 0, roll[200:] * 0.02 - 0.49 * full, roll[200:])
        roll[190:200] = 0.49 * full
    _, found = spikes(change)
    assert len([f for f in found if f.code.startswith("spikes.") and f.episode == 1 and f.message.startswith(S)]) == 1


@pytest.mark.parametrize("unit", ["radians", "degrees"])
@pytest.mark.parametrize("by", [-0.3, -0.45, -0.8, 0.4, -1.0])
def test_a_reading_that_jumps_is_still_a_glitch(unit, by):
    """Also by a full turn, when the roll is nowhere near the place where its numbers start again."""
    def change(roll, full):
        k = int(np.argmin(roll[20:-20])) + 20
        roll[k: k + 2] += by * full
    seen, _ = spikes(change, unit)
    assert ("spikes.glitch", "error") in seen


def test_a_glitch_beside_the_place_where_the_numbers_start_again():
    """The roll reads -2.3 for a moment when it is at 3.1: that is no turn, it is 0.9 rad away."""
    def change(roll, full):
        k = int(np.argmax(roll[20:-20])) + 20
        roll[k: k + 2] = -2.3
    seen, _ = spikes(change)
    assert ("spikes.glitch", "error") in seen


def test_a_turn_does_not_hide_a_glitch_in_the_same_recording():
    def change(roll, full):
        round_and_back(1)(roll, full)
        roll[250] -= 0.4 * full
    seen, _ = spikes(change)
    assert ("spikes.glitch", "error") in seen


MOTORS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "jaw_side"]


@pytest.mark.parametrize("names, unit", [(MOTORS, "degrees"), ([f"arm.tcp_{p}" for p in ("rx", "ry", "rz", "x", "y", "z")], "degrees"),
                                         ([f"arm.pose_{i}" for i in (3, 4, 5, 0, 1, 2)], "degrees")])
def test_a_lost_reading_of_something_that_never_turns_round_is_a_glitch(names, unit):
    """A motor at 176 degrees that reads -180 for a moment, and a place in millimetres."""
    def change(x, full):
        k = int(np.argmax(x[20:-20])) + 20
        x[k - 3: k + 4] = 0.49 * full
        x[k] = -full / 2
    assert ("spikes.glitch", "error") in spikes(change, unit, names=names)[0]


def test_a_motor_that_goes_round_elsewhere_can_be_back_at_once_too():
    def change(roll, full):
        round_and_back(1)(roll, full)
        turning = np.linspace(0.46, 0.56, 60) * full
        roll[-70:-10] = np.where(turning > full / 2, turning - full, turning)
        roll[-10:] = roll[-11]
    seen, _ = spikes(change, names=MOTORS)
    assert seen == [("spikes.step", "warn")]


def test_a_turn_is_said_beside_another_jump():
    """The other jump is one that a command centred on 0 makes, and nothing is said about it."""
    def change(roll, full):
        t = np.arange(len(roll)) / 30.0
        roll[:] = 0.19 * full * np.sin(1.3 * t)
        roll[100:140] = 0.487 * full
        roll[[80, 81, 82]] = roll[80]
        roll[80:100] = np.linspace(roll[80], 0.487 * full, 20)
        roll[120:122] = -0.497 * full
        roll[140:180] = np.linspace(-0.45 * full, 0, 40)
    _, found = spikes(change)
    for feat in (S, A):
        assert any("full turn" in f.message for f in found if f.episode == 1 and f.code == "spikes.step" and f.message.startswith(feat)), feat


def test_a_lost_reading_near_the_place_where_the_numbers_start_again():
    """A joint that turns round elsewhere stands still at 158 degrees, and reads -180 for one row: 22 degrees away."""
    def change(roll, full):
        turning = np.linspace(0.46, 0.56, 60) * full
        roll[-70:-10] = np.where(turning > full / 2, turning - full, turning)
        roll[-10:] = roll[-11]
        roll[60:120] = 158.0 + np.random.default_rng(0).normal(0, 0.01, 60)
        roll[90] = -180.0
    seen, _ = spikes(change, "degrees", names=MOTORS)
    assert ("spikes.glitch", "error") in seen


@pytest.mark.parametrize("names, col", [(MOTORS, 4), (["main_" + n for n in MOTORS], 4), ([n + ".pos" for n in MOTORS], 4),
                                        (["left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
                                          "left_wrist_roll_joint", "waist_yaw_joint"], 1)])
def test_a_motor_called_roll_is_looked_at_like_any_other(names, col):
    n, eps = 300, []
    for i in range(4):
        rng, t = np.random.default_rng(i), np.arange(n) / 30.0
        x = 40 * np.sin(t[:, None] * np.linspace(0.6, 1.4, 6) + i) + rng.normal(0, 1e-2, (n, 6))
        if i == 1:
            x[150, col] += 45.0
        eps.append(Episode(i, 30.0, t, np.arange(n), {S: x, A: np.concatenate([x[2:], x[-2:]])}, {S: names, A: names}, []))
    found = run_audit(Dataset("mem", "mcap", "1", 30.0, eps), workers=1).findings
    assert ("spikes.glitch", names[col]) in {(f.code, f.joint) for f in found if f.message.startswith(S)}


def test_the_roll_of_a_wrist_that_has_a_place_is_no_motor():
    from lampic.checks._util import orientation_channels
    names = [f"left_wrist_{p}" for p in ("x", "y", "z", "roll", "pitch", "yaw")]
    assert orientation_channels(np.zeros((10, 6)), names) == {3, 4, 5}
    assert orientation_channels(np.zeros((10, 3)), ["roll", "ee_pitch", "tcp.yaw"]) == {0, 1, 2}


@pytest.mark.parametrize("unit", ["radians", "degrees"])
def test_a_wrong_row_of_an_angle_that_goes_round_all_the_time(unit):
    full, eps = FULL[unit], []
    for i in range(4):
        rng, t = np.random.default_rng(i), np.arange(400) / 30.0
        x = 0.3 * np.sin(t[:, None] * np.linspace(0.6, 1.4, 6) + i) + rng.normal(0, 1e-4, (400, 6))
        roll = full * (0.5 + 0.02 * np.sin(6 * t + i))      # through the end of its numbers twice a second
        x[:, 3] = np.where(roll > full / 2, roll - full, roll)
        if i == 1:
            x[222, 3] -= np.sign(x[222, 3]) * full / 4
        eps.append(Episode(i, 30.0, t, np.arange(400), {S: x, A: x.copy()}, {S: NAMES, A: NAMES}, []))
    found = [f for f in run_audit(Dataset("mem", "mcap", "1", 30.0, eps), workers=1).findings if f.code.startswith("spikes.")]
    assert {(f.code, f.episode, f.frames) for f in found} == {("spikes.glitch", 1, (222, 222))}


def flips(turn, names, rows=1):
    """The hand hardly moves. In one recording its rotation is written the other way for ROWS rows."""
    eps = []
    for i in range(4):
        rng, t = np.random.default_rng(i), np.arange(300) / 30.0
        x = np.column_stack([0.4 + 0.1 * np.sin(t[:, None] * [0.7, 0.9, 1.1] + i), turn(0.03 * np.sin(t[:, None] * [0.5, 0.8, 0.6] + i), False)])
        x += rng.normal(0, 1e-4, x.shape)
        if i == 1:
            x[150:150 + rows, 3:] = turn(0.03 * np.sin(t[:, None] * [0.5, 0.8, 0.6] + i), True)[150:150 + rows]
        eps.append(Episode(i, 30.0, t, np.arange(300), {S: x, A: np.concatenate([x[2:], x[-2:]])}, {S: names, A: names}, []))
    return [f for f in run_audit(Dataset("mem", "mcap", "1", 30.0, eps), workers=1).findings if f.code.startswith("spikes.") and f.severity != "info"]


@pytest.mark.parametrize("rows", [1, 3])
def test_a_rotation_vector_that_is_written_the_other_way_for_a_moment(rows):
    def turn(small, other):
        v = np.array([0.94, 0.25, 0.23]) * (np.pi - 0.02) + small
        size = np.linalg.norm(v, axis=1, keepdims=True)
        return v * (1 - 2 * np.pi / size) if other else v
    names = [f"tcp_{n}" for n in ("x", "y", "z", "rx", "ry", "rz")]
    found = flips(turn, names, rows)
    assert {(f.code, f.severity) for f in found} == {("spikes.step", "warn")}
    assert all("same rotation" in f.message for f in found)


def test_two_angles_that_turn_about_other_angles():
    """With the middle one at 90 degrees only the sum of the other two counts."""
    def turn(small, other):
        return np.array([0.4, np.pi / 2 - 0.05, 0.3]) + 0.5 * small + (np.array([1.2, 0.0, 1.2]) if other else 0.0)
    assert not [f for f in flips(turn, [f"tcp_{n}" for n in ("x", "y", "z", "rx", "ry", "rz")]) if f.severity == "error"]


def test_the_other_way_to_write_three_angles():
    """Half a turn more in the first and the last one, and the middle one mirrored. That happens at any angle, not only near 90 degrees."""
    def turn(small, other):
        v = np.array([0.4, 0.5, 0.3]) + small
        return np.column_stack([v[:, 0] - np.pi, np.pi - v[:, 1], v[:, 2] - np.pi]) if other else v
    found = flips(turn, [f"tcp_{n}" for n in ("x", "y", "z", "rx", "ry", "rz")])
    assert {f.severity for f in found} == {"warn"}
    assert all("same rotation" in f.message and "90 degrees" not in f.message for f in found)


@pytest.mark.parametrize("wrong", [[0.0, -2.92, 0.0], [0.0, 0.27, 0.0]])
def test_a_wrong_middle_angle_near_90_degrees_is_another_rotation(wrong):
    """Its sign is turned over, or it alone is off by 15 degrees. The two angles beside it say nothing about that."""
    def turn(small, other):
        return np.array([0.4, 1.44, 0.3]) + 0.5 * small + (np.array(wrong) if other else 0.0)
    assert "error" in {f.severity for f in flips(turn, [f"tcp_{n}" for n in ("x", "y", "z", "rx", "ry", "rz")])}


def test_a_hand_that_passes_straight_up():
    """The middle angle goes to 90 degrees and on, while the other two turn a lot. The hand itself turns by a few degrees. (Real)"""
    from lampic.checks.kinematics import _other_angles
    rows = np.array([[0.898, 1.561, 0.966], [2.353, 1.566, 2.41], [-3.106, 1.555, -3.06], [3.082, 1.517, 3.086]])
    assert all(_other_angles(a, b) for a, b in zip(rows[:-1], rows[1:], strict=True))


@pytest.mark.parametrize("a, b", [([0.4, 0.2, 0.3], [0.4, 0.2, 0.5]), ([0.4, 1.5, 0.3], [0.4, -1.5, 0.3]), ([0.4, 1.56, 0.3], [0.4, 1.56, 0.6]),
                                  ([0.4, 1.44, 0.3], [0.4, 1.71, 0.3]), ([0.1, 0.0, 0.0], [0.1, 0.16, 0.0])])
def test_another_rotation_is_never_called_the_same(a, b):
    from lampic.checks.kinematics import _other_angles
    assert not _other_angles(np.array(a), np.array(b))


def test_a_rotation_that_really_jumps_is_still_a_glitch():
    def turn(small, other):
        return np.array([0.4, 0.2, 0.3]) + small + (np.array([1.2, 0.4, 1.2]) if other else 0.0)
    assert "error" in {f.severity for f in flips(turn, [f"tcp_{n}" for n in ("x", "y", "z", "rx", "ry", "rz")])}


@pytest.mark.parametrize("names, angles", [
    (["left_wrist_pos_x", "left_wrist_pos_y", "left_wrist_pos_z", "left_wrist_roll", "left_wrist_pitch", "left_wrist_yaw"], {3, 4, 5}),
    (["wrist.position.x", "wrist.position.y", "wrist.position.z", "wrist.roll", "wrist.pitch", "wrist.yaw"], {3, 4, 5}),
    (["wrist_px", "wrist_py", "wrist_pz", "wrist_roll", "wrist_pitch", "wrist_yaw"], {3, 4, 5}),
    (["left_wrist_tx", "left_wrist_ty", "left_wrist_tz", "left_wrist_roll", "left_wrist_pitch", "left_wrist_yaw"], {3, 4, 5}),
    (["torso_roll", "torso_pitch", "torso_yaw", "head_yaw"], {0, 1, 2, 3}),
    (["left_shoulder_pitch", "waist_yaw_joint", "wrist_roll.pos", "elbow_roll"], set()),
])
def test_which_angles_are_motors(names, angles):
    from lampic.checks._util import orientation_channels
    assert orientation_channels(np.zeros((10, len(names))), names) == angles


def test_an_encoder_from_0_to_360_that_touches_0():
    """359.99, 0.00, 359.99 degrees is one place, not a reading that was lost."""
    eps = []
    for i in range(7):
        k, rng = np.arange(300), np.random.default_rng(200 + i)
        q = 35 + 8 * np.sin(k[:, None] / 20 * [0.6, 0.8, 1.1] + i) + rng.normal(0, 3e-3, (300, 3))
        a = 360 - 0.01 * (k - 150) ** 2 if i == 6 else 349.93 + 0.13 * k + 0.07 * i
        x = np.column_stack([q, np.round(a + rng.uniform(-1e-3, 1e-3, 300), 2) % 360])
        if i == 5:
            x[60, 0] = 0.0
        eps.append(Episode(i, 20.0, k / 20, k, {S: x}, {S: ["shoulder", "elbow", "wrist_flex", "wrist_roll"]}, []))
    found = run_audit(Dataset("mem", "mcap", "1", 20.0, eps), workers=1, video=False).findings
    assert {(f.episode, f.joint) for f in found if f.code in ("spikes.zero_dropout", "spikes.glitch")} == {(5, "shoulder")}


def test_a_rotation_vector_in_degrees_that_is_wrong_for_a_row():
    """44 degrees are no seven full turns."""
    names = ["tcp_x", "tcp_y", "tcp_z", "tcp_deg_rx", "tcp_deg_ry", "tcp_deg_rz"]
    eps, t, live = [], np.arange(300) / 30, StreamingMonitor(fps=30.0, joint_names=names)
    for i in range(6):
        xyz = [0.4, 0.2, 0.3] + 0.03 * np.sin(t[:, None] * [0.7, 0.9, 1.1] + 0.2 * i)
        x = np.column_stack([xyz, 0.06 * np.sin(0.5 * t + i), 0.06 * np.cos(0.6 * t + i), 12 + 0.45 * np.sin(0.8 * t + 0.2 * i)])
        x += np.random.default_rng(i).normal(0, 2e-4, x.shape)
        if i == 5:
            x[150, 5] += 44
        eps.append(Episode(i, 30.0, t, np.arange(300), {S: x}, {S: names}, []))
        live.reset(i)
        for j in range(300):
            live.push_frame(t[j], state=x[j])
    found = run_audit(Dataset("mem", "mcap", "1", 30.0, eps), workers=1, video=False).findings
    for said in (found, live.findings):
        assert {(f.episode, f.joint) for f in said if f.code == "spikes.glitch"} == {(5, "tcp_deg_rz")}


@pytest.mark.parametrize("what", ["dq", "vel", "tau_est", "torque", "effort", "current"])
def test_the_speed_of_a_motor_called_roll_swings_when_something_is_touched(what):
    """left_hip_roll_joint.dq is no angle. Its angle beside it stays smooth."""
    joints, eps = [f"left_{n}_joint" for n in ("hip_pitch", "hip_roll", "hip_yaw", "ankle_roll", "wrist_roll", "wrist_yaw")], []
    for i in range(4):
        rng, t = np.random.default_rng(i), np.arange(600) / 30
        q = 0.3 * np.sin(t[:, None] * np.linspace(0.7, 1.9, 6) + i)
        v = np.gradient(q, t, axis=0) + rng.normal(0, 0.02, q.shape)
        v[rng.integers(50, 550, 3)] += [2.0, -3.0, 2.5, 3.0, -2.0, 2.5]
        names = [f"{j}.q" for j in joints]
        eps.append(Episode(i, 30.0, t, np.arange(600), {S: np.hstack([q, v]), A: q}, {S: names + [f"{j}.{what}" for j in joints], A: names}, []))
    found = run_audit(Dataset("mem", "mcap", "1", 30.0, eps), workers=1).findings
    assert not [f for f in found if f.code.startswith("spikes.") and f.severity == "error"]


def test_a_wrist_that_goes_round_in_the_unit_of_lerobot():
    """A full turn is -100 to 100 there. The wrist goes past the end of its numbers in some recordings, and wavers there in the last."""
    names = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]
    eps = []
    for i in range(5):
        rng, t = np.random.default_rng(i), np.arange(600) / 30
        x = 40 * np.sin(t[:, None] * np.linspace(0.5, 1.1, 6) + i) + rng.normal(0, 0.03, (600, 6))
        x[:, 4] += 80 if i == 3 else 58
        if i == 4:
            x[300:310, 4] = [99.8, 99.9, 100.1, 99.9, 100.0, 100.2, 100.3, 99.9, 99.8, 99.8]
            x[270:300, 4], x[310:340, 4] = np.linspace(x[269, 4], 99.8, 30), np.linspace(99.8, x[340, 4], 30)
            x[100, 1] += 70
        x[:, 4] = (x[:, 4] + 100) % 200 - 100
        eps.append(Episode(i, 30.0, t, np.arange(600), {S: x, A: x.copy()}, {S: names, A: names}, []))
    found = run_audit(Dataset("mem", "mcap", "1", 30.0, eps), workers=1).findings
    assert {f.joint for f in found if f.code == "spikes.glitch"} == {"shoulder_lift.pos"}


def test_watch_an_elbow_that_reads_a_full_turn_too_much():
    """Near 0 as well: it was below 0 before, so its numbers don't go from 0 to 360."""
    live = StreamingMonitor(fps=30.0, joint_names=["elbow", "wrist"])
    live.reset(0)
    t = np.arange(80) / 30
    x = np.column_stack([-12 * np.sin(1.3 * t), 30 * np.cos(t)]) + np.random.default_rng(0).normal(0, 0.02, (80, 2))
    x[74, 0] += 360
    for j in range(80):
        live.push_frame(t[j], state=x[j])
    assert abs(x[73, 0]) < 3 and x[:73, 0].min() < -5
    assert "elbow" in {f.joint for f in live.findings if f.code == "spikes.glitch"}
