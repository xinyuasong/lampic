"""Two false alarms on good recordings: a hand that turns slower than its command, and open fingers that read exactly 0.
What they resemble, a sign that is wrong and a reading that is lost, is still an error."""
import numpy as np
import pytest

from lampic.engine import run_audit
from lampic.schema import Dataset, Episode

S, A, FPS = "observation.state", "action", 30.0
POSE = ["arm_x", "arm_y", "arm_z", *(f"arm_r{i}" for i in range(1, 7))]
FINGERS = ["hip_joint.q", "elbow_joint.q", "index_proximal_joint.q", "middle_proximal_joint.q"]      # the hip has no command
TOLD = ["elbow_joint.q_des", "index_proximal_joint.q_des", "middle_proximal_joint.q_des"]


def audit(pairs, names, commands=None):
    eps = [Episode(i, FPS, np.arange(len(x)) / FPS, np.arange(len(x)), {S: x, A: u}, {S: names, A: commands or names}, [])
           for i, (x, u) in enumerate(pairs)]
    return run_audit(Dataset("mem", "mcap", "1", FPS, eps), workers=1).findings


def held(found, code):
    return sorted({f.episode for f in found if f.code == code and f.severity == "error"})


def turned(yaw, pitch):
    """The first two columns of the rotation: 6 numbers, the way many arms write the pose of the hand."""
    c, s, p, q = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    return np.column_stack([c * p, s * p, -q, -s, c, 0 * c])


def smooth(rng, n, step, size):
    return np.interp(np.arange(n), np.arange(0, n + step, step), rng.uniform(-size, size, n // step + 2)[: len(np.arange(0, n + step, step))])


def hand(seed, slow_from=None):
    """A hand that follows its command within 3 frames. From SLOW_FROM on it turns far behind, while the command turns back."""
    rng, n = np.random.default_rng(seed), 900
    want = np.column_stack([smooth(rng, n, 45, s) for s in (0.3, 0.3, 0.3, 0.9, 0.5)])
    have = want.copy()
    for t in range(1, n):
        quick = 0.045 if slow_from is not None and slow_from <= t < slow_from + 240 else 0.4
        have[t] = have[t - 1] + np.array([0.4, 0.4, 0.4, quick, quick]) * (want[t] - have[t - 1])
    pose = [np.column_stack([v[:, :3], turned(v[:, 3], v[:, 4])]) for v in (have, want)]
    return pose[0] + rng.normal(0, 1e-4, pose[0].shape), pose[1]


def test_a_hand_that_turns_slower_than_its_command_has_no_wrong_sign():
    pairs = [hand(i, slow_from=300 if i % 2 else None) for i in range(12)]
    assert held(audit(pairs, POSE), "sign.inverted") == []


@pytest.mark.parametrize("columns", [[4], [3, 6], [3, 4, 5]])
@pytest.mark.parametrize("rows", [slice(300, 620), slice(None)])
def test_a_wrong_sign_in_the_rotation_is_still_found(columns, rows):
    pairs = [hand(i) for i in range(12)]
    for i in (3, 7):
        pairs[i][1][rows, columns] *= -1
    assert held(audit(pairs, POSE), "sign.inverted") == [3, 7]


def grasp(seed):
    """The fingers rest at exactly 0, close on something and open again. They are quick: the first reading beside a 0 is
    already far from it."""
    rng, n = np.random.default_rng(seed), 600
    a, b = int(rng.integers(60, 160)), int(rng.integers(360, 500))
    told, x = np.zeros(n), np.zeros(n)
    told[a:b] = 0.7
    for t in range(1, n):
        x[t] = x[t - 1] + 0.25 * (min(told[t], 0.3) - x[t - 1])
    x[x < 0.06] = 0.0
    elbow = 0.5 + 0.3 * np.sin(np.arange(n) / 40 + seed) + rng.normal(0, 1e-3, n)
    hip = 0.2 * np.cos(np.arange(n) / 70 + seed) + rng.normal(0, 1e-3, n)
    return np.column_stack([hip, elbow, x, x * 1.04]), np.column_stack([elbow, told, told * 1.04])


def test_open_fingers_that_read_0_where_they_are_told_to_be_at_0():
    assert held(audit([grasp(i) for i in range(10)], FINGERS, TOLD), "integrity.stuck_zero") == []


def test_a_finger_reading_that_is_lost_in_a_grasp_is_still_an_error():
    pairs = [grasp(i) for i in range(10)]
    for i in (2, 5):
        pairs[i][0][220:280, 3] = 0.0
    found = [f for f in audit(pairs, FINGERS, TOLD) if f.code == "integrity.stuck_zero"]
    assert [(f.episode, f.joint, f.frames) for f in found] == [(i, "middle_proximal_joint.q", (220, 279)) for i in (2, 5)]


def test_a_command_that_is_0_all_the_time_proves_nothing():
    """A column that was never filled says 0 in every grasp too."""
    pairs = [(x, u * [1, 0, 0]) for x, u in (grasp(i) for i in range(10))]
    pairs[4][0][220:280, 3] = 0.0
    assert 4 in held(audit(pairs, FINGERS, TOLD), "integrity.stuck_zero")
