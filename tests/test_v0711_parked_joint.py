"""A joint that is parked in every episode. Its command wanders a little, the servo is too weak to follow by so little, and
beside what the joint ever does in this dataset that looks like far. Seen on a small arm whose wrist roll stands at the end
of its range: 37 of 71 good episodes were held back."""
import numpy as np

from lampic.engine import run_audit
from lampic.schema import Dataset, Episode

S, FPS, N = "observation.state", 30, 300
NAMES = [f"{s}_{j}.pos" for s in ("left", "right") for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")]
ROLL = NAMES.index("right_wrist_roll.pos")


def episode(i, size=1.5, dead=None):
    """SIZE: how far the command of the parked joint goes in the second half, while its reading stays. DEAD: a joint that
    really moves, whose reading stops."""
    t = np.arange(N) / FPS
    cmd = np.stack([60 * np.sin((0.5 + 0.1 * k) * t + i + k) for k in range(len(NAMES))], axis=1)
    cmd[:, [5, 11]] = 20 + 15 * np.sin(0.9 * t + i)[:, None]
    r = np.random.default_rng(i)
    cmd[:, ROLL] = 99.5 + np.where(t > 5, -size, 0)
    q = np.vstack([cmd[:1], cmd[:-1]]) + r.normal(0, 0.05, cmd.shape)
    q[:, ROLL] = 99.1 + 0.2 * (i % 4) + 0.05 * np.ceil(8 * np.clip(1 - t / 2, 0, 1))    # rests a little elsewhere each time
    if dead is not None:
        q[150:, dead] = q[150, dead]
    return Episode(i, FPS, t, np.arange(N), {S: q, "action": cmd}, {S: NAMES, "action": NAMES}, [])


def stuck(eps):
    found = run_audit(Dataset("mem", "lerobot", "v3.0", FPS, eps), video=False).findings
    assert not [f.message for f in found if f.code.endswith("check_failed")]
    return {(f.episode, f.joint, f.code.split(".")[1]) for f in found if f.code in ("integrity.frozen_encoder", "integrity.at_limit")}


def held(eps):
    """The same, but only what keeps an episode out of the training."""
    return {f.episode for f in run_audit(Dataset("mem", "lerobot", "v3.0", FPS, eps), video=False).findings if f.severity == "error"}


def test_a_parked_joint_that_gives_way_a_little_is_a_warning():
    eps = [episode(i) for i in range(8)]
    assert stuck(eps) == {(i, "right_wrist_roll.pos", "at_limit") for i in range(8)}
    assert not held(eps)


def test_a_joint_that_makes_small_moves_and_then_stands_still_is_not_parked():
    """It goes 4 degrees where the others go 120, its reading stops for 2 s and then jumps by a degree to where it is."""
    def small(i):
        ep = episode(i)
        cmd = 11 + 2 * np.sin(0.9 * ep.t + i)
        q = np.r_[cmd[:1], cmd[:-1]]
        if i == 7:
            q[60:120] = q[60]
        ep.signals["action"][:, ROLL], ep.signals[S][:, ROLL] = cmd, q
        return ep
    eps = [small(i) for i in range(8)]
    assert stuck(eps) == {(7, "right_wrist_roll.pos", "frozen_encoder")} and held(eps) == {7}


def test_jaws_in_meters_beside_joints_in_degrees_are_no_parked_joint():
    """They move by 3 cm, all they can. When their sensor dies it is named, whatever the joints beside them do."""
    def jaws(i):
        ep = episode(i)
        t = ep.t
        cmd = 0.015 + 0.015 * np.sin(0.9 * t + i)
        q = np.r_[cmd[:1], cmd[:-1]]
        if i == 7:
            q[150:] = q[150]
        ep.signals["action"][:, ROLL], ep.signals[S][:, ROLL] = cmd, q
        return ep
    assert {(e, j) for e, j, _ in stuck([jaws(i) for i in range(8)])} == {(7, "right_wrist_roll.pos")}


def test_a_parked_joint_that_is_told_to_go_far():
    found = stuck([*(episode(i) for i in range(7)), episode(7, size=40)])
    assert {(e, j) for e, j, _ in found if e == 7} == {(7, "right_wrist_roll.pos")}


def test_a_dead_sensor_of_a_joint_that_moves():
    found = stuck([*(episode(i) for i in range(7)), episode(7, dead=6)])
    assert {x for x in found if x[1] != "right_wrist_roll.pos"} == {(7, "right_shoulder_pan.pos", "frozen_encoder")}
