"""A wrist camera that hangs in a set whose cameras repeat pictures all the time, also when all is well. Another camera goes
on, and the arm the camera sits on moves, so its picture has to change."""
import numpy as np
import pytest

from lampic.checks.video import check_hung_cameras
from lampic.config import Thresholds
from lampic.context import build_context
from lampic.engine import run_audit
from lampic.live.supervisor import format_one_line
from lampic.schema import Dataset, Episode, VideoFeatures, VideoRef
from tests.test_v079_hung_cameras import FPS, SLOW, N, S, film

NAMES = [f"{side}_arm_joint_{k}" for side in ("left", "right") for k in (1, 2, 3)] + ["left_gripper", "right_gripper"]


def arms(i, rests=(), grips=False, names=NAMES):
    """Both arms swing, but those of RESTS. GRIPS: the gripper of an arm at rest works on."""
    t = np.arange(N) / FPS
    cols = []
    for n in names:
        still = any(s in n for s in rests) and not (grips and "gripper" in n)
        cols.append(np.full(N, 0.3) if still else np.sin((1.1 + 0.2 * len(cols)) * t + i + len(cols)))
    return np.stack(cols, axis=1)


def episode(i, q=None, names=NAMES, **cameras):
    t = np.arange(N) / FPS
    q = arms(i, names=names) if q is None else q
    refs = [VideoRef(c, "frames", frames=list(zip(t.tolist(), film(q[:, 0 if "left" in c else -3], seed=i, **{**SLOW, **how}), strict=True)))
            for c, how in cameras.items()]
    return Episode(i, FPS, t, np.arange(N), {S: q}, {S: list(names)}, refs)


CAMS = {"head": {}, "left_wrist": {}, "right_wrist": {}}
DEAD = {"hang": (0, N), "shimmer": False}


def frozen(eps):
    found = run_audit(Dataset("mem", "mcap", "1", FPS, eps), workers=1).findings
    assert not [f.message for f in found if f.code.endswith("check_failed")]
    return {(f.episode, f.camera): f for f in found if f.code == "video.frozen"}


def good(n=3, **kw):
    return [episode(i, **kw, **CAMS) for i in range(n)]


def test_a_dead_wrist_camera_is_held():
    found = frozen([*good(), episode(3, **{**CAMS, "right_wrist": DEAD}), episode(4, **{**CAMS, "right_wrist": {**DEAD, "hang": (64, N)}})])
    assert {k: f.severity for k, f in found.items()} == {(3, "right_wrist"): "error", (4, "right_wrist"): "error"}
    f = found[3, "right_wrist"]
    assert f.frames == (0, N - 1) and "8.0 s" in f.message and "arm" in f.message and "head" in f.message
    assert 62 <= found[4, "right_wrist"].frames[0] <= 65
    assert "right_wrist" in format_one_line(f, FPS)


@pytest.mark.parametrize("why, bad", [
    ("its arm rests", {"q": arms(3, rests=["right"])}),
    ("its arm rests while the gripper works", {"q": arms(3, rests=["right"], grips=True)}),
    ("less than half the episode", {"right_wrist": {**DEAD, "hang": (40, 110)}}),
    ("no wrist camera", {"right_wrist": {}, "head": DEAD}),
])
def test_what_is_no_proof_of_a_dead_wrist_camera(why, bad):
    assert not frozen([*good(), episode(3, **{**CAMS, "right_wrist": DEAD, **bad})])


def test_a_camera_that_never_showed_its_arm_move_is_left_alone():
    assert not frozen([episode(i, **{**CAMS, "right_wrist": {**DEAD, "away": True}}) for i in range(4)])


def test_a_dead_wrist_camera_is_held_also_when_all_cameras_stop_for_a_moment():
    short = {"hang": (50, 100)}
    found = frozen([*good(), episode(3, head=short, left_wrist=short, right_wrist=DEAD)])
    assert {k: f.severity for k, f in found.items()} == {(3, None): "warn", (3, "right_wrist"): "error"}


def numbers(name, t, first):
    """What is known of a film: FIRST says for each picture since which one nothing changed."""
    first = np.asarray(first)
    z = 0.0 * first
    return VideoFeatures(name, "frames", np.asarray(t, float), z + 90, z + 40, np.r_[0.0, 5.0 * (np.diff(first) != 0)], z, None, same_since=first)


GO, STOP = 2 * (np.arange(41) // 2), np.zeros(41, int)
ARMS = ["left_shoulder", "left_elbow", "right_shoulder", "right_elbow"]


def swing(k, t):
    """Both arms move in both episodes."""
    return np.stack([0.2 + 0.1 * t + 0.1 * k, 1 - 0.12 * t, 0.5 + 0.1 * t + 0.2 * k, 1 - 0.12 * t], axis=1)


def films(k, t, name="left_wrist"):
    """The wrist camera shows one picture in the second episode."""
    return [numbers(name, t, STOP if k else GO), numbers("top", t, GO)]


def told(names=ARMS, arm=swing, films=films):
    """Two episodes of 4 s at 10 Hz."""
    t = np.arange(41) / 10
    eps = [Episode(k, 10, t, np.arange(41), {S: arm(k, t)}, {S: names}, []) for k in (0, 1)]
    ds = Dataset("mem", "mcap", "1", 10, eps)
    return [(f.episode, f.camera) for f in check_hung_cameras(ds, build_context(ds), {k: films(k, t) for k in (0, 1)}, Thresholds(), [])]


def test_these_numbers_are_a_dead_camera():
    assert told() == [(1, "left_wrist")]


def test_a_camera_that_works_shows_one_picture_too_while_its_arm_rests():
    rests = np.r_[GO[:14], np.full(16, 14), GO[30:]]
    assert told(films=lambda k, t: [numbers("left_wrist", t, STOP if k else rests), numbers("top", t, GO)]) == [(1, "left_wrist")]


@pytest.mark.parametrize("names, wrist", [
    (["shoulder", "elbow", "waist", "joint_4"], "wrist"),
    (["arm1_j1", "arm1_j2", "arm2_j1", "arm2_j2"], "arm1_wrist"),
    (["shoulder_L", "elbow_L", "shoulder_R", "elbow_R"], "wrist_L"),
    (ARMS, "left_tool_rack"),
    (ARMS, "free_camera"),
    (["left_object_x", "left_object_y", *ARMS[2:]], "left_wrist"),
    (["left_wrist_ft_0", "left_wrist_ft_1", *ARMS[2:]], "left_wrist"),
    (["left_shoulder_torque", "left_elbow_torque", *ARMS[2:]], "left_wrist"),
    (["left_ee.qx", "left_ee.qw", *ARMS[2:]], "left_wrist"),
])
def test_names_that_dont_say_which_joints_carry_the_camera(names, wrist):
    assert not told(names, films=lambda k, t: films(k, t, wrist))


@pytest.mark.parametrize("drift", [2e-6, 0.015])
def test_a_parked_arm_that_drifts(drift):
    def arm(k, t):
        q = swing(k, t)
        q[:, 0], q[:, 1] = 0.2 + drift * t, 0.8 - drift * t
        return q
    assert not told(arm=arm)


def test_something_faint_that_goes_by_is_no_dead_camera():
    def faint(k, t):
        a, b = films(k, t)
        a.diff[2::2] = np.maximum(a.diff[2::2], 0.02)
        return [a, b]
    assert not told(films=faint)


def test_an_episode_without_a_change_is_no_proof_that_the_camera_works():
    def short(k, t):
        n = 41 if k else 25
        return [numbers("left_wrist", t[:n], STOP[:n]), numbers("top", t, GO)]
    assert not told(films=short)


def test_a_camera_that_ended_earlier_does_not_go_on():
    def ended(k, t):
        n = 10 if k else 41
        return [films(k, t)[0], numbers("top", t[:n], GO[:n])]
    assert not told(films=ended)


def test_a_time_without_an_end_stops_nothing():
    def endless(k, t):
        return [numbers("left_wrist", np.r_[t[:-1], np.inf] if k else t, STOP if k else GO), numbers("top", t, GO)]
    assert not told(films=endless)
