"""Recordings of a person stored row by row: lost hands, frozen gloves and sensors, and one clock for picture and motion."""

import json
import os
import sys
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from synth import write_mp4  # noqa: E402

from lampic.checks import person  # noqa: E402
from lampic.checks._util import marked_missing  # noqa: E402
from lampic.config import Thresholds  # noqa: E402
from lampic.engine import run_audit  # noqa: E402
from lampic.loaders import load  # noqa: E402
from lampic.schema import ERROR, WARN, Dataset, Episode, VideoFeatures  # noqa: E402

FPS = 30.0
KP = [f"{s}_{p}_{a}" for s in ("left", "right") for p in ("wrist", "thumb", "index") for a in "xyz"]


def _walk(n, d, seed=0):
    return np.cumsum(np.random.default_rng(seed).normal(0, 0.01, (n, d)), axis=0) + 0.3


def _ep(signals, names=None, index=0, n=600, fps=FPS):
    return Episode(index, fps, np.arange(n) / fps, np.arange(n), signals, names or {}, [])


def _ds(*eps, robot="human_egocentric"):
    return Dataset("", "lerobot", "v2.1", FPS, list(eps), robot_type=robot)


def _codes(found, severity=None):
    return [f.code for f in found if severity in (None, f.severity) and f.code != "integrity.hands_share"]


def _hands(n=600, flag=True, seed=0):
    sig, names = {"observation.hands.keypoints_3d": _walk(n, 18, seed)}, {"observation.hands.keypoints_3d": KP}
    if flag:
        sig["observation.hands.valid"] = np.ones((n, 2))
        names["observation.hands.valid"] = ["left", "right"]
    return sig, names


# ---------------------------------------------------------------- who is in the recording


@pytest.mark.parametrize("robot,yes", [
    ("human_egocentric", True), ("manus_gloves", True), ("sensexperience_umi", True), ("aria_gen2_human", True),
    ("humanoid", False), ("unitree_g1_humanoid", False), ("so100", False), ("bimanual_gripper", False), ("lumi", False)])
def test_who_is_in_the_recording(robot, yes):
    assert person.person_data(_ds(_ep({}), robot=robot)) is yes


def test_hand_keypoints_mean_a_person_when_no_robot_is_named():
    sig, names = _hands()
    assert person.person_data(_ds(_ep(sig, names), robot=None))
    assert not person.person_data(_ds(_ep({"observation.state": _walk(600, 6)}), robot=None))


def test_a_robot_hand_that_holds_still_is_not_a_frozen_glove():
    sig, names = _hands()
    sig["observation.hands.keypoints_3d"][100:300] = sig["observation.hands.keypoints_3d"][100]
    assert _codes(person.check_hands(_ds(_ep(sig, names), robot="unitree_g1"))) == []


# ---------------------------------------------------------------- hands


def test_hands_in_view_give_nothing():
    assert _codes(person.check_hands(_ds(_ep(*_hands())))) == []


def test_a_marked_loss_is_a_warning_with_the_share_and_the_longest_stretch():
    sig, names = _hands()
    sig["observation.hands.keypoints_3d"][200:380, :9] = 0
    sig["observation.hands.valid"][200:380, 0] = 0
    f, = [f for f in person.check_hands(_ds(_ep(sig, names))) if f.episode is not None]
    assert (f.code, f.severity) == ("integrity.hands_lost", WARN)
    assert f.message.startswith("left hand not found in 30% of the episode, 6.0 s at the longest")
    assert f.frames == (200, 379)


def test_a_short_loss_is_not_reported():
    sig, names = _hands()
    sig["observation.hands.keypoints_3d"][200:230, :9] = 0
    sig["observation.hands.valid"][200:230, 0] = 0
    assert _codes(person.check_hands(_ds(_ep(sig, names)))) == []


def test_a_hand_that_never_appears_is_not_a_lost_hand():
    sig, names = _hands()
    sig["observation.hands.keypoints_3d"][:, 9:] = 0
    sig["observation.hands.valid"][:, 1] = 0
    assert _codes(person.check_hands(_ds(_ep(sig, names)))) == []


def test_zeros_nobody_marks_hold_the_episode_only_when_long():
    for n, sev in ((90, ERROR), (10, WARN)):
        sig, names = _hands(flag=False)
        sig["observation.hands.keypoints_3d"][200:200 + n, :9] = 0
        assert _codes(person.check_hands(_ds(_ep(sig, names))), sev) == ["integrity.hands_unmarked"]


def test_a_column_that_is_zero_exactly_when_the_hand_is_counts_as_a_mark():
    sig, names = _hands(flag=False)
    sig["observation.hands.keypoints_3d"][200:380, :9] = 0
    sig["observation.hand.left.wrist_pose_source"] = np.where((np.arange(600) >= 200) & (np.arange(600) < 380), 0.0, 2.0)[:, None]
    got = person.check_hands(_ds(_ep(sig, names)))
    assert _codes(got) == ["integrity.hands_lost"] and "wrist_pose_source" in got[0].message


def test_one_frozen_glove_is_found_though_the_other_moves():
    X = _walk(600, 150)
    X[300:400, 75:] = X[300, 75:]
    got = person.check_hands(_ds(_ep({"observation.state.hand_joints": X}), robot="manus_gloves"))
    assert _codes(got, ERROR) == ["integrity.hands_held"] and "columns 75 to 149" in got[0].message


def test_a_pose_held_for_half_a_second_is_fine():
    sig, names = _hands()
    sig["observation.hands.keypoints_3d"][300:315] = sig["observation.hands.keypoints_3d"][300]
    assert _codes(person.check_hands(_ds(_ep(sig, names)))) == []


# ---------------------------------------------------------------- zeros the dataset explains


def test_marks_may_be_scores_and_a_hand_may_be_two_columns():
    X = _walk(600, 4)
    X[100:200, :2] = 0
    flag = np.ones((600, 2))
    flag[100:200, 0], flag[300:320, 0] = 0, 0.5
    names = {"observation.state": ["left_wrist_u", "left_wrist_v", "right_wrist_u", "right_wrist_v"],
             "observation.hand_valid": ["left", "right"]}
    ds = _ds(_ep({"observation.state": X, "observation.hand_valid": flag}, names))
    masks, how = marked_missing(ds, "observation.state")
    assert masks[0][:, 0].sum() == 100 and [h[0] for h in how] == ["left"]
    # half of the zeros without a mark: two columns are too few to take the rest on trust
    X[400:500, :2] = 0
    assert marked_missing(_ds(_ep({"observation.state": X, "observation.hand_valid": flag}, names)), "observation.state")[1] == []


# ---------------------------------------------------------------- worn sensors


def test_a_frozen_worn_sensor_holds_the_episode():
    imu = np.random.default_rng(1).normal(0, 1, (600, 6))
    assert person.check_worn_sensors(_ds(_ep({"observation.imu": imu}))) == []
    imu[:] = imu[0]
    f, = person.check_worn_sensors(_ds(_ep({"observation.imu": imu})))
    assert f.severity == ERROR and "for the whole episode" in f.message


def test_a_dead_glove_sensor_the_recording_marks_is_a_warning():
    imu = np.random.default_rng(1).normal(0, 1, (600, 6))
    imu[:, 3:] = 0
    names = {"observation.hand.left.imu": ["H0.accel_x", "H0.accel_y", "H0.accel_z", "R0.accel_x", "R0.accel_y", "R0.accel_z"],
             "observation.hand.left.valid": ["H0", "R0"]}
    sig = {"observation.hand.left.imu": imu, "observation.hand.left.valid": np.tile([1.0, 0.0], (600, 1))}
    f, = person.check_worn_sensors(_ds(_ep(sig, names)))
    assert f.severity == WARN and " R0:" in f.message


# ---------------------------------------------------------------- one clock


def _turning(n, seed=0):
    """Turn rate of a head that looks around: bursts of about a third of a second."""
    r = np.random.default_rng(seed).normal(0, 1, n + 60)
    return np.abs(np.convolve(r, np.hanning(11), mode="same")[30:30 + n])


def _view(w, late=0, fps=FPS):
    """What the decoder would measure on a camera that turns at W, LATE frames late (a number or one per frame)."""
    n = len(w)
    i = np.clip(np.arange(n) - late, 0, n - 1).astype(int)
    flow = (w[i] + np.random.default_rng(9).normal(0, 0.1, n)).astype(np.float32)
    # flow at frame i is the motion since frame i-1: half a frame later than the turn rate at row i
    one = np.ones(n, np.float32)
    return VideoFeatures("head", "mp4", np.arange(n) / fps + 0.5 / fps, 100 * one, 40 * one, flow, flow, n)


def _imu(w):
    return {"observation.imu": np.c_[np.tile([0.0, 0.0, 9.8], (len(w), 1)), w, 0 * w, 0 * w]}


def _clock(sig, view, names=None, t=None):
    ep = _ep(sig, names, n=len(next(iter(sig.values()))))
    if t is not None:
        ep.t = t
    return person.check_clock(_ds(ep), {0: [view]}, Thresholds())[0]


def test_one_clock_gives_no_slip():
    w = _turning(1800)
    assert _codes(_clock(_imu(w), _view(w))) == ["lag.typical"]


@pytest.mark.parametrize("frames,sev", [(2, WARN), (6, ERROR)])
def test_a_slip_half_way_is_found_with_its_size_and_time(frames, sev):
    w = _turning(1800)
    f = [f for f in _clock(_imu(w), _view(w, np.where(np.arange(1800) < 900, 0, frames))) if f.code == "lag.slip"]
    assert len(f) == 1 and f[0].severity == sev
    assert abs(f[0].value - frames * 1000 / 30) < 12
    assert 25 <= float(f[0].message.split("until about ")[1].split(" s")[0]) <= 35


def test_a_delay_that_wanders_is_not_a_slip(monkeypatch):
    """The delays measured in episode 12 of a public glove set, whose sensor is read 20 times a second for 30 rows."""
    seen = [73, 70, 73, 131, 43, 96, 98, 88, 85, 17, 63, 28]
    it = iter(seen)
    monkeypatch.setattr(person, "estimate_lag", lambda *a: (next(it), 0.7, None, None))
    w = _turning(30 * 66)
    assert person.find_slip(np.arange(len(w)) / FPS, w, _view(w), FPS, Thresholds())[0] is None
    assert next(it, None) is None


def test_a_slow_drift_is_found():
    w = _turning(1800)
    assert "lag.slip" in _codes(_clock(_imu(w), _view(w, np.linspace(0, 9, 1800))), ERROR)


def test_the_same_delay_all_the_way_is_not_a_slip():
    w = _turning(1800)
    got = _clock(_imu(w), _view(w, 5))
    assert "lag.slip" not in _codes(got) and "lag.typical" in _codes(got, WARN)


def test_turn_rate_from_a_head_pose_when_there_is_no_gyroscope():
    w = _turning(1800)
    half = np.cumsum(w) / FPS / 2
    q = np.c_[np.zeros((1800, 5)), np.sin(half), np.cos(half)]
    names = {"observation.head_pose": ["tx", "ty", "tz", "qx", "qy", "qz", "qw"]}
    got = _clock({"observation.head_pose": q}, _view(w, np.where(np.arange(1800) < 900, 0, 6)), names)
    assert [f.message for f in got if f.code == "lag.slip" and "head pose" in f.message]


def test_a_sensor_on_the_wrist_says_nothing_about_the_head_camera():
    w = _turning(1800)
    assert person.turn_rate(_ep({"observation.wrist.imu": _imu(w)["observation.imu"]}, n=1800)) is None


def test_a_camera_that_does_not_ride_with_the_sensor_is_not_judged():
    assert _codes(_clock(_imu(_turning(1800, 1)), _view(_turning(1800, 2)))) == ["lag.unmeasured"]


def test_timestamps_that_run_at_another_speed_than_the_pictures():
    w = _turning(3000)
    got = _clock(_imu(w), _view(w), t=np.arange(3000) / 30 * 1.03)
    f, = [f for f in got if f.code == "lag.timestamps"]
    assert f.severity == ERROR and "span 3.0 s more" in f.message and "lag.slip" not in _codes(got)


# ---------------------------------------------------------------- the whole audit


def _write(root, w, late, robot="human_egocentric", extra=None):
    """A LeRobot v2.1 dataset of one head camera that pans over a picture, with its gyroscope."""
    n = len(w)
    wall = np.random.default_rng(3).integers(0, 255, (30, 400, 3), np.uint8).repeat(8, 0).repeat(8, 1)
    pan = np.cumsum(w[np.clip(np.arange(n) - late, 0, n - 1).astype(int)] * 0.8)
    pan = np.abs((pan + 1000) % 2000 - 1000).astype(int)
    os.makedirs(f"{root}/meta")
    os.makedirs(f"{root}/data/chunk-000")
    vid = f"{root}/videos/chunk-000/observation.images.head"
    os.makedirs(vid)
    write_mp4(f"{vid}/episode_000000.mp4", [wall[20:140, p:p + 160].copy() for p in pan])
    cols = {"observation.imu": _imu(w)["observation.imu"], "observation.state": _walk(n, 3), "action": _walk(n, 3), **(extra or {})}
    tab = {k: pa.array(list(v.astype(np.float32)), pa.list_(pa.float32())) for k, v in cols.items()}
    i = np.arange(n)
    tab |= {"timestamp": pa.array((i / FPS).astype(np.float32)), "frame_index": i, "index": i,
            "episode_index": np.zeros(n, int), "task_index": np.zeros(n, int)}
    pq.write_table(pa.table(tab), f"{root}/data/chunk-000/episode_000000.parquet")
    feats = {k: {"dtype": "float32", "shape": [v.shape[1]], "names": None} for k, v in cols.items()}
    feats["observation.images.head"] = {"dtype": "video", "shape": [120, 160, 3], "names": ["height", "width", "channel"]}
    info = {"codebase_version": "v2.1", "robot_type": robot, "total_episodes": 1, "total_frames": n, "total_tasks": 1,
               "chunks_size": 1000, "fps": 30, "features": feats,
               "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
               "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"}
    (root / "meta/info.json").write_text(json.dumps(info))
    (root / "meta/episodes.jsonl").write_text(json.dumps({"episode_index": 0, "tasks": ["look"], "length": n}) + "\n")
    (root / "meta/tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": "look"}) + "\n")
    return str(root)


@pytest.mark.parametrize("slip", [False, True])
def test_the_audit_finds_a_slip_between_picture_and_gyroscope(tmp_path, slip):
    w = _turning(1200)
    late = np.where(np.arange(1200) < 600, 0, 6 if slip else 0)
    res = run_audit(load(_write(tmp_path / "d", w, late)), workers=1)
    assert ("lag.slip" in _codes(res.findings, ERROR)) is slip, [f.message for f in res.findings if f.check == "lag"]


def test_a_gesture_guess_of_zero_is_not_a_dead_sensor(tmp_path):
    from lampic.checks.integrity import check_frozen_encoder
    from lampic.context import build_context
    X = np.random.default_rng(0).uniform(0.2, 0.9, (600, 2))
    X[100:200] = 0
    def codes(names):
        ds = _ds(_ep({"observation.state": X}, {"observation.state": names}))
        return _codes(check_frozen_encoder(ds, build_context(ds)))
    assert codes(["gestures.fist", "gestures.point"]) == [] and codes(["wrist", "elbow"]) != []


def test_hand_held_grippers_move_though_the_state_does_not():
    from lampic.checks.stats import check_idle
    from lampic.context import build_context
    def codes(sig, robot):
        ds = _ds(_ep({"observation.state": np.zeros((600, 2)), **sig}), _ep({"observation.state": _walk(600, 2), **sig}, index=1),
                 robot=robot)
        return _codes(check_idle(ds, build_context(ds)), ERROR)
    pose = {"observation.pose.left_gripper": np.c_[_walk(600, 3), np.tile([0, 0, 0, 1.0], (600, 1))]}
    assert codes(pose, "sensexperience_umi") == []
    assert codes({}, "sensexperience_umi") == codes(pose, "so100") == ["idle.dead_episode"]


def test_a_flag_about_something_else_does_not_lose_the_hand():
    sig, names = _hands(flag=False)
    sig["observation.imu_present"] = np.r_[np.ones(300), np.zeros(300)][:, None]
    assert _codes(person.check_hands(_ds(_ep(sig, names)))) == []


def test_a_mark_in_a_recording_of_a_person_need_not_name_the_hand():
    X = _walk(600, 24)
    X[100:200] = 0
    sig = {"observation.state": X, "observation.state_valid": (X[:, :1] != 0).astype(float)}
    assert marked_missing(_ds(_ep(sig)), "observation.state")[1] and not marked_missing(_ds(_ep(sig), robot="so100"), "observation.state")[1]


def test_a_wrist_camera_is_not_judged_by_the_head():
    w = _turning(1800)
    late = _view(w, np.where(np.arange(1800) < 900, 0, 6))
    assert "lag.slip" in _codes(_clock(_imu(w), late))
    late.camera = "observation.images.aux_left"
    assert _codes(_clock(_imu(w), late)) == []


def test_a_camera_that_matches_only_now_and_then_is_not_judged():
    w, other = _turning(3600), _turning(3600, 5)
    w2 = np.r_[w[:600], other[600:3000], w[2994:3594]]      # rides along for the first and the last 20 s, 6 frames apart
    assert "lag.slip" not in _codes(_clock(_imu(w), _view(w2)))


# ---------------------------------------------------------------- found by a fresh reviewer


@pytest.mark.parametrize("robot", ["human_support_robot", "humanplus", "franka_umi", "umi_on_legs", "so100_human_teleop",
                                   "leap_glove_teleop", "g1_human_teleop", "humanoid_ego", "glovebox_ur5"])
def test_a_robot_with_a_human_word_in_its_name_is_a_robot(robot):
    assert not person.person_data(_ds(_ep({}), robot=robot))


def test_joint_names_and_folder_names_do_not_make_a_person():
    arm = _ep({"observation.state": _walk(600, 2)}, {"observation.state": ["shoulder_pan", "elbow_flex"]})
    assert not person.person_data(_ds(arm, robot="umi"))
    ds = _ds(_ep({}), robot="human_demos")
    ds.fmt = "rlds"      # there robot_type is the name of the folder
    assert not person.person_data(ds)


@pytest.mark.parametrize("key", ["observation.hand_joints", "observation.humanoid_state", "observation.object_keypoints"])
def test_a_robot_nobody_names_may_hold_its_hand_still(key):
    X = _walk(600, 16)
    X[100:300] = X[100]
    assert person.check_hands(_ds(_ep({"observation.state": _walk(600, 7), key: X}), robot=None)) == []


@pytest.mark.parametrize("name,columns,values", [
    ("observation.hands.valid", None, "flag"), ("observation.hands.valid", ["left", "right"], "255"),
    ("observation.hands.tracking_ok", ["left", "right"], "flag"), ("observation.hands.confidence", ["left", "right"], "flag"),
    ("observation.hands.lost", ["left", "right"], "lost")])
def test_marks_under_other_names_and_values(name, columns, values):
    sig, names = _hands(flag=False)
    sig["observation.hands.keypoints_3d"][200:380, :9] = 0
    f = np.ones((600, 2))
    f[200:380, 0] = 0
    sig[name] = {"flag": f, "255": f * 255, "lost": 1 - f}[values]
    if columns:
        names[name] = columns
    # the second episode has no such column
    other, on = _hands(flag=False, seed=3)
    assert _codes(person.check_hands(_ds(_ep(sig, names), _ep(other, on, index=1)))) == ["integrity.hands_lost"]


def test_an_absent_hand_may_be_filled_with_minus_one():
    sig, names = _hands(flag=False)
    sig["observation.hands.keypoints_3d"][:, 9:] = -1
    assert _codes(person.check_hands(_ds(_ep(sig, names)))) == []


def test_slow_sensors_and_whole_pixels_are_not_frozen():
    slow = np.repeat(_walk(20, 18), 30, axis=0)       # one reading a second in 30 rows a second
    assert _codes(person.check_hands(_ds(_ep({"observation.hands.keypoints_3d": slow})))) == []
    assert person.check_worn_sensors(_ds(_ep({"observation.imu": np.repeat(_walk(20, 6), 30, axis=0)}))) == []
    px = np.round(_walk(600, 18) * 5 + 300)
    px[100:400] = px[100]
    assert _codes(person.check_hands(_ds(_ep({"observation.hands.keypoints_2d": px})))) == []


def test_a_short_loss_does_not_hide_a_long_freeze():
    A, B = _walk(600, 9), _walk(600, 20, 2)
    A[50:54] = 0
    B[100:500] = B[100]
    got = person.check_hands(_ds(_ep({"observation.left_hand.keypoints": A, "observation.left_hand.mano": B})))
    assert _codes(got, ERROR) == ["integrity.hands_held"] and _codes(got, WARN) == ["integrity.hands_unmarked"]


def test_a_glove_that_goes_on_reading_is_not_a_lost_hand():
    pos = _walk(600, 9)
    pos[200:400] = 0
    src = np.ones((600, 1))
    src[200:400] = 0
    got = person.check_hands(_ds(_ep({"observation.left_hand.keypoints_cam": pos, "observation.left_hand.keypoints_3d": _walk(600, 9, 4),
                                      "observation.left_hand.source": src})))
    assert _codes(got) == ["integrity.hands_lost"] and "goes on reading" in got[0].message
    assert not any(f.code == "integrity.hands_share" for f in got)


def test_a_sensor_that_only_reads_zero_was_not_recorded():
    f, = person.check_worn_sensors(_ds(_ep({"observation.imu": np.zeros((600, 6))})))
    assert f.severity == WARN and "froze" not in f.message


def test_a_frozen_head_holds_and_a_gripper_that_lies_still_warns():
    head, grip = _walk(600, 7), _walk(600, 7, 1)
    head[100:300], grip[100:300] = head[100], grip[100]
    ds = _ds(_ep({"observation.pose.head": head, "observation.pose.left_gripper": grip}), robot="sensexperience_umi")
    assert {f.joint: f.severity for f in person.check_worn_poses(ds)} == {
        "observation.pose.head": ERROR, "observation.pose.left_gripper": WARN}


@pytest.mark.parametrize("fps,t", [(0.0, None), (float("nan"), None), (30.0, np.full(600, np.nan))])
def test_a_broken_clock_does_not_stop_the_checks(fps, t):
    w = _turning(600)
    ep = _ep({**_imu(w), "observation.pose.head": _walk(600, 7), **_hands()[0]}, _hands()[1])
    ep.fps = fps
    if t is not None:
        ep.t = t
    ds = _ds(ep)
    for check in (person.check_hands, person.check_worn_sensors, person.check_worn_poses):
        check(ds)
    assert person.check_clock(ds, {0: [_view(w)]}, Thresholds())[0] == []


def test_two_seconds_of_lost_rows_are_found():
    w = _turning(2400)
    keep = np.r_[0:1200, 1260:2400]
    f = next(f for f in _clock(_imu(w[keep]), _view(w)) if f.code == "lag.slip")
    assert f.severity == ERROR and abs(abs(f.value) - 2000) < 60


def test_the_picture_of_another_recording_never_slips():
    for s in range(8):
        assert "lag.slip" not in _codes(_clock(_imu(_turning(2400, s)), _view(_turning(2400, s + 100))))


def test_robot_joints_keep_their_checks():
    ds = _ds(_ep({"observation.state": _walk(600, 4), "observation.fv": np.r_[np.ones(300), np.zeros(300)][:, None]},
                 {"observation.state": ["a", "b", "left_finger_1", "left_finger_2"], "observation.fv": ["left_finger.valid"]}), robot="so100")
    ds.episodes[0].signals["observation.state"][300:, 2:] = 0
    assert marked_missing(ds, "observation.state")[0] == {}


# ---------------------------------------------------------------- found by a second fresh reviewer


@pytest.mark.parametrize("robot,yes", [
    ("meta_quest3", True), ("apple_vision_pro", True), ("project_aria", True), ("manus", True), ("xsens_mvn", True), ("egodex", True),
    ("fastumi", True), ("motion_capture", True), ("human_box_packing", True), ("umi_box_folding", True), ("headset", True),
    ("umi_flexiv", False), ("umi_rizon4", False), ("mocap_piper", False), ("umi_newarm", False), ("fourier_gr1_human", False),
    ("human_yumi", False), ("glove_ability_hand", False), ("umi_arx5", False)])
def test_headsets_gloves_and_robots_by_name(robot, yes):
    assert person.person_data(_ds(_ep({}), robot=robot)) is yes


def test_unknown_is_no_name_and_mocap_positions_are_no_motors():
    sig, names = _hands()
    assert person.person_data(_ds(_ep(sig, names), robot="unknown"))
    body = _ep({"observation.state": _walk(600, 3)}, {"observation.state": ["left_shoulder_x", "left_shoulder_y", "left_shoulder_z"]})
    assert person.person_data(_ds(body, robot="human_mocap"))


@pytest.mark.parametrize("key", ["observation.camera_pose", "observation.exo_camera_pose", "observation.head_pose", "observation.base_pose"])
def test_a_camera_that_stands_still_is_not_frozen_tracking(key):
    still = np.tile([0.1, 0.2, 0.3, 0, 0, 0, 1.0], (600, 1))
    assert person.check_worn_poses(_ds(_ep({key: still}), _ep({key: still}, index=1))) == []


@pytest.mark.parametrize("name", ["observation.object_detected", "observation.right_confidence", "observation.task_status",
                                  "observation.config_id", "observation.left_grip_force"])
def test_a_column_about_something_else_does_not_excuse_lost_hands(name):
    sig, names = _hands(flag=False)
    sig["observation.hands.keypoints_3d"][200:320, :9] = 0
    x = _walk(600, 1, 7) + 5 if "force" in name else np.ones((600, 1))
    x[200:320] = 0
    sig[name] = x
    assert _codes(person.check_hands(_ds(_ep(sig, names))), ERROR) == ["integrity.hands_unmarked"]


def test_a_pose_of_zeros_is_not_moving():
    ep = _ep({"observation.pose.left_gripper": np.zeros((600, 7))})
    assert not person.carried(ep).any()


def test_a_drift_is_told_as_a_drift():
    w = _turning(2400)
    got = _clock(_imu(w), _view(w, late=np.round(np.linspace(0, 10, 2400))))
    f = next(f for f in got if f.code == "lag.slip")
    assert "drifts" in f.message and not any(f.code == "lag.unmeasured" for f in got)


def test_a_camera_that_does_not_follow_the_head_keeps_the_check_by_joints():
    w = _turning(900)
    head, exo = _view(w), _view(_turning(900, 5))
    exo.camera = "exo"
    videos = {0: [head, exo]}
    _, ests = person.check_clock(_ds(_ep(_imu(w), n=900)), videos, Thresholds())
    assert [v.camera for v in person.not_on_head(videos, ests)[0]] == ["exo"]


# ---------------------------------------------------------------- broken input


@pytest.mark.parametrize("bad", [1.7e9, 1e15])
def test_one_wrong_timestamp_does_not_keep_the_clock_check_busy(bad):
    """A lone Unix time at the end of a recording made the check walk through 50 years in steps of 5 seconds."""
    w = _turning(1800)
    t = np.arange(1800) / FPS
    t[-1] = bad
    begin = time.monotonic()
    _clock(_imu(w), _view(w), t=t)
    assert time.monotonic() - begin < 10


def test_a_slip_is_still_found_next_to_a_wrong_timestamp():
    w = _turning(1800)
    t = np.arange(1800) / FPS
    t[-1] = 1.7e9
    assert "lag.slip" in _codes(_clock(_imu(w), _view(w, np.where(np.arange(1800) < 900, 0, 6)), t=t))


@pytest.mark.parametrize("rows", [0, 200, 900])
def test_a_feature_with_another_number_of_rows_is_left_out(rows):
    sig, names = _hands()
    sig["observation.hands.keypoints_3d"] = _walk(900, 18)[:rows]
    sig["observation.imu"] = _imu(_turning(900))["observation.imu"][:rows]
    ds = _ds(_ep(sig, names))
    assert _codes(person.check_hands(ds)) == []
    assert person.turn_rate(ds.episodes[0]) is None
