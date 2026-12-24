"""0.7.8: recordings that 0.7.7 judged right. The rules that ended its false alarms must not hide these faults, or hold good takes."""
import json
import sys

import numpy as np
import pytest

from lampic.engine import run_audit
from lampic.schema import Dataset, Episode, VideoRef

h5py = pytest.importorskip("h5py")


def _ep(i, fps, state, action, names, more=None, action_names=None):
    signals = {"observation.state": state, "action": action} | (more or {})
    return Episode(i, fps, np.arange(len(state)) / fps, None, {k: v for k, v in signals.items() if v is not None},
                   {"observation.state": names, "action": action_names or names}, [])


def _audit(fps, *eps, **kw):
    return run_audit(Dataset(".", "hdf5", "1", fps, list(eps), **kw), video=False)


def _codes(a, i=None):
    return {f.code for f in a.findings if i is None or f.episode == i}


# ---- swapped commands, and a joint that moves now and then

@pytest.mark.parametrize("every", [50, 100], ids=["ten positions", "five positions"])
@pytest.mark.parametrize("swapped", [True, False])
def test_swapped_commands_are_seen_when_one_joint_moves_now_and_then(every, swapped):
    n = np.arange(500)
    eps = []
    for i in range(4):
        s = np.column_stack((0.6 + 0.1 * np.cos(2 * n / 50 + i), 0.5 + 0.02 * (n // every)))
        eps.append(_ep(i, 50, s, s[:, ::-1].copy() if swapped and i == 3 else s.copy(), ["shoulder", "elbow"]))
    assert (3 in _audit(50, *eps).quarantined) == swapped


def test_a_reading_that_moves_once_is_no_swap():
    """Two joints each make one step at about the same time, and their commands come a little early or late."""
    n = np.arange(500)
    eps = []
    for i in range(4):
        s = np.column_stack((0.6 + 0.1 * np.cos(2 * n / 50 + i), 0.5 + 0.1 * np.sin(1.3 * n / 50 + i)))
        a = s.copy()
        if i == 3:
            s = np.column_stack((0.2 + 0.1 * (n > 250), 0.4 + 0.1 * (n > 230)))
            a = np.column_stack((0.2 + 0.1 * np.clip((n - 215) / 20, 0, 1), 0.4 + 0.1 * np.clip((n - 235) / 20, 0, 1)))
        eps.append(_ep(i, 50, s, a, ["shoulder", "elbow"]))
    assert "schema.key_swap" not in _codes(_audit(50, *eps), 3)


# ---- a hand without an arm

def _fingers(center):
    t = np.arange(300) / 30
    return np.column_stack([center + k + 4 * np.sin(t + k) for k in range(5)])


@pytest.mark.parametrize("names", [[f"finger_{k}" for k in range(5)], [f"right_hand_{k}" for k in range(5)]])
def test_a_lost_message_of_a_whole_hand_is_held(names):
    s = _fingers(20)
    a = s.copy()
    s[140:145] = 0
    assert "spikes.zero_frame" in _codes(_audit(30, _ep(0, 30, s, a, names)), 0)


def test_a_hand_that_closes_to_zero_is_fine():
    """All five fingers rest at exactly 0 when the hand is open."""
    s = np.clip(_fingers(1), 0, None)
    s[140:145] = 0
    assert not _audit(30, _ep(0, 30, s, s.copy(), [f"finger_{k}" for k in range(5)])).quarantined


def test_two_grippers_that_snap_shut_are_fine():
    n = np.arange(300)
    s = np.column_stack([np.where((n % 100) < 12, 0.0, 0.08), np.where((n % 100) < 10, 0.0, 0.08)])
    assert "spikes.zero_frame" not in _codes(_audit(30, _ep(0, 30, s, s.copy(), ["left_gripper", "right_gripper"])))


# ---- a gripper with a coarse encoder

def _coarse(read):
    """Four takes in which the gripper closes slowly from 32 to 28."""
    eps, t = [], np.arange(500) / 50
    for i in range(4):
        width = np.linspace(32, 28, len(t))
        eps.append(_ep(i, 50, np.column_stack((np.sin(t + i), read(width, i))), np.column_stack((np.sin(t + i), width)), ["elbow", "gripper"]))
    return _audit(50, *eps)


@pytest.mark.parametrize("read", [lambda w, i: np.rint(w), lambda w, i: np.rint(np.r_[np.full(10, w[0]), w[:-10]]),
                                  lambda w, i: np.rint(w) * 0.01 + 1], ids=["at once", "0.2 s late", "in another unit"])
def test_a_coarse_reading_that_follows_the_command_is_fine(read):
    assert "integrity.hand_not_updating" not in _codes(_coarse(read))


@pytest.mark.parametrize("read", [lambda w, i: np.full(500, 28.0 + i), lambda w, i: np.r_[np.full(250, 28.0 + i), np.full(250, 29.0 + i)],
                                  lambda w, i: 28.0 + i + (np.arange(500) == 100) + (np.arange(500) == 400)],
                         ids=["never", "one step the other way", "two wrong readings"])
def test_a_reading_that_stands_still_is_not(read):
    assert "integrity.hand_not_updating" in _codes(_coarse(read))


# ---- a hand mask on a robot whose type nobody wrote down

def _masked(names, robot_type=None):
    t = np.arange(300) / 30
    s = np.column_stack([1 + 0.2 * np.sin(t + j) for j in range(3)])
    a, mask = s.copy(), np.ones((300, 1))
    s[100:108] = 0
    mask[100:108] = 0
    return _audit(30, _ep(0, 30, s, a, names, {"hand.mask": mask}), robot_type=robot_type)


def test_a_mask_does_not_excuse_lost_robot_joints():
    assert 0 in _masked(["shoulder", "elbow", "wrist"]).quarantined


@pytest.mark.parametrize("names, robot_type", [(["shoulder_x", "shoulder_y", "shoulder_z"], "human"), (["hand_x", "hand_y", "hand_z"], None)])
def test_a_mask_still_excuses_a_persons_hand(names, robot_type):
    assert "spikes.zero_frame" not in _codes(_masked(names, robot_type))


# ---- a command that no reading follows

def _extra(name):
    """The extra command rests at 0, goes up to 1, is 0 for 1.5 s and is back."""
    t = np.arange(600) / 30
    s = np.column_stack((np.sin(t), np.cos(t), np.sin(2 * t)))
    lift = np.clip((t - 5) / 8, 0, 1)
    lift[450:495] = 0
    arm = ["shoulder", "elbow", "wrist"]
    a = _audit(30, _ep(0, 30, s, np.column_stack((s, lift)), arm, action_names=[*arm, name]))
    return any(f.code == "spikes.step" and f.joint == name for f in a.findings)


@pytest.mark.parametrize("name", ["lift_position", "lift.pos", "torso_height"])
def test_a_lost_position_command_is_told(name):
    assert _extra(name)


@pytest.mark.parametrize("name", ["base_x", "right_trigger", "positive_button"])
def test_a_stick_that_is_let_go_is_not(name):
    assert not _extra(name)


# ---- a robot that waits, and one that never did anything

@pytest.mark.parametrize("command, dead", [(lambda x: np.full_like(x, 0.7), True), (lambda x: x.copy(), False), (lambda x: None, False)],
                         ids=["command never changes", "commanded", "no command"])
def test_a_drift_that_nobody_commanded_is_no_demonstration(command, dead):
    x = np.full((600, 1), 0.7)
    x[280:321, 0] += 0.0002 * np.sin(np.linspace(0, np.pi, 41))
    a = _audit(30, _ep(0, 30, x, command(x), ["elbow"]))
    assert ("idle.dead_episode" in _codes(a, 0)) == dead


# ---- files

def _h5(tmp_path, arrays, actions=None):
    from lampic.loaders.hdf5_loader import load_hdf5
    p = tmp_path / "demo.h5"
    with h5py.File(p, "w") as f:
        f.attrs["fps"] = 30
        d = f.create_group("data/demo_0")
        if actions is not None:
            d["actions"] = actions
        for k, v in arrays.items():
            d[f"obs/{k}"] = v
    ds = load_hdf5(str(p))
    return ds, run_audit(ds, video=False)


def _two(k=1):
    t = np.arange(120) / 30
    return np.column_stack([0.5 + 0.2 * np.sin(k * t), 1.2 + 0.3 * np.cos(3 * k * t)])


@pytest.mark.parametrize("name", ["gripper_width_limits", "joint_pos_range", "gripper_calibration", "joint_pos_offset"])
def test_limits_beside_the_readings_are_no_reading(tmp_path, name):
    ds, a = _h5(tmp_path, {"robot0_joint_pos": _two(), name: [0.0, 0.085], f"{name}_2": [0.0, 1.0]})
    assert not a.quarantined and ds.episodes[0].state.shape == (120, 2)
    ds, a = _h5(tmp_path, {"robot0_joint_pos": _two(), name: [0.0, 0.085]}, _two())
    assert not a.quarantined and ds.episodes[0].state.shape == (120, 2)


@pytest.mark.parametrize("names", [("left_arm_qpos", "right_arm_qpos"), ("left_joints", "right_joints"), ("arm_left", "arm_right")])
def test_an_arm_that_stops_early_is_told(tmp_path, names):
    _, a = _h5(tmp_path, {names[0]: _two(), names[1]: _two(2)[:90]})
    assert "schema.shape_mismatch" in _codes(a, 0) and 0 in a.quarantined


def test_a_table_that_is_no_reading_may_have_its_own_length(tmp_path):
    _, a = _h5(tmp_path, {"left_arm_qpos": _two(), "goal_box": np.ones((4, 2))})
    assert "schema.shape_mismatch" not in _codes(a)


@pytest.mark.parametrize("extra", ["proprio_velocity", "joint_torque", "gripper_velocity", None])
def test_speeds_in_a_zarr_store_are_not_joined_to_the_positions(tmp_path, extra):
    pytest.importorskip("numcodecs")
    from lampic.loaders.zarr_loader import load_zarr

    def put(name, x):
        p = tmp_path / name
        p.mkdir(parents=True)
        (p / ".zarray").write_text(json.dumps({"zarr_format": 2, "shape": x.shape, "chunks": x.shape, "dtype": x.dtype.str,
                                               "compressor": None, "filters": None, "fill_value": 0, "order": "C"}))
        (p / ".".join(["0"] * x.ndim)).write_bytes(x.tobytes())
    t = np.arange(120) / 30
    q = np.vstack([np.column_stack([0.5 + 0.2 * np.sin((2 + i / 3) * t + i), 1.2 + 0.3 * np.cos(3 * t + i)]) for i in range(5)])
    a = q.copy()
    a[-120:, 0] *= -1
    put("meta/episode_ends", 120 * np.arange(1, 6, dtype="<i8"))
    put("data/qpos", q)
    put("data/action", a)
    if extra:
        put(f"data/{extra}", np.vstack([np.gradient(x, 1 / 30, axis=0) for x in np.split(q, 5)]))
    ds = load_zarr(str(tmp_path), fps=30)
    assert ds.episodes[0].state.shape[1] == 2
    assert 4 in run_audit(ds, video=False).quarantined


def test_without_opencv_the_other_checks_still_answer(monkeypatch):
    """A Python program that calls run_audit() with the light install."""
    for m in [m for m in sys.modules if m.startswith("lampic.video_decode")]:
        monkeypatch.delitem(sys.modules, m)
    monkeypatch.delattr("lampic.video_decode", raising=False)
    monkeypatch.setitem(sys.modules, "cv2", None)
    t = np.arange(30) / 10
    img = b"P5\n16 16\n255\n" + bytes(range(256))
    ep = Episode(0, 10, t, None, {"action": t[:, None]}, {}, [VideoRef("front", "frames", frames=[(float(s), img) for s in t])])
    a = run_audit(Dataset(".", "lerobot", "v2.1", 10, [ep]), workers=1)
    assert any(f.code == "video.decode_error" and "cv2" in f.message for f in a.findings), [(f.code, f.message) for f in a.findings]


@pytest.mark.parametrize("start, end, bad", [(-0.1, 1.9, True), (0.0, 2.0, False), (-0.02, 1.98, False), (0.0, 1.9, False)])
def test_a_video_piece_that_starts_before_the_file_is_told(start, end, bad):
    """30 rows and 10 pictures a second."""
    from lampic.loaders.lerobot import _check_video_segments
    cam = "observation.images.front"
    ep = Episode(0, 30, np.arange(60) / 30, None, {"action": np.zeros((60, 1))}, {}, [VideoRef(cam, "mp4", path="file-000.mp4", from_ts=start, to_ts=end)])
    out = []
    _check_video_segments([ep], 30, out, {cam: {"dtype": "video", "info": {"video.fps": 10}}})
    assert bool(out) == bad, [f.message for f in out]
