"""0.7.8: grippers, a slower camera, and comparisons of two runs that 0.7.7 judged right."""
import json
import struct

import numpy as np
import pytest

from lampic.diff_runs import diff_runs
from lampic.engine import run_audit
from lampic.live import LiveSupervisor
from lampic.schema import Dataset, Episode, VideoRef

I = np.arange(150)
T = I / 30


def _ep(k, x, u, more=None):
    arm = np.sin(2 * T + k)
    names = ["elbow", "gripper"]
    return Episode(k, 30, T, I, {"observation.state": np.c_[arm, x], "action": np.c_[arm, u]} | (more or {}),
                   {"observation.state": names, "action": names}, [])


def _audit(eps, **kw):
    return run_audit(Dataset(".", "lerobot", "v2.1", 30, eps), video=False, **kw)


def _grip(a):
    return {f.code: f for f in a.findings if f.check == "gripper"}


# ---- which way a gripper closes

@pytest.mark.parametrize("tops", [[75] * 5 + [80], [80] * 5 + [75], [78, 80, 75, 79, 72, 80],
                                  *([w] * 5 + [80] for w in (70, 66, 64, 62, 60, 50, 40)), [80] * 5 + [50], [80, 70, 60, 50, 40, 66]])
@pytest.mark.parametrize("empty", [True, False], ids=["also closes empty", "always on an object"])
def test_jaws_that_open_less_far_in_some_takes_close_the_same_way(tops, empty):
    """The command is 1 for open and 0 for closed. It grips a 25 mm object, and in some takes also closes empty."""
    u = np.where(((I >= 45) & (I < 72)) | ((I >= 105) & (I < 124)), 0.0, 1.0)
    eps = []
    for k, top in enumerate(tops):
        end = 0 if empty or k == 2 else 25 + k
        eps.append(_ep(k, np.interp(I, [0, 45, 52, 72, 79, 105, 112, 124, 131], [top, top, 25, 25, top, top, end, end, top]), u))
    a = _audit(eps, target="openvla")
    assert "gripper.convention_mismatch" not in _grip(a) and not a.quarantined, [f.message for f in a.findings]


@pytest.mark.parametrize("tops", [[60] * 5 + [80], [80] * 7 + [45]])
def test_jaws_that_always_close_empty_show_no_direction_and_no_flip(tops):
    u = np.where(((I >= 45) & (I < 72)) | ((I >= 105) & (I < 124)), 0.0, 1.0)
    eps = [_ep(k, np.interp(I, [0, 45, 52, 72, 79, 105, 112, 124, 131], [t, t, 0, 0, t, t, 0, 0, t]), u) for k, t in enumerate(tops)]
    a = _audit(eps, target="openvla")
    assert "gripper.convention_mismatch" not in _grip(a) and not a.quarantined, [f.message for f in a.findings]


def _follow(k, scale=80, lag=0, stop=True, base=0.0, bend=1.0):
    """A command from 0 to 1, and jaws whose width in mm follows it. The first grasp stops on an object."""
    u = np.interp(I, [0, 20, 50, 75, 100, 120, 140], [1, 1, 0, 0, 1, 0, 1])
    x = base + scale * np.r_[np.full(lag, u[0]), u[:150 - lag]] ** bend
    if stop:
        x[20:100] = np.maximum(x[20:100], base + 32 + k)
    return _ep(k, x, u)


@pytest.mark.parametrize("kw", [{}, {"lag": 4}, {"base": 5.0}], ids=["at once", "4 rows late", "never quite closed"])
def test_a_width_that_follows_the_command_shows_the_direction_in_another_unit(kw):
    eps = [_follow(k, **kw) for k in range(5)]
    assert "gripper.convention_mismatch" in _grip(_audit(eps, target="droid"))
    assert "gripper.convention_mismatch" not in _grip(_audit(eps, target="openvla"))
    s = LiveSupervisor(".", video=False, target="droid")
    assert [s.audit_episode(e).verdict for e in eps][-1] != "pass"


@pytest.mark.parametrize("width", [66, 50])
def test_jaws_that_cannot_open_as_far_as_asked_are_not_turned_round(width):
    """One take opens to 80 mm. In the others something keeps them from opening further than WIDTH."""
    eps = [_follow(k) for k in range(6)]
    for e in eps[1:]:
        x = e.signals["observation.state"]
        x[:, 1] = np.minimum(x[:, 1], width)
    a = _audit(eps, target="openvla")
    assert "gripper.convention_mismatch" not in _grip(a) and not a.quarantined, [f.message for f in a.findings]


@pytest.mark.parametrize("kw", [{"stop": False}, {"stop": False, "bend": 2.0}, {"stop": False, "lag": 5}])
def test_jaws_that_only_follow_show_no_direction(kw):
    g = _grip(_audit([_follow(k, **kw) for k in range(5)], target="droid"))
    assert "gripper.convention_mismatch" not in g and "gripper.unknown" in g


# ---- an episode on another scale

@pytest.mark.parametrize("times, bad", [(100, True), (1, False)])
def test_a_scale_error_is_seen_when_most_takes_hardly_move_the_gripper(times, bad):
    eps = []
    for k in range(6):
        x = 0.8 + 0.01 * np.sin(T * 3 + k) if k < 4 else 0.5 + 0.4 * np.cos(T * 2)
        if k == 5:
            x = x * times
        eps.append(_ep(k, x, x.copy()))
    assert (5 in _audit(eps).quarantined) == bad


def test_two_takes_that_open_a_gripper_wide_are_on_one_scale():
    """It stays nearly closed in the others."""
    eps = []
    for k in range(8):
        x = 0.05 + 0.005 * k + 0.0005 * np.sin(T * 3)
        if k >= 6:
            x = x + (0.44 if k == 6 else 0.62) * ((I > 60) & (I < 100))
        eps.append(_ep(k, x, x.copy()))
    assert not _audit(eps).quarantined


def test_a_small_correction_on_another_scale_is_seen():
    """Three takes grasp, seven only correct by a little, and so does the last one, saved 100 times too big."""
    eps = []
    for k in range(11):
        x = 60 + 35 * np.cos(2 * T + k) if k < 3 else 83 + k / 3 + 1.5 * np.sin(3 * T)
        eps.append(_ep(k, x * (100 if k == 10 else 1), x * (100 if k == 10 else 1)))
    assert 10 in _audit(eps).quarantined


def _steps(presets, times):
    """Takes that use the whole range in steps of 0.2, then one with three positions, right and on another scale."""
    eps = [_ep(k, x, x.copy()) for k in range(4) for x in [np.round((50 + 40 * np.cos(2 * T + k)) * 5) / 5]]
    p = np.tile(np.repeat(presets, 10), 3)
    return _audit([*eps, _ep(4, p, p.copy()), _ep(5, p * times, p * times)])


def test_three_positions_on_another_scale_are_no_encoder_noise():
    assert 5 in _steps([10.0, 30.0, 50.0, 30.0, 10.0], 0.01).quarantined


def test_an_idle_gripper_that_flickers_by_one_step_is_not_held():
    eps = [_ep(k, x, x.copy()) for k in range(5) for x in [np.round((50 + 50 * np.cos(2 * T + k)) * 5) / 5]]
    x = np.where(I % 7 == 0, 0.2, 0.4)
    assert 5 not in _audit([*eps, _ep(5, x, x.copy())]).quarantined


@pytest.mark.parametrize("late, early", [(15, 6), (6, 15)], ids=["closes late", "opens late"])
def test_jaws_that_start_late_show_no_direction(late, early):
    """They stop at one thin object, so there is nothing to see but how long they wait. A wait to open says as much as a wait to close."""
    k = np.arange(180)
    u = ((k < 30) | (k >= 120)).astype(float)
    eps = []
    for i in range(4):
        end = 10 if i else 0
        x = np.interp(k, [30 + late, 50 + late, 120 + early, 140 + early], [80, end, end, 80])
        arm = np.cos(k / 60 + i)
        names = ["elbow", "gripper"]
        eps.append(Episode(i, 60, k / 60, k, {"observation.state": np.c_[arm, x], "action": np.c_[arm, u]},
                           {"observation.state": names, "action": names}, []))
    g = _grip(_audit(eps, target="droid"))
    assert "gripper.convention" not in g and "cannot confirm" in g["gripper.range_mismatch"].message


# ---- two channels that belong together

def test_swapped_grippers_are_seen_when_one_changes_a_few_times():
    t = np.arange(300) / 30
    names = ["left_gripper", "right_gripper"]
    eps = []
    for i in range(5):
        a = 0.5 + 0.3 * np.sin(1.5 * t + i) if i < 4 else np.repeat([0.2, 0.5, 0.8, 0.5, 0.2], 60)
        b = 0.5 + 0.3 * np.cos(2 * t - i)
        u = np.c_[a, 0.5 + 1.2 * (b - 0.5)]
        eps.append(Episode(i, 30, t, None, {"observation.state": np.c_[a, b], "action": u if i < 4 else u[:, ::-1]},
                           {"observation.state": names, "action": names}, []))
    assert any(f.code == "schema.key_swap" and f.episode == 4 for f in _audit(eps).findings)


def test_two_grippers_that_read_0_at_once_are_told_when_one_never_gets_there():
    t = np.arange(180) / 30
    names = ["left_gripper", "right_gripper"]
    u = np.c_[0.45 + 0.4 * np.sin(t), 0.65 + 0.2 * np.cos(t)]
    x = u.copy()
    x[60:66] = 0
    ep = Episode(0, 30, t, None, {"observation.state": x, "action": u}, {"observation.state": names, "action": names}, [])
    assert any(f.code == "spikes.zero_frame" for f in _audit([ep]).findings)


# ---- a robot whose points on the fingers are recorded

@pytest.mark.parametrize("robot, held", [("stretch", False), ("hello_robot_stretch", False), ("stretchsense_glove", True)])
def test_the_fingertips_of_a_robot_are_no_tracked_hand(robot, held):
    width = np.interp(I, [0, 40, 110, 149], [0.08, 0.03, 0.03, 0.08])
    tip = np.c_[0.01 + 0 * T, width / 2, 0.08 + 0 * T]
    names = ["lift", "gripper"] if not held else ["hand_x", "hand_y"]
    q = np.c_[0.2 + 0.1 * T, width]
    ep = Episode(0, 30, T, I, {"observation.state": q, "action": q.copy(), "observation.hand_keypoints": np.c_[tip, tip * [1, -1, 1]]},
                 {"observation.state": names, "action": names}, [])
    a = run_audit(Dataset(".", "lerobot", "v2.1", 30, [ep], robot_type=robot), video=False)
    assert (0 in a.quarantined) == held


# ---- a camera slower than the rows

def _pictures(rows, rate, camera, unfinished):
    """How many a recorder saves that starts one every 1 / CAMERA s, with or without the last one that it began."""
    began = [k for k in range(rows) if k / camera <= (rows - 1) / rate + 1e-9]
    return len(began) if unfinished else len(began) - 1


@pytest.mark.parametrize("rows, rate, camera", [(60, 30, 10), (121, 30, 20), (252, 50, 25), (252, 50, 10), (251, 50, 25), (251, 50, 10), (302, 60, 30),
                                                (301, 60, 30), (252, 50, 30)])
@pytest.mark.parametrize("unfinished, lost, told", [(True, 0, False), (True, 1, False), (True, 2, True), (False, 0, False), (False, 1, True)])
def test_a_slower_camera_that_stops_early_is_told(tmp_path, rows, rate, camera, unfinished, lost, told):
    """The last picture may be missing, because it began a moment before the end. Two are a loss."""
    av = pytest.importorskip("av")
    path = str(tmp_path / "front.mp4")
    with av.open(path, "w") as out:
        s = out.add_stream("mpeg4", rate=camera)
        s.width, s.height, s.pix_fmt = 96, 64, "yuv420p"
        for k in range(_pictures(rows, rate, camera, unfinished) - lost):
            rgb = np.full((64, 96, 3), 40, np.uint8)
            rgb[16:48, k % 70:k % 70 + 20] = 200
            for p in s.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
                out.mux(p)
        for p in s.encode():
            out.mux(p)
    i = np.arange(rows)
    q = (0.1 + i / rows)[:, None]
    ep = Episode(0, rate, i / rate, i, {"observation.state": q, "action": q.copy()}, {"observation.state": ["elbow"], "action": ["elbow"]},
                 [VideoRef("front", "mp4", path)])
    r = LiveSupervisor(".").audit_episode(ep, features={"front": {"dtype": "video", "info": {"video.fps": camera}}})
    assert any(f.code == "video.missing_frames" for f in r.findings) == told, [f.message for f in r.findings]


# ---- two runs: OpenVLA

SINGLE = "def single(traj):\n    return traj\n"
RIGHT = "def right(traj):\n    traj['action'] = traj['action'][:, 7:]\n    return traj\n"
FAST = "def fast(traj):\n    traj['action'] = tf.concat([traj['action'][:, :-1] * 2, traj['action'][:, -1:]], axis=1)\n    return traj\n"


def _vla(tmp_path, table, runs):
    """RUNS: (key, widths of the episodes in its recording) for each side."""
    h5py = pytest.importorskip("h5py")
    rlds = tmp_path / "prismatic/vla/datasets/rlds"
    (rlds / "oxe").mkdir(parents=True)
    (rlds / "utils").mkdir()
    (rlds / "utils/data_utils.py").write_text("")
    (rlds / "oxe/transforms.py").write_text("import tensorflow as tf\n" + SINGLE + RIGHT + FAST + f"OXE_STANDARDIZATION_TRANSFORMS = {table}\n")
    files = []
    for n, (key, widths) in enumerate(runs):
        data = tmp_path / f"data{n}"
        data.mkdir()
        for i, width in enumerate(widths):
            a = np.zeros((60, width))
            a[:, 0] = a[:, -7] = np.linspace(0, 0.5, 60)
            a[30:, -1] = 1
            with h5py.File(data / f"ep{i}.h5", "w") as f:
                f["action"] = a
        run = tmp_path / f"{n}.json"
        run.write_text(json.dumps({"stack": "openvla", "repo": str(tmp_path), "dataset": str(data), "key": key, "closes_at": 0}))
        files.append(str(run))
    doc, _ = diff_runs(*files, str(tmp_path / "out"))
    return next(r for r in doc["rows"] if "transform" in r["setting"].lower())


@pytest.mark.parametrize("runs", [[("one", [7]), ("two", [14])], [("two", [14]), ("one", [7])]])
def test_one_arm_and_two_arms_are_compared_without_a_crash(tmp_path, runs):
    row = _vla(tmp_path, "{'one': single, 'two': right}", runs)
    assert row["status"] == "differs" and "; the arm " in row["bad"], row


def test_a_recording_with_two_widths_is_compared_with_itself(tmp_path):
    row = _vla(tmp_path, "{'one': single}", [("one", [7, 8]), ("one", [7, 8])])
    assert row["status"] == "same", row


def test_a_faster_arm_is_seen_in_a_recording_with_two_widths(tmp_path):
    row = _vla(tmp_path, "{'one': single, 'two': fast}", [("one", [7, 8]), ("two", [7, 8])])
    assert row["status"] == "differs" and "arm values differ" in row["bad"], row


# ---- two runs: LeRobot

STATE = {"observation.state": {"type": "STATE", "shape": [1]}}


def _stats(path, feature, values):
    header, data = {}, b""
    for stat, value in values.items():
        header[f"{feature}.{stat}"] = {"dtype": "F32", "shape": [1], "data_offsets": [len(data), len(data) + 4]}
        data += struct.pack("<f", value)
    h = json.dumps(header).encode()
    h += b" " * (-len(h) % 8)
    path.write_bytes(struct.pack("<Q", len(h)) + h + data)


def _pair(tmp_path, make):
    """MAKE(side, folder) writes the checkpoint and returns what else the run file says."""
    files = []
    for i in (0, 1):
        folder = tmp_path / f"p{i}"
        folder.mkdir()
        more = make(i, folder) or {}
        run = tmp_path / f"{i}.json"
        run.write_text(json.dumps({"stack": "lerobot", "policy": str(folder)} | more))
        files.append(str(run))
    return diff_runs(*files, str(tmp_path / "out"))[0]


def _row(doc, setting):
    return next(r for r in doc["rows"] if r["setting"] == setting)


@pytest.mark.parametrize("mean, status", [(10, "differs"), (0, "not_compared")])
def test_input_stats_are_compared_when_one_side_has_no_output_stats(tmp_path, mean, status):
    def make(i, folder):
        (folder / "config.json").write_text(json.dumps({"type": "act", "input_features": STATE, "normalization_mapping": {"STATE": "MEAN_STD"}}))
        (folder / "train_config.json").write_text(json.dumps({"batch_size": 8, "steps": 1000}))
        _stats(folder / "normalizer.safetensors", "observation.state", {"mean": mean * i, "std": 1})
        if i == 0:
            _stats(folder / "postprocessor_unnormalizer.safetensors", "action", {"mean": 0, "std": 1})
    row = _row(_pair(tmp_path, make), "Normalization stats")
    assert row["status"].replace(" ", "_") == status, row


@pytest.mark.parametrize("mode, status", [("IDENTITY", "same"), ("MEAN_STD", "differs"), ("MIN_MAX", "same")])
def test_missing_stats_count_only_when_they_are_used(tmp_path, mode, status):
    def make(i, folder):
        (folder / "config.json").write_text(json.dumps({"type": "act", "input_features": STATE}))
        (folder / "train_config.json").write_text(json.dumps({"batch_size": 8, "steps": 1000}))
        (folder / "policy_preprocessor.json").write_text(json.dumps({"steps": [{
            "registry_name": "normalizer_processor", "config": {"features": STATE, "norm_map": {"STATE": mode}},
            "state_file": "normalizer.safetensors"}]}))
        _stats(folder / "normalizer.safetensors", "observation.state", {"min": -1, "max": 1} | ({"mean": 0, "std": 0.5} if i == 0 else {}))
    row = _row(_pair(tmp_path, make), "Normalization stats")
    assert row["status"] == status, row


CAMS = {"observation.state": {"type": "STATE", "shape": [6]}, "observation.images.front": {"type": "VISUAL", "shape": [3, 64, 64]}}


def _trained_on(tmp_path, runs, trained=("left", "right")):
    def make(i, folder):
        (folder / "config.json").write_text(json.dumps({"type": "act", "input_features": CAMS}))
        (folder / "train_config.json").write_text(json.dumps({"rename_map": {f"observation.images.{trained[i]}": "observation.images.front"}}))
        return {"rename_map": runs[i]} if runs else {}
    return _pair(tmp_path, make)["differences"]


def test_a_changed_training_camera_is_told_beside_another_change(tmp_path):
    assert "rename_map" in _trained_on(tmp_path, [{f"observation.arm{i}": "observation.state"} for i in (0, 1)])


def test_a_changed_camera_is_told_once(tmp_path):
    said = _trained_on(tmp_path, [{f"observation.images.{c}": "observation.images.front"} for c in ("left", "right")])
    assert "Camera mapping" in said and "rename_map" not in said


@pytest.mark.parametrize("columns", [["observation.qpos"], ["observation.qpos", "observation.joints"], None])
def test_the_order_of_a_mapping_makes_no_difference(tmp_path, columns):
    keys = ["observation.qpos", "observation.joints"]
    more = {}
    if columns:
        (tmp_path / "data/meta").mkdir(parents=True)
        (tmp_path / "data/meta/info.json").write_text(json.dumps({"features": {c: {"dtype": "float32", "shape": [6]} for c in columns}}))
        more = {"dataset": str(tmp_path / "data")}

    def make(i, folder):
        (folder / "config.json").write_text(json.dumps({"type": "act", "input_features": STATE}))
        (folder / "train_config.json").write_text(json.dumps({"batch_size": 8, "steps": 1000}))
        return more | {"rename_map": dict.fromkeys(keys[::-1] if i else keys, "observation.state")}
    assert "Other inputs" not in _pair(tmp_path, make)["differences"]


@pytest.mark.parametrize("named", ["by the run", "by the checkpoint", "by nobody", "by the checkpoint, gone"])
def test_the_camera_that_the_training_set_has_is_shown(tmp_path, named):
    """The map names two cameras for one input, and one of them isn't in the set."""
    import synth
    data = synth.write_v21(str(tmp_path / "data"), n_episodes=1, n_frames=40)
    slot, front, overhead = (f"observation.images.{c}" for c in ("main", "front", "overhead"))

    def make(i, folder):
        (folder / "config.json").write_text(json.dumps({"type": "act", "input_features": {slot: {"type": "VISUAL"}}}))
        where = str(tmp_path / "gone") if "gone" in named else data
        (folder / "train_config.json").write_text(json.dumps({"dataset": {"repo_id": where}} if "checkpoint" in named else {}))
        return {"rename_map": {overhead: slot, front: slot}} | ({"dataset": data} if named == "by the run" else {})
    cam = _pair(tmp_path, make)["cameras"][slot]["good"]
    assert cam["source_key"] == (front if named in ("by the run", "by the checkpoint") else f"{front} or {overhead}"), cam
