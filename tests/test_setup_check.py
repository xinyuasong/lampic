"""lampic setup-check: replay a training stack's own gripper code on a recording."""
import os

import pytest

from lampic.cli import main
from lampic.loaders import load
from lampic.setupcheck.check import check_openvla

import synth

TRANSFORMS = '''from typing import Any, Dict
import tensorflow as tf
from prismatic.vla.datasets.rlds.utils.data_utils import invert_gripper_actions


def libero_dataset_transform(trajectory: Dict[str, Any]) -> Dict[str, Any]:
    # gripper action is in -1 (open)...1 (close) --> clip to 0...1, flip --> +1 = open, 0 = close
    gripper_action = trajectory["action"][:, -1:]
    gripper_action = {GRIP}

    trajectory["action"] = tf.concat(
        [
            trajectory["action"][:, :-1],
            gripper_action,
        ],
        axis=1,
    )
    return trajectory


OXE_STANDARDIZATION_TRANSFORMS = {
    "libero_10_no_noops": libero_dataset_transform,
}
'''
DATA_UTILS = '''import tensorflow as tf


def invert_gripper_actions(actions: tf.Tensor) -> tf.Tensor:
    return 1 - actions
'''
ROBOT_UTILS = '''import numpy as np


def normalize_gripper_action(action, binarize=True):
    orig_low, orig_high = 0.0, 1.0
    action[..., -1] = 2 * (action[..., -1] - orig_low) / (orig_high - orig_low) - 1
    if binarize:
        action[..., -1] = np.sign(action[..., -1])
    return action


def invert_gripper_action(action):
    action[..., -1] = action[..., -1] * -1.0
    return action
'''
EVAL = '''from experiments.robot.robot_utils import get_action, invert_gripper_action, normalize_gripper_action


def eval_libero(cfg):
    for t in range(10):
        action = get_action(cfg, model, observation, task_description, processor=processor)
        action = normalize_gripper_action(action, binarize=True)
        if cfg.model_family == "openvla":
            action = invert_gripper_action(action)
{EXTRA}        obs, reward, done, info = env.step(action.tolist())
'''
STOCK = "invert_gripper_actions(tf.clip_by_value(gripper_action, 0, 1))"
CLIP_ONLY = "tf.clip_by_value(gripper_action, 0, 1)"
EXTRA_FLIP = "        action = invert_gripper_action(action)\n"


def fake_openvla(root, grip=STOCK, extra=""):
    files = {"prismatic/vla/datasets/rlds/oxe/transforms.py": TRANSFORMS.replace("{GRIP}", grip),
             "prismatic/vla/datasets/rlds/utils/data_utils.py": DATA_UTILS,
             "experiments/robot/robot_utils.py": ROBOT_UTILS,
             "experiments/robot/libero/run_libero_eval.py": EVAL.replace("{EXTRA}", extra)}
    for rel, text in files.items():
        p = os.path.join(root, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            f.write(text)
    return str(root)


@pytest.fixture(scope="module")
def libero_like(tmp_path_factory):
    """Synthetic grasps re-expressed in LIBERO's command convention: -1 = open, +1 = close
    (the measured gripper gets the same affine map, so command and measurement stay in one unit)."""
    root = synth.write_v21(str(tmp_path_factory.mktemp("rec") / "ds"), n_episodes=10, seed=5, n_frames=160)
    ds = load(root, video=False)
    gripper_faults = {"nan", "gripper_flip", "glitch", "key_swap", "stuck_zero"}
    ds.episodes = [e for e in ds.episodes if synth.FAULTS.get(e.index) not in gripper_faults]
    for e in ds.episodes:
        e.action[:, -1] = 1 - 2 * (e.action[:, -1] - 5) / 55
        e.state[:, -1] = 1 - 2 * (e.state[:, -1] - 5) / 55
    return ds


@pytest.fixture(scope="module")
def flipped(libero_like):
    import copy
    ds = copy.deepcopy(libero_like)
    for e in ds.episodes:
        e.action[:, -1] = (1 - e.action[:, -1]) / 2   # 1 = open, 0 = close, like LIBERO_10-Cosmos3
        e.state[:, -1] = (1 - e.state[:, -1]) / 2
    return ds


def test_stock_config_passes(libero_like, tmp_path):
    r = check_openvla(libero_like, fake_openvla(tmp_path), "libero_10_no_noops", env="libero")
    assert r.status == "ok", r.lines
    assert r.data["taught_close"] < 0.5 < r.data["taught_open"] and r.data["robot_close"] == 1


def test_train_side_missing_flip_points_to_line(libero_like, tmp_path):
    r = check_openvla(libero_like, fake_openvla(tmp_path, grip=CLIP_ONLY), "libero_10_no_noops", env="libero")
    assert r.status == "mismatch"
    assert r.fixes[0].startswith("prismatic/vla/datasets/rlds/oxe/transforms.py:9:")
    assert "robot opens when the demonstrator closed" in r.lines[-1]


def test_deploy_side_extra_flip_points_to_line(libero_like, tmp_path):
    r = check_openvla(libero_like, fake_openvla(tmp_path, extra=EXTRA_FLIP), "libero_10_no_noops", env="libero")
    assert r.status == "mismatch" and r.data["train_matches_pretrained"]
    assert r.fixes == [r.fixes[0]] and r.fixes[0].startswith("experiments/robot/libero/run_libero_eval.py:10:")


def test_same_config_is_right_for_one_recording_wrong_for_another(flipped, tmp_path):
    stock = fake_openvla(tmp_path / "stock")
    clip = fake_openvla(tmp_path / "clip", grip=CLIP_ONLY)
    assert check_openvla(flipped, stock, "libero_10_no_noops", env="libero").status == "mismatch"
    assert check_openvla(flipped, clip, "libero_10_no_noops", env="libero").status == "ok"


def test_unknown_key_and_unreadable_code(libero_like, tmp_path):
    repo = fake_openvla(tmp_path)
    assert check_openvla(libero_like, repo, "bridge_orig").status == "unknown"
    bad = fake_openvla(tmp_path / "bad", grip="tf.py_function(lambda x: x, [gripper_action], tf.float32)")
    r = check_openvla(libero_like, bad, "libero_10_no_noops")
    assert r.status == "unknown" and "could not replay" in r.lines[-1]


def test_cli_exit_codes(tmp_path, capsys):
    root = synth.write_v21(str(tmp_path / "ds"), n_episodes=4, seed=5, n_frames=160)
    repo = fake_openvla(tmp_path / "ov")
    # raw synthetic gripper runs 5..60 (bigger = open): clipped to 0..1 it is always 1, so no grasp survives
    rc = main(["setup-check", root, "--repo", repo, "--key", "libero_10_no_noops", "--env", "libero", "--quiet"])
    assert rc in (1, 2)
    assert main(["setup-check", root, "--repo", str(tmp_path / "nope"), "--key", "x", "--quiet"]) == 2


ROBOT_UTILS_OFT = '''import numpy as np


def normalize_gripper_action(action, binarize=True):
    normalized_action = action.copy()
    orig_low, orig_high = 0.0, 1.0
    normalized_action[..., -1] = 2 * (normalized_action[..., -1] - orig_low) / (orig_high - orig_low) - 1
    if binarize:
        normalized_action[..., -1] = np.sign(normalized_action[..., -1])
    return normalized_action


def invert_gripper_action(action: np.ndarray) -> np.ndarray:
    inverted_action = action.copy()
    inverted_action[..., -1] *= -1.0
    return inverted_action
'''


def test_openvla_oft_style_copy_helpers(libero_like, tmp_path):
    repo = fake_openvla(tmp_path)
    with open(os.path.join(repo, "experiments/robot/robot_utils.py"), "w") as f:
        f.write(ROBOT_UTILS_OFT)
    r = check_openvla(libero_like, repo, "libero_10_no_noops", env="libero")
    assert r.status == "ok" and r.data["robot_close"] == 1, r.lines
