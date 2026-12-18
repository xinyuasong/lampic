"""lampic setup-check: replay a training stack's own gripper code on a recording."""
import os

import pytest
import synth

from lampic.cli import main
from lampic.loaders import load
from lampic.setupcheck.check import check_openvla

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


CONFIGS = '''from prismatic.vla.datasets.rlds.oxe.utils import ActionEncoding

OXE_DATASET_CONFIGS = {
    "libero_10_no_noops": {"image_obs_keys": {"primary": "image"}, "action_encoding": ActionEncoding.EEF_POS},
}
'''
MATERIALIZE = '''def make_oxe_dataset_kwargs(dataset_name):
    dataset_kwargs = deepcopy(OXE_DATASET_CONFIGS[dataset_name])
    if dataset_kwargs["action_encoding"] is ActionEncoding.EEF_POS:
        dataset_kwargs["absolute_action_mask"] = [False] * 6 + [True]
        dataset_kwargs["action_normalization_mask"] = [True] * 6 + [{NORM}]
    return dataset_kwargs
'''
TOKENIZER = '''import numpy as np


class ActionTokenizer:
    def __init__(self, tokenizer, bins: int = 256, min_action: int = -1, max_action: int = 1) -> None:
        self.min_action, self.max_action = min_action, max_action

    def __call__(self, action):
        action = np.clip(action, a_min=float(self.min_action), a_max=float(self.max_action))
        return action
'''


def fake_openvla(root, grip=STOCK, extra="", config=True, norm_gripper=False):
    files = {"prismatic/vla/datasets/rlds/oxe/transforms.py": TRANSFORMS.replace("{GRIP}", grip),
             "prismatic/vla/datasets/rlds/utils/data_utils.py": DATA_UTILS,
             "experiments/robot/robot_utils.py": ROBOT_UTILS,
             "experiments/robot/libero/run_libero_eval.py": EVAL.replace("{EXTRA}", extra)}
    if config:
        files.update({"prismatic/vla/datasets/rlds/oxe/configs.py": CONFIGS,
                      "prismatic/vla/datasets/rlds/oxe/materialize.py": MATERIALIZE.replace("{NORM}",
                                                                                            str(norm_gripper)),
                      "prismatic/vla/action_tokenizer.py": TOKENIZER})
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


NO_CLIP = "invert_gripper_actions(gripper_action)"             # 1 - x on -1..1 gives 0..2
SHIFTED = "invert_gripper_actions(tf.clip_by_value(gripper_action, 0, 1)) + 1"   # 1..2


def test_range_0_to_2_clipped_by_tokenizer_is_ok(libero_like, tmp_path):
    """Removing the clip: 0..2 reaches training, the gripper is not normalized, the action tokenizer
    clips it to -1..1, so the model sees 0..1 and the robot gets the right command on every clear frame."""
    r = check_openvla(libero_like, fake_openvla(tmp_path, grip=NO_CLIP), "libero_10_no_noops", env="libero")
    assert r.status == "ok", r.lines
    rng = next(ln for ln in r.lines if ln.startswith("range"))
    assert "does not normalize" in rng and "clips to -1..1" in rng and rng.endswith("..1")
    assert r.data["frame_agreement"]["token"] >= 0.95


def test_range_squeezed_by_clip_is_caught(libero_like, tmp_path):
    r = check_openvla(libero_like, fake_openvla(tmp_path, grip=SHIFTED), "libero_10_no_noops", env="libero")
    assert r.status == "mismatch" and r.lines[-1].startswith("verdict    GRIPPER LOST"), r.lines
    assert "can't tell them apart" in r.fixes[0]


def test_range_normalized_gripper_still_breaks_eval(libero_like, tmp_path):
    """Normalizing the gripper saves training (the model sees -1..1), but unnormalized outputs are 1..2 and
    the eval code's normalize_gripper_action assumes 0..1, so the robot is always sent 'open'."""
    r = check_openvla(libero_like, fake_openvla(tmp_path, grip=SHIFTED, norm_gripper=True),
                      "libero_10_no_noops", env="libero")
    assert "normalizes the gripper" in next(ln for ln in r.lines if ln.startswith("range"))
    assert r.status == "mismatch" and r.lines[-1].startswith("verdict    GRIPPER WRONG at deploy"), r.lines
    assert r.fixes[0].startswith("experiments/robot/libero/run_libero_eval.py:7: the eval code turns")


def test_range_without_readable_config_is_unknown(libero_like, tmp_path):
    r = check_openvla(libero_like, fake_openvla(tmp_path, grip=NO_CLIP, config=False),
                      "libero_10_no_noops", env="libero")
    assert r.status == "unknown" and r.lines[-1].startswith("verdict    CANNOT TELL"), r.lines


def test_fix_blames_the_code_when_the_recording_follows_the_note(libero_like, flipped, tmp_path):
    r = check_openvla(libero_like, fake_openvla(tmp_path / "a", grip=CLIP_ONLY), "libero_10_no_noops")
    assert "follows the transform's own note" in r.fixes[0]
    r = check_openvla(flipped, fake_openvla(tmp_path / "b"), "libero_10_no_noops")
    assert "The recording is fine" in r.fixes[0]


def test_cli_checks_repo_and_key_before_any_download(tmp_path, capsys):
    # an HF id that would need the network: the checks must fail first, without downloading
    assert main(["setup-check", "someone/not-downloaded", "--repo", str(tmp_path / "nope"),
                 "--key", "libero_10_no_noops"]) == 2
    assert "does not exist" in capsys.readouterr().err
    repo = fake_openvla(tmp_path / "repo")
    assert main(["setup-check", "someone/not-downloaded", "--repo", repo, "--key", "libero_typo"]) == 2
    assert "not in OXE_STANDARDIZATION_TRANSFORMS" in capsys.readouterr().err


def test_hf_rlds_folder_picked_by_key():
    from lampic.loaders.partial import _rlds_dirs

    files = ["README.md"] + [f"{n}/1.0.0/{f}" for n in ("libero_10_no_noops", "libero_goal_no_noops")
                             for f in ("features.json", "dataset_info.json", "x-train.tfrecord-00000-of-00002")]
    assert _rlds_dirs(files) == ["libero_10_no_noops/1.0.0", "libero_goal_no_noops/1.0.0"]
    hit = [d for d in _rlds_dirs(files) if "libero_10_no_noops" in d.split("/")]
    assert hit == ["libero_10_no_noops/1.0.0"]


def test_closes_at_when_grasps_cant_show_it(libero_like, tmp_path):
    import copy
    ds = copy.deepcopy(libero_like)
    for e in ds.episodes:          # no measured gripper: the physics can't tell
        e.state[:, -1] = 0.0
    repo = fake_openvla(tmp_path)
    r = check_openvla(ds, repo, "libero_10_no_noops", env="libero")
    assert r.status == "unknown" and "--closes-at" in r.lines[-1]
    r = check_openvla(ds, repo, "libero_10_no_noops", env="libero", closes_at=1)
    assert r.status == "ok" and "you said it closes at 1" in r.lines[1], r.lines
    r = check_openvla(ds, repo, "libero_10_no_noops", env="libero", closes_at=-1)
    assert r.status == "mismatch"


def test_match_keys_from_dataset_names():
    from lampic.setupcheck.detect import match_keys

    keys = ["libero_spatial_no_noops", "libero_object_no_noops", "libero_goal_no_noops", "libero_10_no_noops",
            "libero_90", "bridge_orig", "fractal20220817_data"]
    assert match_keys("IPEC-COMMUNITY/libero_10_no_noops_1.0.0_lerobot", keys) == ("libero_10_no_noops", [])
    assert match_keys("openvla/modified_libero_rlds/libero_object_no_noops", keys)[0] == "libero_object_no_noops"
    assert match_keys("lerobot/LIBERO_10-Cosmos3", keys) == ("libero_10_no_noops", [])
    key, choices = match_keys("physical-intelligence/libero", keys)
    assert key is None and "libero_10_no_noops" in choices and "bridge_orig" not in choices
    assert match_keys("someone/pick_cube", keys) == (None, [])


def test_cli_detects_repo_key_env_from_inside_checkout(tmp_path, monkeypatch):
    repo = fake_openvla(tmp_path / "openvla")
    monkeypatch.chdir(os.path.join(repo, "prismatic"))
    import argparse

    from lampic.cli import _detect_setup

    args = argparse.Namespace(repo=None, key=None, env=None, source="lerobot/LIBERO_10-Cosmos3", json=True)
    detected = []
    r, k, e = _detect_setup(args, detected)
    assert (r, k, e) == (repo, "libero_10_no_noops", "libero")
    assert all(d.startswith("detected   ") for d in detected) and len(detected) == 3
    args = argparse.Namespace(repo=None, key=None, env=None, source="physical-intelligence/libero", json=True)
    with pytest.raises(ValueError, match="pass --key: one of"):
        _detect_setup(args, [])


def test_ask_when_grasps_cant_show_it(libero_like, tmp_path):
    import copy
    ds = copy.deepcopy(libero_like)
    for e in ds.episodes:
        e.state[:, -1] = 0.0
    asked = []
    r = check_openvla(ds, fake_openvla(tmp_path), "libero_10_no_noops", env="libero",
                      ask=lambda name, lo, hi: asked.append((lo, hi)) or hi)
    assert asked and r.status == "ok" and "you said it closes at 0.891" in r.lines[1], r.lines
