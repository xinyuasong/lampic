"""WP2 offline unit tests: OpenPI adapter (WP2A) and GR00T adapter (WP2C)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from lampic.schema import Dataset, Episode
from lampic.setupcheck.groot import check_groot, find_groot_repo
from lampic.setupcheck.openpi import check_openpi, find_openpi_repo, make_bool_mask


def _make_libero_ds(root: str, close_val: float, open_val: float) -> Dataset:
    """Synthetic LIBERO dataset where fingers stop at a mid-range object on close_val."""
    eps = []
    for k in range(4):
        T = 80
        cmd = np.full(T, open_val, dtype=np.float64)
        cmd[20:60] = close_val
        # Fingers move from open (0.04) toward object (0.02) when closing, never reaching 0.0
        q = np.full(T, 0.04, dtype=np.float64)
        q[22:60] = 0.02
        state = np.zeros((T, 8), dtype=np.float64)
        state[:, 6] = q
        state[:, 7] = -q
        action = np.zeros((T, 7), dtype=np.float64)
        action[:, 6] = cmd
        eps.append(
            Episode(
                index=k,
                fps=20.0,
                t=np.arange(T) / 20.0,
                signals={"observation.state": state, "action": action},
                names={
                    "observation.state": ["x", "y", "z", "rx", "ry", "rz", "gripper_l", "gripper_r"],
                    "action": ["x", "y", "z", "rx", "ry", "rz", "gripper"],
                },
                frame_index=np.arange(T),
                videos=[],
            )
        )
    return Dataset(root=root, fmt="lerobot", version="2.1", fps=20.0, episodes=eps)


def _write_mini_openpi_repo(root: Path, *, flip_action: bool = False) -> Path:
    (root / "src/openpi/training").mkdir(parents=True, exist_ok=True)
    (root / "src/openpi/policies").mkdir(parents=True, exist_ok=True)
    (root / "examples/libero").mkdir(parents=True, exist_ok=True)
    (root / "src/openpi/training/config.py").write_text(
        '''import dataclasses

@dataclasses.dataclass(frozen=True)
class LeRobotLiberoDataConfig:
    extra_delta_transform: bool = False

    def create(self, assets_dirs, model_config):
        data_transforms = _transforms.Group(
            inputs=[libero_policy.LiberoInputs(model_type=model_config.model_type)],
            outputs=[libero_policy.LiberoOutputs()],
        )
        if self.extra_delta_transform:
            delta_action_mask = _transforms.make_bool_mask(6, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )
        return data_transforms

@dataclasses.dataclass(frozen=True)
class UnknownDataConfig:
    def create(self, assets_dirs, model_config):
        return _transforms.Group(inputs=[custom_unknown_transform()])

_CONFIGS = [
    TrainConfig(
        name="pi0_libero",
        data=LeRobotLiberoDataConfig(repo_id="physical-intelligence/libero", extra_delta_transform=True),
    ),
    TrainConfig(
        name="broken_unknown",
        data=UnknownDataConfig(),
    ),
]
''',
        encoding="utf-8",
    )
    flip_lines = (
        '        if "actions" in data:\n'
        '            actions = np.asarray(data["actions"]).copy()\n'
        '            actions[..., 6] *= -1\n'
        '            inputs["actions"] = actions\n'
        if flip_action
        else '        if "actions" in data:\n            inputs["actions"] = data["actions"]\n'
    )
    (root / "src/openpi/policies/libero_policy.py").write_text(
        f'''import dataclasses
import numpy as np

@dataclasses.dataclass(frozen=True)
class LiberoInputs:
    model_type: str = "PI0"

    def __call__(self, data: dict) -> dict:
        inputs = {{"state": data["observation/state"]}}
{flip_lines}        return inputs

@dataclasses.dataclass(frozen=True)
class LiberoOutputs:
    def __call__(self, data: dict) -> dict:
        return {{"actions": np.asarray(data["actions"][..., :7])}}
''',
        encoding="utf-8",
    )
    (root / "examples/libero/main.py").write_text(
        'def eval_libero(env, action):\n    return env.step(action.tolist())\n',
        encoding="utf-8",
    )
    return root


def test_wp2_openpi_libero_ok_flipped_and_unreplayable(tmp_path: Path) -> None:
    assert make_bool_mask(6, -1) == (True, True, True, True, True, True, False)

    repo = _write_mini_openpi_repo(tmp_path / "openpi_ok", flip_action=False)
    assert find_openpi_repo(str(repo / "examples")) == str(repo)

    # 1. Matching LIBERO convention (-1 open, +1 close) -> OK
    ds_ok = _make_libero_ds(str(tmp_path / "ds_ok"), close_val=1.0, open_val=-1.0)
    r_ok = check_openpi(ds_ok, str(repo), "pi0_libero", closes_at=1.0)
    assert r_ok.status == "ok"
    assert any("DeltaActions" in ln for ln in r_ok.lines)

    # 2. Inverted dataset (0 close, 1 open) -> GRIPPER FLIPPED
    ds_inv = _make_libero_ds(str(tmp_path / "ds_inv"), close_val=0.0, open_val=1.0)
    r_inv = check_openpi(ds_inv, str(repo), "pi0_libero", closes_at=0.0)
    assert r_inv.status == "mismatch"
    assert any("GRIPPER FLIPPED" in ln for ln in r_inv.lines)

    # 3. Broken libero_policy.py with actions[..., 6] *= -1 -> GRIPPER FLIPPED naming file:line
    repo_brk = _write_mini_openpi_repo(tmp_path / "openpi_brk", flip_action=True)
    r_brk = check_openpi(ds_ok, str(repo_brk), "pi0_libero", closes_at=1.0)
    assert r_brk.status == "mismatch"
    assert any("libero_policy.py:" in ln for ln in r_brk.lines)

    # 4. Unreplayable custom transform -> unknown (exit 2) naming config.py:line
    r_unk = check_openpi(ds_ok, str(repo), "broken_unknown", closes_at=1.0)
    assert r_unk.status == "unknown"
    assert any("config.py:" in ln for ln in r_unk.lines)


def _write_mini_groot_repo(root: Path, *, extra_invert: bool = False) -> Path:
    (root / "gr00t/eval/sim/LIBERO").mkdir(parents=True, exist_ok=True)
    (root / "examples/LIBERO").mkdir(parents=True, exist_ok=True)
    extra = "        action_vector = invert_gripper_action(action_vector)\n" if extra_invert else ""
    (root / "gr00t/eval/sim/LIBERO/libero_env.py").write_text(
        f'''import numpy as np

def normalize_gripper_action(action, binarize=True):
    orig_low, orig_high = 0.0, 1.0
    action[..., -1] = 2 * (action[..., -1] - orig_low) / (orig_high - orig_low) - 1
    if binarize:
        action[..., -1] = np.sign(action[..., -1])
    return action

def invert_gripper_action(action):
    action[..., -1] = action[..., -1] * -1.0
    return action

class LiberoEnv:
    def step(self, action):
        action_vector = np.concatenate([action["action.gripper"]], axis=0)
        action_vector = normalize_gripper_action(action_vector)
        action_vector = invert_gripper_action(action_vector)
{extra}        return self._env.step(action_vector)
''',
        encoding="utf-8",
    )
    (root / "examples/LIBERO/modality.json").write_text(
        json.dumps({"action": {"gripper": {"start": 6, "end": 7}}}),
        encoding="utf-8",
    )
    return root


def test_wp2_groot_libero_deploy_ok_and_broken_flip(tmp_path: Path) -> None:
    repo = _write_mini_groot_repo(tmp_path / "groot_ok", extra_invert=False)
    assert find_groot_repo(str(repo / "examples")) == str(repo)

    # 0 close / 1 open -> normalize (-1 / +1) -> invert (+1 / -1) -> OK (deploy side)
    ds = _make_libero_ds(str(tmp_path / "ds_groot"), close_val=0.0, open_val=1.0)
    r_ok = check_groot(ds, str(repo), closes_at=0.0)
    assert r_ok.status == "ok"
    assert any("train side not checked" in ln for ln in r_ok.lines)

    # Extra invert_gripper_action -> GRIPPER FLIPPED at deploy naming libero_env.py:<line>
    repo_brk = _write_mini_groot_repo(tmp_path / "groot_brk", extra_invert=True)
    r_brk = check_groot(ds, str(repo_brk), closes_at=0.0)
    assert r_brk.status == "mismatch"
    assert any("libero_env.py:" in ln for ln in r_brk.lines)
    assert any("train side not checked" in ln for ln in r_brk.lines)


def test_wp2_libero_eval_passthrough_is_really_checked(tmp_path) -> None:
    """An env.step call is not enough: an edit to the action before it is replayed, or it means 'not checked'."""
    from lampic.setupcheck.openpi import OpenPI
    from lampic.setupcheck.pyreplay import Unsupported

    def close():
        return OpenPI(str(tmp_path)).libero_command(np.array([0, 0, 0, 0, 0, 0, 1.0]))

    (tmp_path / "src/openpi/training").mkdir(parents=True)
    (tmp_path / "src/openpi/training/config.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "examples/libero").mkdir(parents=True)
    main = tmp_path / "examples/libero/main.py"
    base = (
        "import collections\n"
        "def run(client, env, element):\n"
        "    action_plan = collections.deque()\n"
        "    action_chunk = client.infer(element)['actions']\n"
        "    action_plan.extend(action_chunk[:5])\n"
        "    action = action_plan.popleft()\n"
        "{extra}"
        "    obs, reward, done, info = env.step(action.tolist())\n"
    )
    main.write_text(base.format(extra=""), encoding="utf-8")
    assert close() == (1.0, "examples/libero/main.py:7 sends the policy action to env.step unchanged")
    for extra, sent in (("    action[-1] *= -1\n", -1), ("    action = 1 - action\n", 0)):
        main.write_text(base.format(extra=extra), encoding="utf-8")
        value, how = close()
        assert value == sent and how == f"examples/libero/main.py:7 {extra.strip()}"
    for extra in ("    action_chunk[..., 6] = -action_chunk[..., 6]\n", "    action = smooth(action)\n"):
        main.write_text(base.format(extra=extra), encoding="utf-8")
        with pytest.raises(Unsupported, match="examples/libero/main.py:7"):
            close()
