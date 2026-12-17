"""Unit tests for WP-T: LeRobot train-vs-eval check (task text, camera mapping, post-rename inputs)."""
from __future__ import annotations

import json
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from lampic.cli import main
from lampic.setupcheck.lerobot import _score_camera_assignment, check_lerobot, closest_task


def _make_fake_policy(root, *, train_ds: str | None = None, rename_map: dict | None = None) -> str:
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "type": "smolvla",
        "input_features": {
            "observation.state": {"type": "STATE", "shape": [16]},
            "observation.images.camera1": {"type": "VISUAL", "shape": [3, 256, 256]},
            "observation.images.camera2": {"type": "VISUAL", "shape": [3, 256, 256]},
            "observation.images.camera3": {"type": "VISUAL", "shape": [3, 256, 256]},
        },
        "output_features": {"action": {"type": "ACTION", "shape": [12]}},
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    rmap = rename_map if rename_map is not None else {
        "observation.images.robot0_agentview_left": "observation.images.camera1",
        "observation.images.robot0_agentview_right": "observation.images.camera2",
        "observation.images.robot0_eye_in_hand": "observation.images.camera3",
    }
    pre = {
        "name": "policy_preprocessor",
        "steps": [
            {"registry_name": "rename_observations_processor", "config": {"rename_map": rmap}},
        ],
    }
    (root / "policy_preprocessor.json").write_text(json.dumps(pre), encoding="utf-8")
    if train_ds is not None:
        (root / "train_config.json").write_text(
            json.dumps({"dataset": {"repo_id": train_ds}}), encoding="utf-8",
        )
    return str(root)


def _make_fake_dataset(root, *, tasks: list[str] | None = None, extra_cam: str | None = None) -> str:
    meta = root / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    features = {
        "observation.state": {"dtype": "float32", "shape": [16]},
        "observation.images.robot0_agentview_left": {"dtype": "video", "shape": [256, 256, 3]},
        "observation.images.robot0_agentview_right": {"dtype": "video", "shape": [256, 256, 3]},
        "observation.images.robot0_eye_in_hand": {"dtype": "video", "shape": [256, 256, 3]},
        "action": {"dtype": "float32", "shape": [12]},
    }
    if extra_cam:
        features[extra_cam] = {"dtype": "video", "shape": [256, 256, 3]}
    (meta / "info.json").write_text(
        json.dumps({"codebase_version": "v3.0", "fps": 20, "total_episodes": 6, "features": features}),
        encoding="utf-8",
    )
    if tasks is not None:
        tbl = pa.table({"task_index": list(range(len(tasks))), "task": tasks})
        pq.write_table(tbl, meta / "tasks.parquet")
    return str(root)


def test_wpT_no_torch_imported(tmp_path):
    ds = _make_fake_dataset(tmp_path / "ds", tasks=["OpenDrawer", "CloseFridge"])
    pol = _make_fake_policy(tmp_path / "pol", train_ds=ds)
    res = check_lerobot(ds, pol, eval_prompt="OpenDrawer", skip_video=True)
    assert res.status == "ok"
    assert "torch" not in sys.modules


def test_wpT_task_text_normalization_and_mismatch(tmp_path, capsys):
    ds = _make_fake_dataset(tmp_path / "ds", tasks=["OpenDrawer", "CloseFridge", "TurnOnSinkFaucet"])
    pol = _make_fake_policy(tmp_path / "pol", train_ds=ds)

    # Case + whitespace normalized match -> OK
    res_ok = check_lerobot(ds, pol, eval_prompt="  opendrawer  ", skip_video=True)
    assert res_ok.status == "ok"

    # Natural language mismatch -> TASK TEXT MISMATCH naming OpenDrawer and source
    res_bad = check_lerobot(ds, pol, eval_prompt="open the right drawer", skip_video=True)
    assert res_bad.status == "mismatch"
    verdict = next(ln for ln in res_bad.lines if ln.startswith("verdict"))
    assert "TASK TEXT MISMATCH" in verdict
    assert "OpenDrawer" in verdict
    assert "--eval-prompt" in verdict

    # Closest task helper
    near, _ = closest_task("open the right drawer", ["CloseFridge", "OpenDrawer", "CloseDrawer", "OpenSingleDoor"])
    assert near == "OpenDrawer"

    # Unreadable --eval-dataset -> exit 2
    rc = main([
        "setup-check", ds, "--stack", "lerobot", "--policy", pol,
        "--eval-dataset", str(tmp_path / "missing_eval_ds"), "--json",
    ])
    out = json.loads(capsys.readouterr().out)
    assert rc == 2
    assert out["status"] == "unknown"


def test_wpT_missing_and_extra_inputs(tmp_path):
    ds = _make_fake_dataset(tmp_path / "ds", tasks=["OpenDrawer"], extra_cam="observation.images.extra_cam")
    pol = _make_fake_policy(tmp_path / "pol", train_ds=ds)

    # Extra input after renaming -> mismatch (exit 1)
    res_extra = check_lerobot(ds, pol, skip_video=True)
    assert res_extra.status == "mismatch"
    assert "observation.images.extra_cam" in res_extra.data["extra_inputs"]

    # Missing inputs when rename_map is empty -> mismatch (exit 1)
    res_miss = check_lerobot(ds, pol, rename_map={}, skip_video=True)
    assert res_miss.status == "mismatch"
    assert len(res_miss.data["missing_inputs"]) == 3


def test_wpT_camera_scoring_swapped_vs_small_margin():
    slots = ["observation.images.camera1", "observation.images.camera2", "observation.images.camera3"]
    cams = [
        "observation.images.robot0_agentview_left",
        "observation.images.robot0_agentview_right",
        "observation.images.robot0_eye_in_hand",
    ]
    # Synthetic signatures: left/right fixed, wrist high changing + distinct mean images
    img_left = np.full((12, 16, 3), 60.0)
    img_right = np.full((12, 16, 3), 120.0)
    img_wrist = np.full((12, 16, 3), 210.0)

    train_ch = {slots[0]: 0.38, slots[1]: 0.45, slots[2]: 0.99}
    train_img = {slots[0]: img_left, slots[1]: img_right, slots[2]: img_wrist}
    eval_ch = {cams[0]: 0.36, cams[1]: 0.47, cams[2]: 0.98}
    eval_img = {cams[0]: img_left + 3.0, cams[1]: img_right - 3.0, cams[2]: img_wrist - 2.0}

    # Right & wrist swapped -> clearly swapped
    swapped_assign = {slots[0]: cams[0], slots[1]: cams[2], slots[2]: cams[1]}
    r_swap = _score_camera_assignment(slots, train_ch, train_img, cams, eval_ch, eval_img, swapped_assign)
    assert r_swap["verdict"] == "swapped"
    assert r_swap["swapped_slots"] == ["observation.images.camera2", "observation.images.camera3"]

    # Nearly identical cameras -> small margin -> ambiguous (never guess!)
    near_img_a = np.full((12, 16, 3), 100.0)
    near_img_b = np.full((12, 16, 3), 102.0)
    t_ch2 = {slots[0]: 0.40, slots[1]: 0.41}
    t_img2 = {slots[0]: near_img_a, slots[1]: near_img_b}
    e_ch2 = {cams[0]: 0.40, cams[1]: 0.41}
    e_img2 = {cams[0]: near_img_b, cams[1]: near_img_a}
    r_amb = _score_camera_assignment(
        slots[:2], t_ch2, t_img2, cams[:2], e_ch2, e_img2, {slots[0]: cams[0], slots[1]: cams[1]},
    )
    assert r_amb["verdict"] == "ambiguous"


def test_wpT_rename_map_disagrees_with_checkpoint_no_video_needed(tmp_path):
    ds = _make_fake_dataset(tmp_path / "ds", tasks=["OpenDrawer"])
    pol = _make_fake_policy(tmp_path / "pol", train_ds=ds)
    swapped = {
        "observation.images.robot0_agentview_left": "observation.images.camera1",
        "observation.images.robot0_eye_in_hand": "observation.images.camera2",
        "observation.images.robot0_agentview_right": "observation.images.camera3",
    }
    # No video files exist in tmp_path/ds; must still catch the swap directly from policy_preprocessor.json
    res = check_lerobot(ds, pol, rename_map=swapped, skip_video=False)
    assert res.status == "mismatch"
    assert res.data.get("rename_map_contradicts_checkpoint") is True
    verdict = next(ln for ln in res.lines if ln.startswith("verdict"))
    assert "CAMERAS SWAPPED" in verdict
    assert "camera2" in verdict and "camera3" in verdict
    assert "policy_preprocessor.json" in verdict
    assert any("--rename_map" in f for f in res.fixes)
