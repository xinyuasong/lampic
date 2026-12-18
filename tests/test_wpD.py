"""WP-D tests: lampic diff-runs (side-by-side run comparison report)."""
from __future__ import annotations

import json
import re
import struct
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from lampic.cli import main as cli_main
from lampic.diff_runs import BANNED_WORDS, FOOTER_TEXT, diff_runs


def _write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    header: dict[str, dict[str, object]] = {}
    blobs: list[bytes] = []
    offset = 0
    for name, arr in tensors.items():
        a = np.ascontiguousarray(arr, dtype=np.float32)
        raw = a.tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": list(a.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for b in blobs:
            f.write(b)


def _make_lerobot_policy(
    root: Path,
    *,
    action_mean: list[float] | None = None,
    train_dataset: str = "demo/ds",
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(
        json.dumps(
            {
                "type": "smolvla",
                "input_features": {
                    "observation.images.camera1": {"type": "VISUAL", "shape": [3, 64, 64]},
                    "observation.images.camera2": {"type": "VISUAL", "shape": [3, 64, 64]},
                    "observation.images.camera3": {"type": "VISUAL", "shape": [3, 64, 64]},
                    "observation.state": {"type": "STATE", "shape": [4]},
                },
            }
        ),
        encoding="utf-8",
    )
    (root / "policy_preprocessor.json").write_text(
        json.dumps(
            {
                "steps": [
                    {
                        "registry_name": "rename_observations_processor",
                        "config": {
                            "rename_map": {
                                "observation.images.left": "observation.images.camera1",
                                "observation.images.right": "observation.images.camera2",
                                "observation.images.wrist": "observation.images.camera3",
                            }
                        },
                    },
                    {
                        "registry_name": "normalizer_processor",
                        "config": {"eps": 1e-8, "norm_map": {"ACTION": "MEAN_STD"}},
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    (root / "policy_postprocessor.json").write_text(
        json.dumps({"steps": [{"registry_name": "unnormalizer_processor", "config": {"eps": 1e-8}}]}),
        encoding="utf-8",
    )
    (root / "train_config.json").write_text(
        json.dumps({"dataset": {"repo_id": train_dataset, "revision": "abc1234"}}),
        encoding="utf-8",
    )
    mean = np.array(action_mean if action_mean is not None else [0.0, 0.1, 0.2, 0.3], dtype=np.float32)
    _write_safetensors(
        root / "policy_preprocessor_step_1_normalizer_processor.safetensors",
        {
            "action.mean": mean,
            "action.std": np.ones(4, dtype=np.float32),
            "action.min": np.full(4, -1.0, dtype=np.float32),
            "action.max": np.full(4, 1.0, dtype=np.float32),
            "observation.state.mean": np.zeros(4, dtype=np.float32),
            "observation.state.std": np.ones(4, dtype=np.float32),
        },
    )
    return root


def _make_lerobot_dataset(root: Path) -> Path:
    (root / "meta").mkdir(parents=True, exist_ok=True)
    (root / "meta" / "info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v3.0",
                "fps": 10,
                "total_episodes": 1,
                "features": {
                    "observation.images.left": {"dtype": "video", "shape": [64, 64, 3]},
                    "observation.images.right": {"dtype": "video", "shape": [64, 64, 3]},
                    "observation.images.wrist": {"dtype": "video", "shape": [64, 64, 3]},
                    "observation.state": {"dtype": "float32", "shape": [4]},
                    "action": {"dtype": "float32", "shape": [4]},
                },
            }
        ),
        encoding="utf-8",
    )
    pq.write_table(
        pa.table({"task_index": [0, 1], "task": ["OpenDrawer", "CloseDrawer"]}),
        root / "meta" / "tasks.parquet",
    )
    return root


def _assert_clean_report(out_dir: Path) -> tuple[str, str]:
    html = (out_dir / "report.html").read_text(encoding="utf-8")
    js = (out_dir / "diff.json").read_text(encoding="utf-8")
    assert len(html.encode("utf-8")) < 5 * 1024 * 1024
    assert FOOTER_TEXT in html
    html_no_footer = html.replace(FOOTER_TEXT, "")
    for word in BANNED_WORDS:
        pat = re.compile(r"\b" + re.escape(word) + r"\b", re.IGNORECASE)
        assert not pat.search(html_no_footer), f"banned word {word!r} in report.html"
        assert not pat.search(js), f"banned word {word!r} in diff.json"
    for attr in re.findall(r'(?:src|href)\s*=\s*["\']([^"\']*)["\']', html, re.IGNORECASE):
        assert "http" not in attr.lower(), f"network URL in HTML attribute: {attr}"
    return html, js


def test_wpD_lerobot_two_diffs_and_control(tmp_path: Path) -> None:
    pol = _make_lerobot_policy(tmp_path / "pol")
    ds = _make_lerobot_dataset(tmp_path / "ds")

    good_json = tmp_path / "good.json"
    bad_json = tmp_path / "bad.json"
    good_json.write_text(
        json.dumps(
            {
                "name": "good run",
                "stack": "lerobot",
                "policy": str(pol),
                "dataset": str(ds),
                "rename_map": {
                    "observation.images.left": "observation.images.camera1",
                    "observation.images.right": "observation.images.camera2",
                    "observation.images.wrist": "observation.images.camera3",
                },
                "eval_prompt": "OpenDrawer",
            }
        ),
        encoding="utf-8",
    )
    bad_json.write_text(
        json.dumps(
            {
                "name": "bad run",
                "stack": "lerobot",
                "policy": str(pol),
                "dataset": str(ds),
                "rename_map": {
                    "observation.images.left": "observation.images.camera1",
                    "observation.images.wrist": "observation.images.camera2",
                    "observation.images.right": "observation.images.camera3",
                },
                "eval_prompt": "open the right drawer",
            }
        ),
        encoding="utf-8",
    )

    out1 = tmp_path / "out_diff"
    doc, rc = diff_runs(str(good_json), str(bad_json), str(out1))
    assert rc == 1
    assert doc["differences_count"] == 2
    assert set(doc["differences"]) == {"Camera mapping", "Task text"}
    by_name = {r["setting"]: r for r in doc["rows"]}
    assert by_name["Checkpoint"]["status"] == "same"
    assert by_name["Processors"]["status"] == "same"
    assert by_name["Normalization stats"]["status"] == "same"
    assert by_name["Training dataset"]["status"] == "same"
    assert "OpenDrawer" in (by_name["Task text"]["to_test"] or "")
    assert "--rename_map" in (by_name["Camera mapping"]["to_test"] or "")
    assert "torch" not in sys.modules
    html, _ = _assert_clean_report(out1)
    assert "2 settings differ" in html

    # Control: GOOD vs GOOD -> 0 settings differ, exit 0
    out0 = tmp_path / "out_same"
    doc0, rc0 = diff_runs(str(good_json), str(good_json), str(out0))
    assert rc0 == 0
    assert doc0["differences_count"] == 0
    html0, _ = _assert_clean_report(out0)
    assert "0 settings differ" in html0


def test_wpD_norm_stats_diff(tmp_path: Path) -> None:
    pol_a = _make_lerobot_policy(tmp_path / "pol_a", action_mean=[0.0, 0.1, 0.2, 0.3])
    pol_b = _make_lerobot_policy(tmp_path / "pol_b", action_mean=[0.0, 0.1, 0.45, 0.3])
    ds = _make_lerobot_dataset(tmp_path / "ds")

    ga = tmp_path / "a.json"
    gb = tmp_path / "b.json"
    for p, pol in ((ga, pol_a), (gb, pol_b)):
        p.write_text(
            json.dumps(
                {
                    "name": pol.name,
                    "stack": "lerobot",
                    "policy": str(pol),
                    "dataset": str(ds),
                    "eval_prompt": "OpenDrawer",
                }
            ),
            encoding="utf-8",
        )
    out = tmp_path / "out_norm"
    doc, rc = diff_runs(str(ga), str(gb), str(out))
    assert rc == 1
    by_name = {r["setting"]: r for r in doc["rows"]}
    assert by_name["Normalization stats"]["status"] == "differs"
    row_txt = json.dumps(by_name["Normalization stats"])
    assert "action" in row_txt
    assert "0.25" in row_txt
    _assert_clean_report(out)


def test_wpD_cli_missing_policy_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pol = _make_lerobot_policy(tmp_path / "pol")
    ds = _make_lerobot_dataset(tmp_path / "ds")
    good = tmp_path / "good.json"
    bad = tmp_path / "bad.json"
    good.write_text(
        json.dumps({"name": "g", "stack": "lerobot", "policy": str(pol), "dataset": str(ds), "eval_prompt": "OpenDrawer"}),
        encoding="utf-8",
    )
    bad.write_text(
        json.dumps({"name": "b", "stack": "lerobot", "policy": str(tmp_path / "no_such_policy"), "dataset": str(ds)}),
        encoding="utf-8",
    )
    rc = cli_main(["diff-runs", str(good), str(bad), "--out", str(tmp_path / "out")])
    assert rc == 2
    err = capsys.readouterr().err
    assert "lampic diff-runs:" in err
    assert "no_such_policy" in err


def test_wpD_unreadable_revision_is_not_a_difference(tmp_path: Path) -> None:
    """A checkpoint revision that could not be read on one side must say 'not available', never 'differs'."""
    from lampic.diff_runs import _compare_lerobot, _resolve_lerobot_run

    pol = _make_lerobot_policy(tmp_path / "pol")
    ds = _make_lerobot_dataset(tmp_path / "ds")
    run = {"name": "r", "stack": "lerobot", "policy": str(pol), "dataset": str(ds), "eval_prompt": "OpenDrawer"}
    good = _resolve_lerobot_run(dict(run), tmp_path)
    bad = _resolve_lerobot_run(dict(run), tmp_path)
    good["checkpoint"]["sha"] = "not available (HfHubHTTPError)"
    bad["checkpoint"]["sha"] = "f7af588d11aaaaaaaaaa"
    rows = {r["setting"]: r for r in _compare_lerobot(good, bad)}
    assert rows["Checkpoint"]["status"] == "not available"
    assert rows["Checkpoint"]["to_test"] is None
    assert "not available (HfHubHTTPError)" in rows["Checkpoint"]["good"]


def test_wpD2_training_eval_settings_and_bookkeeping(tmp_path: Path) -> None:
    pol_good = _make_lerobot_policy(tmp_path / "pol_good")
    pol_bad = _make_lerobot_policy(tmp_path / "pol_bad")
    ds = _make_lerobot_dataset(tmp_path / "ds")

    base_tc = {
        "batch_size": 32,
        "steps": 20000,
        "seed": 1000,
        "num_workers": 4,
        "output_dir": "/tmp/run_good",
        "job_name": "good_job",
        "log_freq": 200,
        "save_freq": 20000,
        "checkpoint_path": None,
        "wandb": {"enable": False, "project": "lerobot"},
        "dataset": {
            "repo_id": "demo/ds",
            "root": "/tmp/ds_good",
            "revision": None,
            "episodes": None,
            "image_transforms": {"enable": False},
            "use_imagenet_stats": False,
            "video_backend": "torchcodec",
        },
        "policy": {
            "type": "smolvla",
            "pretrained_path": "lerobot/smolvla_base",
            "chunk_size": 50,
            "n_action_steps": 50,
            "n_obs_steps": 1,
            "resize_imgs_with_padding": [512, 512],
            "use_amp": False,
            "device": "cuda",
        },
        "optimizer": {"type": "adamw", "lr": 1e-4, "weight_decay": 1e-10, "grad_clip_norm": 10.0, "betas": [0.9, 0.95]},
        "scheduler": {"type": "cosine_decay_with_warmup", "num_warmup_steps": 1000, "num_decay_steps": 20000, "peak_lr": 1e-4, "decay_lr": 2.5e-6},
        "eval": {"n_episodes": 50, "batch_size": 50, "use_async_envs": False},
        "env": None,
    }
    bad_tc = json.loads(json.dumps(base_tc))
    bad_tc["batch_size"] = 64
    bad_tc["steps"] = 60000
    bad_tc["policy"]["resize_imgs_with_padding"] = [256, 256]
    # Bookkeeping differences must NOT be counted
    bad_tc["output_dir"] = "/tmp/run_bad"
    bad_tc["dataset"]["root"] = "/tmp/ds_bad"
    bad_tc["wandb"]["project"] = "other_proj"

    (pol_good / "train_config.json").write_text(json.dumps(base_tc), encoding="utf-8")
    (pol_bad / "train_config.json").write_text(json.dumps(bad_tc), encoding="utf-8")

    g_json = tmp_path / "good.json"
    b_json = tmp_path / "bad.json"
    g_json.write_text(json.dumps({"name": "g", "stack": "lerobot", "policy": str(pol_good), "dataset": str(ds), "gpus": 2}), encoding="utf-8")
    b_json.write_text(json.dumps({"name": "b", "stack": "lerobot", "policy": str(pol_bad), "dataset": str(ds), "gpus": 1}), encoding="utf-8")

    out = tmp_path / "out_wpD2"
    doc, rc = diff_runs(str(g_json), str(b_json), str(out))
    assert rc == 1
    assert doc["differences_count"] == 4
    assert set(doc["differences"]) == {"Image size", "Batch size", "GPU count", "Training steps"}
    by_name = {r["setting"]: r for r in doc["rows"]}
    assert "32x2 = 64" in by_name["Batch size"]["good"]
    assert "64x1 = 64" in by_name["Batch size"]["bad"]
    assert "same effective batch (64)" in by_name["Batch size"]["bad"]
    assert "batch_size 32" in (by_name["Batch size"]["to_test"] or "")
    assert "same effective batch (64)" in (by_name["Batch size"]["to_test"] or "")
    bk_keys = {b["setting"] for b in doc["bookkeeping_differences"]}
    assert {"output_dir", "dataset.root", "wandb.project"} <= bk_keys
    html, _ = _assert_clean_report(out)
    assert "Training and eval settings" in html
    assert "Other differences (paths, logging)" in html


def test_wpD2_eval_harness_one_side_and_missing_train_config(tmp_path: Path) -> None:
    pol_with = _make_lerobot_policy(tmp_path / "pol_with")
    pol_no_tc = _make_lerobot_policy(tmp_path / "pol_no_tc")
    (pol_no_tc / "train_config.json").unlink()
    ds = _make_lerobot_dataset(tmp_path / "ds")

    # Case 3: eval_harness stated on one side only -> not compared, exit 0
    g3 = tmp_path / "g3.json"
    b3 = tmp_path / "b3.json"
    g3.write_text(json.dumps({"name": "g", "stack": "lerobot", "policy": str(pol_with), "dataset": str(ds), "eval_harness": "lerobot-eval"}), encoding="utf-8")
    b3.write_text(json.dumps({"name": "b", "stack": "lerobot", "policy": str(pol_with), "dataset": str(ds)}), encoding="utf-8")
    doc3, rc3 = diff_runs(str(g3), str(b3), str(tmp_path / "out3"))
    assert rc3 == 0
    assert doc3["differences_count"] == 0
    eh = {r["setting"]: r for r in doc3["rows"]}["Eval harness"]
    assert eh["status"] == "not compared"
    assert eh["bad"] == "not recorded"
    _assert_clean_report(tmp_path / "out3")

    # Case 5: one folder has no train_config.json -> rows say not compared, exit 0 when nothing else differs
    g5 = tmp_path / "g5.json"
    b5 = tmp_path / "b5.json"
    g5.write_text(json.dumps({"name": "with_tc", "stack": "lerobot", "policy": str(pol_with), "dataset": str(ds)}), encoding="utf-8")
    b5.write_text(json.dumps({"name": "no_tc", "stack": "lerobot", "policy": str(pol_no_tc), "dataset": str(ds)}), encoding="utf-8")
    doc5, rc5 = diff_runs(str(g5), str(b5), str(tmp_path / "out5"))
    assert rc5 == 0
    by5 = {r["setting"]: r for r in doc5["rows"]}
    assert by5["Batch size"]["status"] == "not compared"
    assert by5["Training steps"]["status"] == "not compared"
    assert by5["Training dataset"]["status"] == "not compared"
    html5, _ = _assert_clean_report(tmp_path / "out5")
    assert "(not compared:" in html5

    # Case 5b: if eval_prompt differs while train_config.json is missing -> exit 1
    b5b = tmp_path / "b5b.json"
    g5b = tmp_path / "g5b.json"
    g5b.write_text(json.dumps({"name": "with_tc", "stack": "lerobot", "policy": str(pol_with), "dataset": str(ds), "eval_prompt": "OpenDrawer"}), encoding="utf-8")
    b5b.write_text(json.dumps({"name": "no_tc", "stack": "lerobot", "policy": str(pol_no_tc), "dataset": str(ds), "eval_prompt": "CloseDrawer"}), encoding="utf-8")
    doc5b, rc5b = diff_runs(str(g5b), str(b5b), str(tmp_path / "out5b"))
    assert rc5b == 1
    assert doc5b["differences"] == ["Task text"]
    _assert_clean_report(tmp_path / "out5b")


def test_wpD2_other_scalar_leaf_counts(tmp_path: Path) -> None:
    pol_a = _make_lerobot_policy(tmp_path / "pol_a")
    pol_b = _make_lerobot_policy(tmp_path / "pol_b")
    ds = _make_lerobot_dataset(tmp_path / "ds")
    (pol_a / "train_config.json").write_text(json.dumps({"dataset": {"repo_id": "demo/ds"}, "policy": {"use_amp": False}}), encoding="utf-8")
    (pol_b / "train_config.json").write_text(json.dumps({"dataset": {"repo_id": "demo/ds"}, "policy": {"use_amp": True}}), encoding="utf-8")
    ga = tmp_path / "ga.json"
    gb = tmp_path / "gb.json"
    ga.write_text(json.dumps({"name": "a", "stack": "lerobot", "policy": str(pol_a), "dataset": str(ds)}), encoding="utf-8")
    gb.write_text(json.dumps({"name": "b", "stack": "lerobot", "policy": str(pol_b), "dataset": str(ds)}), encoding="utf-8")
    doc, rc = diff_runs(str(ga), str(gb), str(tmp_path / "out_leaf"))
    assert rc == 1
    assert "policy.use_amp" in doc["differences"]
    html, _ = _assert_clean_report(tmp_path / "out_leaf")
    assert "Other settings that differ" in html
