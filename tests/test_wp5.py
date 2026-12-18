"""WP5.5 & WP5.7: Export round-trip verification and edge-case dataset tests."""
from __future__ import annotations

import json
import os
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from lampic.engine import run_audit
from lampic.export import export_lerobot_v3
from lampic.loaders import load
from tests import synth

# ---------------------------------------------------------------------------
# WP5.5: Export round-trip (task text, shape-[1] feature, last frame)
# ---------------------------------------------------------------------------


def _make_dataset_with_shape1_and_task(root: str) -> tuple[str, dict[int, list[float]]]:
    """Build a small v2.1 dataset with a shape-[1] feature and known last frames."""
    ds_dir = synth.write_v21(root, n_episodes=3, seed=11, n_frames=120)
    # Set a distinctive task string
    tasks_path = os.path.join(ds_dir, "meta", "tasks.jsonl")
    with open(tasks_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"task_index": 0, "task": "pick up the red block and place it"}) + "\n")
    eps_path = os.path.join(ds_dir, "meta", "episodes.jsonl")
    with open(eps_path, encoding="utf-8") as f:
        ep_rows = [json.loads(line) for line in f if line.strip()]
    for row in ep_rows:
        row["tasks"] = ["pick up the red block and place it"]
    with open(eps_path, "w", encoding="utf-8") as f:
        for row in ep_rows:
            f.write(json.dumps(row) + "\n")

    # Add a shape-[1] scalar vector feature to info.json and every episode parquet
    info_path = os.path.join(ds_dir, "meta", "info.json")
    with open(info_path, encoding="utf-8") as f:
        info = json.load(f)
    info["features"]["next.done"] = {"dtype": "float32", "shape": [1], "names": None}
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)

    last_actions: dict[int, list[float]] = {}
    for ep in range(3):
        p = os.path.join(ds_dir, "data", "chunk-000", f"episode_{ep:06d}.parquet")
        t = pq.read_table(p)
        n = t.num_rows
        done_col = pa.array([[1.0 if i == n - 1 else 0.0] for i in range(n)], type=pa.list_(pa.float32()))
        t = t.append_column("next.done", done_col)
        pq.write_table(t, p)
        last_actions[ep] = [float(x) for x in t["action"][-1].as_py()]

    return ds_dir, last_actions


def test_export_roundtrip_task_shape1_and_last_frame(tmp_path):
    """Exporting a dataset preserves task text, shape-[1] features, and the last frame of each episode."""
    src, last_actions = _make_dataset_with_shape1_and_task(str(tmp_path / "src"))
    out = str(tmp_path / "exported")
    ds = load(src, video=False)
    export_lerobot_v3(ds, out, include_video=False)

    exp_info_path = os.path.join(out, "meta", "info.json")
    with open(exp_info_path, encoding="utf-8") as f:
        exp_info = json.load(f)
    assert exp_info["features"]["next.done"]["shape"] == [1]

    # Check tasks metadata (v3 uses meta/tasks.parquet)
    tasks_pq = os.path.join(out, "meta", "tasks.parquet")
    assert os.path.isfile(tasks_pq)
    tasks_tbl = pq.read_table(tasks_pq)
    tasks_str = str(tasks_tbl.to_pydict())
    assert "pick up the red block and place it" in tasks_str

    # Check exported data parquet has shape-[1] column and exact last frame per episode
    data_pq = os.path.join(out, "data", "chunk-000", "file-000.parquet")
    assert os.path.isfile(data_pq)
    t = pq.read_table(data_pq)
    assert "next.done" in t.column_names
    ep_ids = t["episode_index"].to_pylist()
    actions = t["action"].to_pylist()
    dones = t["next.done"].to_pylist()
    for ep in range(3):
        idxs = [i for i, eid in enumerate(ep_ids) if eid == ep]
        assert len(idxs) == 120
        last_i = idxs[-1]
        assert float(np.asarray(dones[idxs[0]]).reshape(-1)[0]) == pytest.approx(0.0)
        assert float(np.asarray(dones[last_i]).reshape(-1)[0]) == pytest.approx(1.0)
        assert np.allclose(actions[last_i], last_actions[ep], atol=1e-5)


@pytest.mark.slow
def test_export_roundtrip_with_real_lerobot(tmp_path):
    """Load an exported dataset with real LeRobotDataset when lerobot is installed."""
    lerobot_ds_mod = pytest.importorskip("lerobot.datasets.lerobot_dataset")
    LeRobotDataset = lerobot_ds_mod.LeRobotDataset

    src, last_actions = _make_dataset_with_shape1_and_task(str(tmp_path / "src"))
    out = str(tmp_path / "exported")
    ds = load(src, video=False)
    export_lerobot_v3(ds, out, include_video=False)

    lr = LeRobotDataset("local/exported", root=out)
    assert len(lr) == 3 * 120
    for ep in range(3):
        last_idx = (ep + 1) * 120 - 1
        item = lr[last_idx]
        assert item["task"] == "pick up the red block and place it"
        assert tuple(item["next.done"].shape) == (1,)
        assert float(item["next.done"][0]) == pytest.approx(1.0)
        assert np.allclose(item["action"].numpy(), last_actions[ep], atol=1e-5)


# ---------------------------------------------------------------------------
# WP5.7: Edge-case tests (zero-episode, mixed-width signals, action/state mismatch)
# ---------------------------------------------------------------------------


def test_edge_zero_episode_dataset(tmp_path):
    """A dataset with 0 episodes loads and audits cleanly without crashing."""
    root = tmp_path / "empty_ds"
    (root / "meta").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    info = {
        "codebase_version": "v2.1",
        "robot_type": "so100",
        "total_episodes": 0,
        "total_frames": 0,
        "total_tasks": 0,
        "total_videos": 0,
        "total_chunks": 0,
        "chunks_size": 1000,
        "fps": 30,
        "splits": {"train": "0:0"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "features": {
            "action": {"dtype": "float32", "shape": [6], "names": [f"j{i}" for i in range(6)]},
            "observation.state": {"dtype": "float32", "shape": [6], "names": [f"j{i}" for i in range(6)]},
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
        },
    }
    (root / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")
    (root / "meta" / "episodes.jsonl").write_text("", encoding="utf-8")
    (root / "meta" / "tasks.jsonl").write_text("", encoding="utf-8")

    ds = load(str(root), video=False)
    assert len(ds.episodes) == 0
    rep = run_audit(ds, video=False)
    assert rep is not None
    assert len(ds.episodes) == 0


def test_edge_mixed_width_signals(tmp_path):
    """Episodes with different action vector widths load and audit without crashing."""
    src = synth.write_v21(str(tmp_path / "mixed"), n_episodes=3, seed=7, n_frames=120)
    # Make episode 1 have 5-dim action instead of 7-dim
    p1 = os.path.join(src, "data", "chunk-000", "episode_000001.parquet")
    t = pq.read_table(p1)
    d = t.to_pydict()
    d["action"] = [row[:5] for row in d["action"]]
    pq.write_table(pa.table(d), p1)

    ds = load(src, video=False)
    rep = run_audit(ds, video=False)
    assert rep is not None
    codes = {f.code for f in rep.findings}
    assert any("shape" in c or "schema" in c or "width" in c or "dim" in c for c in codes) or len(ds.episodes) == 3


def test_edge_action_state_length_mismatch(tmp_path):
    """A dataset where action and state have mismatched widths audits cleanly."""
    src = synth.write_v21(str(tmp_path / "mismatch"), n_episodes=2, seed=9, n_frames=60)
    dst = str(tmp_path / "mismatch_copy")
    shutil.copytree(src, dst)

    # Give episode 0 a 5-dim observation.state while action stays 7-dim
    p0 = os.path.join(dst, "data", "chunk-000", "episode_000000.parquet")
    t = pq.read_table(p0)
    d = t.to_pydict()
    d["observation.state"] = [row[:5] for row in d["observation.state"]]
    pq.write_table(pa.table(d), p0)

    ds = load(dst, video=False)
    rep = run_audit(ds, video=False)
    assert rep is not None
    assert len(ds.episodes) == 2


def test_false_alarm_sweep_compare():
    """WP5.4: compare_snapshots reports added/removed findings cleanly."""
    import importlib.util

    sweep_path = os.path.join(os.path.dirname(__file__), "..", "tools", "regression", "false_alarm_sweep.py")
    spec = importlib.util.spec_from_file_location("false_alarm_sweep", sweep_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    assert len(mod.SWEEP_DATASETS) >= 22

    base = {"results": [{"dataset": "lerobot/foo", "ok": True, "findings": [
        {"code": "idle.leading", "severity": "warn", "episode": 0, "channel": None, "signal": None}
    ]}]}
    same = {"results": [{"dataset": "lerobot/foo", "ok": True, "findings": [
        {"code": "idle.leading", "severity": "warn", "episode": 0, "channel": None, "signal": None}
    ]}]}
    changed = {"results": [{"dataset": "lerobot/foo", "ok": True, "findings": [
        {"code": "idle.leading", "severity": "warn", "episode": 0, "channel": None, "signal": None},
        {"code": "spikes.step", "severity": "error", "episode": 1, "channel": "j0", "signal": "state"},
    ]}]}
    assert mod.compare_snapshots(base, same) == []
    diffs = mod.compare_snapshots(base, changed)
    assert len(diffs) == 1
    assert "spikes.step" in diffs[0]
