"""0.4.2: checks added from bugs found in public datasets."""
import json
import os
import shutil
import subprocess
import sys

import h5py
import numpy as np
import pytest
import synth

from lampic.checks.norm import check_norm
from lampic.context import build_context
from lampic.engine import run_audit
from lampic.loaders import load


def _codes(res):
    return {(f.code, f.episode) for f in res.findings if f.severity in ("error", "warn")}


@pytest.fixture(scope="module")
def v21(tmp_path_factory):
    return synth.write_v21(str(tmp_path_factory.mktemp("d") / "ds"), n_episodes=4, seed=2, n_frames=120)


@pytest.fixture(scope="module")
def v3(tmp_path_factory, v21):
    out = str(tmp_path_factory.mktemp("e") / "v3")
    p = subprocess.run([sys.executable, "-m", "lampic", "export", v21, "--out", out, "--no-video",
                        "--set", "lag_error_ms=100000"], capture_output=True, text=True)
    assert p.returncode == 0, p.stdout + p.stderr
    return out


def test_one_row_episode_is_quarantined(v21):
    ds = load(v21)
    e = ds.episodes[1]
    for k in list(e.signals):
        e.signals[k] = e.signals[k][:1]
    e.t = e.t[:1]
    if e.frame_index is not None:
        e.frame_index = e.frame_index[:1]
    e.expected_length = None
    res = run_audit(ds, video=False, workers=1)
    assert ("schema.too_short", e.index) in _codes(res)
    assert not [f for f in res.findings if f.code == "schema.episode_gap"]   # the episode still exists


def test_quaternion_names_must_have_unit_length(v21):
    ds = load(v21)
    for e in ds.episodes:
        n = len(e.names["observation.state"])
        e.names["observation.state"] = ["x", "y", "rx", "ry", "rz", "rw"][:n] + [f"j{i}" for i in range(6, n)]
    res = run_audit(ds, video=False, workers=1)
    assert ("schema.not_quaternion", None) in _codes(res)
    # real unit quaternions under those names pass
    for e in ds.episodes:
        q = np.random.default_rng(0).normal(size=(e.length, 4))
        e.signals["observation.state"][:, 2:6] = q / np.linalg.norm(q, axis=1, keepdims=True)
    res = run_audit(ds, video=False, workers=1)
    assert ("schema.not_quaternion", None) not in _codes(res)


def test_stale_data_files_and_video_size(tmp_path, v3):
    root = str(tmp_path / "v3")
    shutil.copytree(v3, root)
    shutil.copy(os.path.join(root, "data", "chunk-000", "file-000.parquet"),
                os.path.join(root, "data", "chunk-000", "file-009.parquet"))
    ds = load(root, video=False)
    assert any(f.code == "schema.orphan_data_files" for f in ds.load_findings)


def test_video_size_mismatch(tmp_path, v21):
    root = str(tmp_path / "ds")
    shutil.copytree(v21, root)
    p = os.path.join(root, "meta", "info.json")
    with open(p) as _f:
        info = json.load(_f)
    k = next(k for k, v in info["features"].items() if v["dtype"] == "video")
    info["features"][k]["shape"] = [119, 159, 3]
    info["features"][k]["names"] = ["height", "width", "channels"]
    with open(p, "w") as _f:
        json.dump(info, _f)
    ds = load(root)
    assert any(f.code == "schema.video_size" and f.camera == k for f in ds.load_findings)


def test_duplicate_episode_with_offset(v21):
    ds = load(v21)
    a, b = ds.episodes[0], ds.episodes[2]
    for k in a.signals:
        b.signals[k] = a.signals[k][5:].copy()
    b.t = a.t[5:] - a.t[5]
    b.frame_index = None
    b.expected_length = None
    res = run_audit(ds, video=False, workers=1)
    hits = [f for f in res.findings if f.code == "integrity.duplicate_episode"]
    assert [(f.episode, int(f.value)) for f in hits] == [(b.index, a.index)]
    assert sum(f.code == "integrity.duplicate_episode" for f in run_audit(load(v21), video=False, workers=1).findings) == 0


def test_empty_robomimic_file_says_so(tmp_path):
    d = tmp_path / "h"
    d.mkdir()
    with h5py.File(d / "task_demo.hdf5", "w") as f:
        f.create_group("data")
    p = subprocess.run([sys.executable, "-m", "lampic", "audit", str(d), "--out", str(tmp_path / "o"), "--no-video"],
                       capture_output=True, text=True)
    assert p.returncode == 2 and "holds no demos" in p.stdout + p.stderr


def test_norm_stats_on_a_subset_is_a_note(v21):
    ds = load(v21)
    ctx = build_context(ds)
    X = np.concatenate([e.signals["observation.state"] for e in ds.episodes])
    stats = {"observation.state": {"mean": X.mean(0) + 0.5 * X.std(0), "std": X.std(0)}}
    ctx.all_loaded = True
    assert any(f.code == "flat.norm_stats_stale" and f.severity == "error" for f in check_norm(ds, ctx, stats))
    ctx.all_loaded = False
    sub = [f for f in check_norm(ds, ctx, stats) if f.code == "flat.norm_stats_stale"]
    assert sub and all(f.severity == "info" for f in sub)
