"""Checks added from public bad-data reports: blocked-gripper overload, stats.json entries and
mismatch, episode numbering gaps, recording-order split risks."""

import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import synth  # noqa: E402

from lampic.checks import split  # noqa: E402
from lampic.context import build_context  # noqa: E402
from lampic.engine import run_audit  # noqa: E402
from lampic.loaders import load  # noqa: E402


def _codes(res):
    return {f.code: f for f in res.findings}


def _write_stats(root, ds):
    st = {}
    for feat in ("observation.state", "action"):
        X = np.concatenate([e.signals[feat] for e in ds.episodes])
        st[feat] = {"mean": np.nanmean(X, 0).tolist(), "std": np.nanstd(X, 0).tolist(),
                    "min": np.nanmin(X, 0).tolist(), "max": np.nanmax(X, 0).tolist(),
                    "q01": np.nanquantile(X, 0.01, 0).tolist(), "q99": np.nanquantile(X, 0.99, 0).tolist()}
    for cam in ("observation.images.front", "observation.images.wrist"):
        st[cam] = {"mean": [[[0.5]]] * 3, "std": [[[0.2]]] * 3, "min": [[[0.0]]] * 3, "max": [[[1.0]]] * 3}
    with open(os.path.join(root, "meta", "stats.json"), "w") as f:
        json.dump(st, f)
    return st


def test_gripper_overload(tmp_path):
    short = synth.write_v21(str(tmp_path / "short"), n_episodes=6, seed=1, n_frames=240)
    long = synth.write_v21(str(tmp_path / "long"), n_episodes=6, seed=1, n_frames=420)
    assert "gripper.overload" not in _codes(run_audit(load(short), video=False, workers=1))  # 2.8 s squeezes
    f = _codes(run_audit(load(long), video=False, workers=1)).get("gripper.overload")  # 4.9 s squeezes
    assert f is not None and f.value > 0.5 and "clip the gripper action" in f.message


def test_stats_file_checks(tmp_path):
    root = synth.write_v21(str(tmp_path / "ds"), n_episodes=8, seed=3, n_frames=150)
    ds = load(root)
    assert "flat.no_stats" in _codes(run_audit(ds, video=False, workers=1))
    st = _write_stats(root, ds)
    clean = _codes(run_audit(load(root), video=False, workers=1))
    assert not {"flat.no_stats", "flat.missing_stats", "flat.stats_mismatch"} & set(clean)

    # stats computed on other data: one joint's mean is far off
    st["observation.state"]["mean"][1] += 3 * st["observation.state"]["std"][1]
    del st["action"]["q99"]
    with open(os.path.join(root, "meta", "stats.json"), "w") as f:
        json.dump(st, f)
    c = _codes(run_audit(load(root), video=False, workers=1))
    assert "flat.stats_mismatch" in c and NAMES_1 in c["flat.stats_mismatch"].message
    assert "flat.missing_stats" in c and "q99" in c["flat.missing_stats"].message

    # a feature with no stats at all
    del st["action"]
    with open(os.path.join(root, "meta", "stats.json"), "w") as f:
        json.dump(st, f)
    c = _codes(run_audit(load(root), video=False, workers=1))
    assert c["flat.missing_stats"].severity == "error"


NAMES_1 = synth.NAMES[1]


def test_episode_gap(tmp_path):
    root = synth.write_v21(str(tmp_path / "ds"), n_episodes=6, seed=3, n_frames=150)
    ds = load(root)
    ds.episodes = [e for e in ds.episodes if e.index != 2]
    assert "schema.episode_gap" in _codes(run_audit(ds, video=False, workers=1))
    shutil.rmtree(root)


def _fake(ds, ends):
    for e, end in zip(ds.episodes, ends, strict=False):
        e.signals["observation.state"] = e.signals["observation.state"].copy()
        e.signals["observation.state"][-1] = end
    ctx = build_context(ds)
    ctx.all_loaded = True
    return split.check_split(ds, ctx)


def test_split_risks(tmp_path):
    root = synth.write_v21(str(tmp_path / "ds"), n_episodes=20, seed=4, n_frames=180)
    rng = np.random.default_rng(0)
    base = np.array([0, 40, 40, 20, 0, 50.0])
    # shuffled conditions: no warning
    mixed = [base + rng.normal(0, 8, 6) for _ in range(20)]
    assert not _fake(load(root), mixed)
    # recorded in blocks of 4 near-identical takes, last block a new place
    blocks = []
    for b in range(5):
        c = base + rng.normal(0, 8, 6) + (60 if b == 4 else 0)
        blocks += [c + rng.normal(0, 0.3, 6) for _ in range(4)]
    codes = {f.code for f in _fake(load(root), blocks)}
    assert {"split.tail_shift", "split.session_blocks"} <= codes


def test_v21_episode_stats(tmp_path):
    """LeRobot v2.1 keeps stats per episode (meta/episodes_stats.jsonl); they are combined like
    LeRobot does, so no 'no stats' warning, and the combined numbers match the data."""
    root = synth.write_v21(str(tmp_path / "ds"), n_episodes=6, seed=1)
    ds = load(root)
    with open(os.path.join(root, "meta", "episodes_stats.jsonl"), "w") as f:
        for e in ds.episodes:
            st = {}
            for feat in ("observation.state", "action"):
                X = e.signals[feat]
                st[feat] = {"mean": np.nanmean(X, 0).tolist(), "std": np.nanstd(X, 0).tolist(),
                            "min": np.nanmin(X, 0).tolist(), "max": np.nanmax(X, 0).tolist(), "count": [len(X)]}
            f.write(json.dumps({"episode_index": e.index, "stats": st}) + "\n")
    ds = load(root)
    X = np.concatenate([e.signals["action"] for e in ds.episodes])
    assert np.allclose(ds.stats["action"]["mean"], np.nanmean(X, 0), atol=1e-6)
    assert np.allclose(ds.stats["action"]["std"], np.nanstd(X, 0), rtol=1e-4, atol=1e-6)
    codes = _codes(run_audit(ds, video=False, workers=1))
    assert "flat.no_stats" not in codes and "flat.stats_mismatch" not in codes
