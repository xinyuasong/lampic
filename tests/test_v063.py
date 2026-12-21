"""0.6.3: fewer false alarms.

1. A channel that is constant in every episode is an unused or padding channel, not a dead sensor:
   info `flat.unused_channel`, and only a std of 0 in stats.json (the real normalisation risk) warns.
2. gripper.polarity_flip on short pieces cut mid-grasp (salvage output, Dec 21: 2 of 57 pieces).
"""

import dataclasses
import glob
import json
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import synth

from lampic.checks.gripper import check_gripper
from lampic.context import build_context
from lampic.engine import run_audit
from lampic.loaders import load

G = 5  # gripper column in synth data


@pytest.fixture(scope="module")
def synth_ds(tmp_path_factory):
    return synth.write_v21(str(tmp_path_factory.mktemp("v063") / "ds"), n_episodes=20, seed=3)


def _pad_joint(root, col, value=0.0):
    for fp in glob.glob(os.path.join(root, "data", "*", "*.parquet")):
        t = pq.read_table(fp)
        d = t.to_pydict()
        d["observation.state"] = [r[:col] + [value] + r[col + 1:] for r in d["observation.state"]]
        pq.write_table(pa.table(d, schema=t.schema), fp)


def test_unused_channel_is_info_not_fault(tmp_path):
    root = synth.write_v21(str(tmp_path / "ds"), n_episodes=4, seed=1)
    _pad_joint(root, 4)
    f = run_audit(load(root), video=False, workers=1).findings
    assert not [x for x in f if x.code == "flat.dead_joint"]
    un = [x for x in f if x.code == "flat.unused_channel"]
    assert len(un) == 1 and un[0].severity == "info" and un[0].joint == synth.NAMES[4]
    assert "not a broken sensor" in un[0].message
    # no stats.json std of 0 here, so nothing else is raised about it
    assert not [x for x in f if x.code == "flat.zero_std" and x.joint == synth.NAMES[4]]


def test_unused_channel_with_zero_std_still_warns(tmp_path):
    root = synth.write_v21(str(tmp_path / "ds"), n_episodes=4, seed=1)
    _pad_joint(root, 4)
    ds = load(root)
    X = np.concatenate([e.signals["observation.state"] for e in ds.episodes])
    with open(os.path.join(root, "meta", "stats.json"), "w") as fh:
        json.dump({"observation.state": {"mean": X.mean(0).tolist(), "std": X.std(0).tolist()}}, fh)
    f = run_audit(load(root), video=False, workers=1).findings
    z = [x for x in f if x.code == "flat.zero_std" and x.joint == synth.NAMES[4]]
    assert len(z) == 1 and z[0].severity == "warn" and "FP16" in z[0].message
    assert [x for x in f if x.code == "flat.unused_channel"][0].severity == "info"


def _piece(e, a, b, k, state_g=None, action_g=None):
    sig = {f: v[a:b].copy() for f, v in e.signals.items()}
    if state_g is not None:
        sig["observation.state"][:, G] = state_g
    if action_g is not None:
        sig["action"][:, G] = action_g
    return dataclasses.replace(e, index=k, t=e.t[a:b] - e.t[a], frame_index=None, signals=sig,
                               videos=[], expected_length=None, load_findings=[])


def _flips(ds):
    return [x.episode for x in check_gripper(ds, build_context(ds)) if x.code == "gripper.polarity_flip"]


def test_whole_episode_flip_still_caught(synth_ds):
    ds = load(synth_ds)
    assert 14 in _flips(ds)  # the planted whole-episode flip


def test_piece_held_open_is_not_a_flip(synth_ds):
    """A piece after the release: the gripper sits open and barely moves while the command sits a
    little past it. Salvage source 9 frames 304-399 (span 5% of a typical episode)."""
    ds = load(synth_ds)
    e = ds.episodes[18]
    n = 80
    x = 58.0 + 0.4 * np.sin(np.linspace(0, 3, n))
    u = np.full(n, 62.0)  # a little past the open jaws, upward = the opening direction here
    ds.episodes = ds.episodes + [_piece(e, 0, n, 99, x, u)]
    assert 99 not in _flips(ds)


def test_piece_opening_to_end_stop_is_not_a_flip(synth_ds):
    """A piece that starts mid-grasp and only shows the release: the jaws open to their limit and
    stop there while the command keeps going past it. Salvage source 14 frames 0-173."""
    ds = load(synth_ds)
    e = ds.episodes[18]
    n = 120
    x = np.concatenate([np.linspace(25.0, 60.0, 30), np.full(n - 30, 60.0)]) + np.random.default_rng(0).normal(0, 0.05, n)
    u = np.concatenate([np.linspace(25.0, 68.0, 20), np.full(n - 20, 68.0)])
    ds.episodes = ds.episodes + [_piece(e, 0, n, 98, x, u)]
    assert 98 not in _flips(ds)
    assert 14 in _flips(ds)  # the planted whole-episode flip
