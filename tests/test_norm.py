"""q01/q99 normalisation blow-ups, on small in-memory datasets (no video)."""

import json

import numpy as np

from lampic.checks.norm import check_norm, load_openpi_norm_stats
from lampic.context import build_context
from lampic.schema import Dataset, Episode

NAMES = ["pan", "lift", "wrist_roll", "gripper"]


def make(n_eps=20, n=300, seed=0, rare_eps=(), rare_joint=2, rare_size=40.0):
    rng = np.random.default_rng(seed)
    eps = []
    for i in range(n_eps):
        t = np.arange(n) / 30
        s = np.stack([30 * np.sin(t * rng.uniform(0.3, 1)), 20 * np.cos(t * rng.uniform(0.3, 1)),
                      np.zeros(n), 10 + 10 * (np.sin(t) > 0)], axis=1)
        if i in rare_eps:               # the wrist roll is touched once in a while
            s[100:120, rare_joint] = rare_size
        eps.append(Episode(i, 30.0, t, np.arange(n), {"observation.state": s, "action": s.copy()},
                           {"observation.state": NAMES, "action": NAMES}, []))
    return Dataset("mem", "lerobot", "v3.0", 30.0, eps)


def codes(fs):
    return {(f.code, f.joint, f.severity) for f in fs}


def test_healthy_data_is_quiet():
    ds = make()
    assert check_norm(ds, build_context(ds)) == []


def test_rare_move_blows_up_and_names_episodes():
    ds = make(rare_eps=(3, 11))       # 2 eps x 20 frames out of 6000: below the 1% tail
    fs = check_norm(ds, build_context(ds))
    hit = [f for f in fs if f.code == "flat.quantile_blowup" and f.joint == "wrist_roll"]
    assert hit and hit[0].severity == "error", fs
    assert "Overflows FP16" in hit[0].message
    assert "3, 11" in hit[0].message or "11, 3" in hit[0].message
    assert "safer choice" in hit[0].message          # z-score stays ~12 sigma here
    assert not [f for f in fs if f.joint in ("pan", "lift", "gripper")]


def test_constant_joint_is_not_flagged():
    ds = make()                       # wrist_roll is exactly constant: normalises to a constant
    assert not [f for f in check_norm(ds, build_context(ds)) if f.joint == "wrist_roll"]


def test_stale_openpi_norm_stats(tmp_path):
    ds = make()
    X = np.concatenate([e.state for e in ds.episodes])
    q01, q99 = np.percentile(X, [1, 99], axis=0)
    good = {"norm_stats": {k: {"mean": X.mean(0).tolist(), "std": X.std(0).tolist(),
                                "q01": q01.tolist(), "q99": q99.tolist()} for k in ("state", "actions")}}
    p = tmp_path / "norm_stats.json"
    p.write_text(json.dumps(good))
    assert check_norm(ds, build_context(ds), load_openpi_norm_stats(str(p))) == []
    bad = json.loads(json.dumps(good))
    bad["norm_stats"]["actions"]["q99"][0] = q99[0] * 0.5      # stats from another dataset
    p.write_text(json.dumps(bad))
    fs = check_norm(ds, build_context(ds), load_openpi_norm_stats(str(p)))
    # action stats are a WARN: OpenPI computes them after its own transforms (delta actions)
    assert ("flat.norm_stats_stale", "pan", "warn") in codes(fs)
    bad = json.loads(json.dumps(good))
    bad["norm_stats"]["state"]["q99"][0] = q99[0] * 0.5
    p.write_text(json.dumps(bad))
    fs = check_norm(ds, build_context(ds), load_openpi_norm_stats(str(p)))
    assert ("flat.norm_stats_stale", "pan", "error") in codes(fs)


def test_zscore_blowup_on_very_rare_move():
    ds = make(n_eps=40, rare_eps=(5,), rare_size=40.0)
    for e in ds.episodes:                       # one 3-frame twitch in 12000 frames
        e.signals["observation.state"][100:120, 2] = 0.0
    ds.episodes[5].signals["observation.state"][100:103, 2] = 40.0
    fs = check_norm(ds, build_context(ds))
    assert ("flat.zscore_blowup", "wrist_roll", "warn") in codes(fs)
