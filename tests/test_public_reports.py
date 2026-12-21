"""Reproductions of public LeRobot / OpenPI bug reports, one test each.

lerobot#4143  corrupted episode length silently shifts episode boundaries
lerobot#4976  v3 metadata edits (row bounds, video offsets) silently load another episode's data
lerobot#4973  a constant joint turns into NaN under FP16 normalisation
lerobot#2213  idle frames dominate a dataset and the policy learns to stand still
openpi#711    norm stats differ from the checkpoint's
"""

import glob
import json
import os
import shutil
import struct
import subprocess
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(__file__))
import synth  # noqa: E402

from lampic.checks.norm import check_norm, load_norm_stats  # noqa: E402
from lampic.context import build_context  # noqa: E402
from lampic.engine import run_audit  # noqa: E402
from lampic.loaders import load  # noqa: E402


def _codes(path, video=False):
    res = run_audit(load(path), video=video, workers=1)
    return {(f.code, f.episode) for f in res.findings if f.severity in ("error", "warn")}


def _v3(tmp_path, n_frames=150):
    src = synth.write_v21(str(tmp_path / "v21"), n_episodes=3, seed=3, n_frames=n_frames)
    out = str(tmp_path / "v3")
    # export what a no-video audit keeps (episodes 0 and 2), videos included
    q = str(tmp_path / "q")
    subprocess.run([sys.executable, "-m", "lampic", "audit", src, "--no-video", "--out", q], capture_output=True)
    p = subprocess.run([sys.executable, "-m", "lampic", "export", src, "--out", out,
                        "--quarantine", os.path.join(q, "quarantine.json")], capture_output=True, text=True)
    assert p.returncode == 0, p.stdout + p.stderr
    return src, out


def _edit_meta(root, ep, **changes):
    meta = sorted(glob.glob(os.path.join(root, "meta", "episodes", "*", "*.parquet")))[0]
    t = pq.read_table(meta)
    d = t.to_pydict()
    j = d["episode_index"].index(ep)
    for k, fn in changes.items():
        d[k.replace("__", "/")][j] = fn(d[k.replace("__", "/")][j])
    pq.write_table(pa.table(d, schema=t.schema), meta)


def test_v3_metadata_edits_4976_4143(tmp_path):
    src, v3 = _v3(tmp_path)
    assert not {c for c in _codes(v3) if c[0].startswith("schema.")}
    cam = "videos__observation.images.front__"

    def case(name, **chg):
        d = str(tmp_path / name)
        shutil.copytree(v3, d)
        _edit_meta(d, 0, **chg)
        return _codes(d)

    # row bounds: dataset_to_index 150 -> 153 lets episode 0's action window run into episode 1
    assert ("schema.index_range", 0) in case("bounds", dataset_to_index=lambda v: v + 3)
    # video offset moved inside the file: segment no longer matches the rows (caught without decoding)
    assert ("schema.video_span", 0) in case("offset", **{cam + "from_timestamp": lambda v: v + 1.5})
    # both timestamps shifted by exactly one episode: on-grid, so LeRobot decodes episode 1's frames silently
    c = case("shift", **{cam + "from_timestamp": lambda v: v + 5.0, cam + "to_timestamp": lambda v: v + 5.0})
    assert ("schema.video_overlap", 0) in c and ("schema.video_overlap", 1) in c
    # corrupted length (#4143)
    assert ("schema.length_mismatch", 0) in case("length", length=lambda v: 0)
    # same in v2.1 episodes.jsonl
    d = str(tmp_path / "v21_len")
    shutil.copytree(src, d)
    p = os.path.join(d, "meta", "episodes.jsonl")
    with open(p) as f:
        rows = [json.loads(line) for line in f]
    rows[1]["length"] = 0
    with open(p, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    assert ("schema.length_mismatch", 1) in _codes(d)


def test_idle_share_2213(tmp_path):
    root = synth.write_v21(str(tmp_path / "ds"), n_episodes=6, seed=2, n_frames=240)
    share = {f.code: f for f in run_audit(load(root), video=False, workers=1).findings}["idle.share"]
    assert share.severity == "info" and share.value < 0.3
    # hold the robot and the command still for 70% of every episode
    for fp in glob.glob(os.path.join(root, "data", "*", "*.parquet")):
        t = pq.read_table(fp)
        d = t.to_pydict()
        n = len(d["index"])
        for k in ("observation.state", "action"):
            hold = d[k][int(0.3 * n)]
            d[k] = d[k][: int(0.3 * n)] + [hold] * (n - int(0.3 * n))
        pq.write_table(pa.table(d, schema=t.schema), fp)
    share = {f.code: f for f in run_audit(load(root), video=False, workers=1).findings}["idle.share"]
    assert share.severity == "warn" and share.value > 0.5


def _write_safetensors(path, tensors):
    head, blobs, off = {}, [], 0
    for k, v in tensors.items():
        b = np.asarray(v, dtype="<f4").tobytes()
        head[k] = {"dtype": "F32", "shape": [len(v)], "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    h = json.dumps(head).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def test_checkpoint_norm_stats_711(tmp_path):
    root = synth.write_v21(str(tmp_path / "ds"), n_episodes=6, seed=1)
    ds = load(root)
    X = np.concatenate([e.signals["observation.state"] for e in ds.episodes])
    mu, sd = np.nanmean(X, 0), np.nanstd(X, 0)
    ck = tmp_path / "ckpt" / "pretrained_model"
    ck.mkdir(parents=True)
    f = ck / "policy_preprocessor_step_3_normalizer_processor.safetensors"
    _write_safetensors(f, {"observation.state.mean": mu, "observation.state.std": sd})
    assert not [x for x in check_norm(ds, build_context(ds), load_norm_stats(str(tmp_path / "ckpt")))
                if x.code == "flat.norm_stats_stale"]
    shifted = mu.copy()
    shifted[1] += sd[1]  # stats from other data: one joint shifted by a full std
    _write_safetensors(f, {"observation.state.mean": shifted, "observation.state.std": sd})
    hit = [x for x in check_norm(ds, build_context(ds), load_norm_stats(str(f))) if x.code == "flat.norm_stats_stale"]
    assert [x.joint for x in hit] == [synth.NAMES[1]]
    # older LeRobot policy weights keep the stats as buffers inside model.safetensors
    old = tmp_path / "old"
    old.mkdir()
    _write_safetensors(old / "model.safetensors", {"normalize_inputs.buffer_observation_state.mean": shifted,
                                                   "normalize_inputs.buffer_observation_state.std": sd,
                                                   "model.weight": np.zeros(4)})
    hit = [x for x in check_norm(ds, build_context(ds), load_norm_stats(str(old))) if x.code == "flat.norm_stats_stale"]
    assert [x.joint for x in hit] == [synth.NAMES[1]]


def test_constant_joint_fp16_4973(tmp_path):
    root = synth.write_v21(str(tmp_path / "ds"), n_episodes=4, seed=1)
    for fp in glob.glob(os.path.join(root, "data", "*", "*.parquet")):
        t = pq.read_table(fp)
        d = t.to_pydict()
        d["observation.state"] = [r[:4] + [0.0] + r[5:] for r in d["observation.state"]]
        pq.write_table(pa.table(d, schema=t.schema), fp)
    ds = load(root)
    X = np.concatenate([e.signals["observation.state"] for e in ds.episodes])
    st = {"observation.state": {"mean": X.mean(0).tolist(), "std": X.std(0).tolist()}}
    with open(os.path.join(root, "meta", "stats.json"), "w") as f:
        json.dump(st, f)
    f = run_audit(load(root), video=False, workers=1).findings
    # 0.6.3: the constant channel itself is info (unused/padding); the std-0 normalisation risk warns
    assert [x for x in f if x.code == "flat.unused_channel" and x.joint == synth.NAMES[4]]
    z = [x for x in f if x.code == "flat.zero_std" and x.joint == synth.NAMES[4]]
    assert z and "FP16" in z[0].message
