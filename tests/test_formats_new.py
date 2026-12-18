"""RLDS (TFRecord) and Zarr replay-buffer loaders, --target aliases, download filters."""

import json
import os
import struct
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))

from lampic.checks.gripper import resolve_target  # noqa: E402
from lampic.engine import run_audit  # noqa: E402
from lampic.loaders import load  # noqa: E402

# ------------------------------------------------------------------ RLDS


def _varint(n: int) -> bytes:
    out = b""
    while True:
        b = n & 0x7F
        n >>= 7
        out += bytes([b | (0x80 if n else 0)])
        if not n:
            return out


def _ld(field: int, payload: bytes) -> bytes:
    return _varint(field << 3 | 2) + _varint(len(payload)) + payload


def _feature(kind: str, vals) -> bytes:
    if kind == "float":
        inner = _ld(1, struct.pack(f"<{len(vals)}f", *vals))
        return _ld(2, inner)
    if kind == "int":
        inner = _ld(1, b"".join(_varint(int(v) & (2**64 - 1)) for v in vals))
        return _ld(3, inner)
    return _ld(1, b"".join(_ld(1, v) for v in vals))


def _example(feats: dict) -> bytes:
    entries = b"".join(_ld(1, _ld(1, k.encode()) + _ld(2, v)) for k, v in feats.items())
    return _ld(1, entries)


def _tfrecord(records: list[bytes]) -> bytes:
    return b"".join(struct.pack("<Q", len(r)) + b"\0" * 4 + r + b"\0" * 4 for r in records)


def _tensor(shape, dtype="float32"):
    return {"tensor": {"shape": {"dimensions": [str(s) for s in shape]}, "dtype": dtype}}


def _write_rlds(root, n_eps=4, T=60, flip_ep=None):
    os.makedirs(root)
    spec = {"featuresDict": {"features": {"steps": {"sequence": {"feature": {"featuresDict": {"features": {
        "observation": {"featuresDict": {"features": {"state": _tensor([4])}}},
        "action": _tensor([4]),
        "is_first": _tensor([], "bool"),
    }}}}}}}}
    with open(os.path.join(root, "features.json"), "w") as f:
        json.dump(spec, f)
    with open(os.path.join(root, "dataset_info.json"), "w") as f:
        json.dump({"name": "toy"}, f)
    rng = np.random.default_rng(0)
    recs = []
    for _e in range(n_eps):
        t = np.linspace(0, 2 * np.pi, T)
        S = np.stack([np.sin(t + k) for k in range(4)], 1) + rng.normal(0, 1e-3, (T, 4))
        A = np.roll(S, -1, 0)
        A[-1] = S[-1]
        recs.append(_example({
            "steps/observation/state": _feature("float", S.astype(np.float32).ravel().tolist()),
            "steps/action": _feature("float", A.astype(np.float32).ravel().tolist()),
            "steps/is_first": _feature("int", [1] + [0] * (T - 1)),
        }))
    with open(os.path.join(root, "toy-train.tfrecord-00000-of-00001"), "wb") as f:
        f.write(_tfrecord(recs))


def test_rlds_loads_without_tensorflow(tmp_path):
    root = str(tmp_path / "toy" / "1.0.0")
    _write_rlds(root)
    ds = load(root, fps=10)
    assert ds.fmt == "rlds" and len(ds.episodes) == 4
    e = ds.episodes[0]
    assert e.state.shape == (60, 4) and e.action.shape == (60, 4)
    assert np.allclose(e.action[:-1], e.state[1:], atol=1e-6)
    ds2 = load(root, max_episodes=2, fps=10)
    assert [x.index for x in ds2.episodes] == [0, 1]
    res = run_audit(ds, workers=1)
    assert res.quarantined == []


# ------------------------------------------------------------------ Zarr


def _write_zarr(root, arrays: dict, ends):
    numcodecs = pytest.importorskip("numcodecs")
    comp = numcodecs.Blosc(cname="zstd", clevel=3, shuffle=2)

    def put(key, arr, chunk_rows):
        d = os.path.join(root, *key.split("/"))
        os.makedirs(d, exist_ok=True)
        chunks = [chunk_rows] + list(arr.shape[1:])
        meta = {"zarr_format": 2, "shape": list(arr.shape), "chunks": chunks, "dtype": arr.dtype.str,
                "compressor": comp.get_config(), "fill_value": 0, "filters": None, "order": "C"}
        with open(os.path.join(d, ".zarray"), "w") as f:
            json.dump(meta, f)
        for ci in range((arr.shape[0] + chunk_rows - 1) // chunk_rows):
            block = np.zeros(chunks, arr.dtype)
            part = arr[ci * chunk_rows:(ci + 1) * chunk_rows]
            block[:len(part)] = part
            name = ".".join([str(ci)] + ["0"] * (arr.ndim - 1))
            with open(os.path.join(d, name), "wb") as f:
                f.write(comp.encode(np.ascontiguousarray(block)))

    put("meta/episode_ends", np.asarray(ends, np.int64), 64)
    for k, v in arrays.items():
        put(f"data/{k}", v, 37)  # chunk size that does not line up with episodes


def test_zarr_replay_buffer(tmp_path):
    rng = np.random.default_rng(1)
    lens = [50, 80, 65]
    ends = np.cumsum(lens)
    n = int(ends[-1])
    t = np.arange(n) / 10.0
    state = np.stack([np.sin(t), np.cos(t), t % 1.0], 1).astype(np.float32)
    action = np.roll(state[:, :2], -1, 0)
    img = rng.integers(0, 255, (n, 8, 8, 3)).astype(np.uint8)
    root = str(tmp_path / "toy_replay.zarr")
    _write_zarr(root, {"state": state, "action": action, "img": img}, ends)
    ds = load(str(tmp_path), fps=10)
    assert ds.fmt == "zarr" and [len(e.t) for e in ds.episodes] == lens
    assert np.allclose(ds.episodes[1].state, state[50:130])
    assert np.allclose(ds.episodes[2].action, action[130:])
    assert any(f.code == "schema.zarr" and "img" in f.message for f in ds.load_findings)
    one = load(root, episodes=[1], fps=10)
    assert [e.index for e in one.episodes] == [1] and np.allclose(one.episodes[0].state, state[50:130])


def test_zarr_zip_store(tmp_path):
    import zipfile

    n = 40
    state = np.linspace(0, 1, n * 2, dtype=np.float32).reshape(n, 2)
    root = tmp_path / "z" / "buf.zarr"
    _write_zarr(str(root), {"robot0_eef_pos": state, "robot0_gripper_width": state[:, :1]}, [20, 40])
    zp = tmp_path / "buf.zarr.zip"
    with zipfile.ZipFile(zp, "w") as z:
        for dirpath, _, files in os.walk(root):
            for fn in files:
                full = os.path.join(dirpath, fn)
                z.write(full, os.path.relpath(full, tmp_path / "z"))
    ds = load(str(zp), fps=60)
    assert len(ds.episodes) == 2 and ds.episodes[0].action is None
    assert ds.episodes[1].state.shape == (20, 3)


# ------------------------------------------------------------------ CLI conveniences


def test_target_aliases():
    assert resolve_target("openpi-aloha") == "openpi-aloha"
    assert resolve_target("pi0-droid") == "droid"
    assert resolve_target("OpenPI_LIBERO") == "libero"
    with pytest.raises(ValueError, match="ambiguous"):
        resolve_target("openpi")
    with pytest.raises(ValueError, match="unknown"):
        resolve_target("nope")


def test_no_video_full_download_skips_videos(monkeypatch, tmp_path):
    import huggingface_hub

    from lampic.loaders import resolve

    seen = {}

    def fake(repo_id, **kw):
        seen.update(kw)
        return str(tmp_path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake)
    resolve("someone/some_dataset", cache_dir=str(tmp_path), video=False)
    assert "videos/**" in seen["ignore_patterns"]
    seen.clear()
    resolve("someone/some_dataset", cache_dir=str(tmp_path), video=True)
    assert seen["ignore_patterns"] is None


def test_partial_meta_filter():
    from lampic.loaders.partial import _meta_needed

    assert _meta_needed("meta/info.json") and _meta_needed("meta/episodes/chunk-000/file-000.parquet")
    assert _meta_needed("meta/stats.json") and _meta_needed("meta/episodes.jsonl")
    assert not _meta_needed("meta/sampling/sampling_index.npz")


# ------------------------------------------------------------------ false alarms from the 100-dataset run


def _ds(eps_signals, names, fps=30.0):
    from lampic.schema import Dataset, Episode

    eps = []
    for i, sig in enumerate(eps_signals):
        T = len(next(iter(sig.values())))
        eps.append(Episode(index=i, fps=fps, t=np.arange(T) / fps, frame_index=np.arange(T),
                           signals=sig, names=names, videos=[]))
    return Dataset(root="mem", fmt="hdf5", version="test", fps=fps, episodes=eps)


def test_velocity_actions_are_not_a_key_swap():
    rng = np.random.default_rng(3)
    eps = []
    for e in range(6):
        t = np.arange(300) / 30.0
        S = np.stack([np.sin(t * (1 + 0.1 * k) + e) for k in range(5)], 1) + rng.normal(0, 1e-3, (300, 5))
        A = np.vstack([np.diff(S, axis=0), np.zeros((1, 5))])  # delta / velocity commands
        eps.append({"observation.state": S, "action": A})
    names = {"observation.state": [f"j{k}" for k in range(5)], "action": [f"j{k}" for k in range(5)]}
    res = run_audit(_ds(eps, names), workers=1, video=False)
    codes = {f.code for f in res.findings}
    assert "integrity.key_swap" not in codes and "spikes.zero_frame" not in codes


def test_binary_gripper_command_is_not_a_spike():
    eps = []
    for _e in range(5):
        T = 300
        t = np.arange(T) / 30.0
        arm = np.stack([np.sin(t + k) for k in range(3)], 1)
        cmd = np.where((t > 3) & (t < 7), 1.0, 0.0)                        # snaps shut, snaps open
        width = 80 - 45 * np.clip(np.convolve(cmd, np.ones(4) / 4, "same"), 0, 1)
        eps.append({"observation.state": np.column_stack([arm, width]),
                    "action": np.column_stack([arm, cmd])})
    names = {"observation.state": ["a", "b", "c", "gripper"], "action": ["a", "b", "c", "gripper"]}
    res = run_audit(_ds(eps, names), workers=1, video=False)
    assert not [f for f in res.findings if f.code.startswith("spikes.") and f.joint == "gripper"]
