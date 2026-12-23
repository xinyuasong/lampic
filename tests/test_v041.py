"""0.4.1: crashes, false PASS, export correctness, unsafe Zarr codecs and loader fixes."""
import json
import os
import subprocess
import sys

import h5py
import numpy as np
import pyarrow.parquet as pq
import pytest
import synth

from lampic.export import export_lerobot_v3
from lampic.loaders import load


def _lampic(*args):
    p = subprocess.run([sys.executable, "-m", "lampic", *args], capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def _h5(path, n=200, d=6, act_rows=None, ts=None, text=False, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / 30.0
    S = np.stack([30 * np.sin(2 * np.pi * (0.2 + 0.1 * j) * t + j + seed) for j in range(d)], 1)
    A = S + rng.normal(0, 0.2, S.shape)
    if act_rows:
        A = A[:act_rows]
    with h5py.File(path, "w") as f:
        f.attrs["fps"] = 30
        f.create_dataset("action", data=A)
        o = f.create_group("observations")
        o.create_dataset("qpos", data=S)
        if ts is not None:
            f.create_dataset("timestamp", data=ts)
        if text:
            dt = h5py.string_dtype()
            f.create_dataset("language_instruction", data=np.array(["pick up the cube"] * n, dtype=object), dtype=dt)


def _h5_folder(tmp_path, name, n_files=5, **kw):
    d = tmp_path / name
    d.mkdir()
    for i in range(n_files):
        _h5(str(d / f"ep{i}.hdf5"), seed=i, **kw)
    return d


def test_zero_episodes_is_an_error_not_a_pass(tmp_path):
    d = _h5_folder(tmp_path, "ds")
    rc, out = _lampic("audit", str(d), "--out", str(tmp_path / "o"), "--no-video", "--episodes", "900-950")
    assert rc == 2 and "nothing was checked" in out


def test_all_episodes_unreadable_is_an_error(tmp_path):
    d = tmp_path / "ds"
    d.mkdir()
    for i in range(3):
        (d / f"ep{i}.hdf5").write_bytes(b"not an hdf5 file")
    rc, out = _lampic("audit", str(d), "--out", str(tmp_path / "o"), "--no-video")
    assert rc == 2 and "could be read" in out


@pytest.mark.parametrize("kw", [{"d": 7}, {"act_rows": 199}])
def test_odd_episode_is_quarantined_not_a_crash(tmp_path, kw):
    d = _h5_folder(tmp_path, "ds")
    _h5(str(d / "ep2.hdf5"), **kw)
    rc, out = _lampic("audit", str(d), "--out", str(tmp_path / "o"), "--no-video")
    assert rc == 1, out
    with open(tmp_path / "o" / "quarantine.json") as _qf:
        q = json.load(_qf)
    assert q["quarantine_episodes"] == [2]


def test_hdf5_loader_fixes(tmp_path):
    # an unreadable first file keeps its own name and number
    d = _h5_folder(tmp_path, "corrupt")
    (d / "ep0.hdf5").write_bytes(b"not an hdf5 file")
    ds = load(str(d))
    bad = [f for f in ds.load_findings if f.code == "schema.unreadable_episode"]
    assert len(bad) == 1 and bad[0].episode == 0 and bad[0].message.startswith("ep0.hdf5")
    assert sorted(e.index for e in ds.episodes) == [1, 2, 3, 4]
    # microsecond timestamps at 30 Hz
    d = _h5_folder(tmp_path, "usec", ts=(np.arange(200) * 33333).astype(np.int64))
    assert abs(load(str(d)).fps - 30) < 0.1
    # a per-step language instruction is not a camera
    d = _h5_folder(tmp_path, "text", text=True)
    assert not load(str(d)).episodes[0].videos


def test_zarr_pickle_codec_is_refused(tmp_path):
    pytest.importorskip("numcodecs")
    import pickle

    root = tmp_path / "store.zarr"
    marker = tmp_path / "MARKER"

    class P:
        def __reduce__(self):
            return (open, (str(marker), "w"))

    (root / "meta" / "episode_ends").mkdir(parents=True)
    (root / "data" / "action").mkdir(parents=True)
    z = {"zarr_format": 2, "shape": [1], "chunks": [1], "dtype": "<i8", "compressor": None,
         "filters": [{"id": "pickle"}], "fill_value": 0, "order": "C"}
    (root / "meta" / "episode_ends" / ".zarray").write_text(json.dumps(z))
    (root / "meta" / "episode_ends" / "0").write_bytes(pickle.dumps(P()))
    rc, out = _lampic("audit", str(root), "--out", str(tmp_path / "o"), "--no-video")
    assert rc == 2 and "not allowed" in out
    assert not marker.exists()


def test_export_refuses_source_and_nonempty_folders(tmp_path):
    src = synth.write_v21(str(tmp_path / "src"), n_episodes=3, seed=1, n_frames=120)
    before = sorted(os.listdir(src))
    rc, out = _lampic("export", src, "--out", src, "--no-video")
    assert rc == 2 and "overlaps" in out
    rc, out = _lampic("export", src, "--out", os.path.join(src, "clean"), "--no-video")
    assert rc == 2 and sorted(os.listdir(src)) == before
    busy = tmp_path / "busy"
    busy.mkdir()
    (busy / "keep.txt").write_text("x")
    rc, out = _lampic("export", src, "--out", str(busy), "--no-video", "--set", "lag_error_ms=100000")
    assert rc == 2 and "not empty" in out and (busy / "keep.txt").exists()
    rc, out = _lampic("export", src, "--out", str(busy), "--no-video", "--overwrite", "--set", "lag_error_ms=100000")
    assert rc == 2 and "no dataset" in out and (busy / "keep.txt").exists()     # not an export: never emptied


def test_export_matches_lerobot_layout(tmp_path):
    src = load(synth.write_v21(str(tmp_path / "src"), n_episodes=3, seed=1, n_frames=120))
    for e in src.episodes:
        e.signals["next.reward"] = np.linspace(0, 1, e.length).reshape(-1, 1)
        e.names["next.reward"] = ["reward"]
    # episode 0's front camera is 20 pictures short
    v = src.episodes[0].videos[0]
    import av
    import cv2

    from lampic.schema import VideoRef

    c = av.open(v.path)
    frames = [f.to_ndarray(format="bgr24") for f in c.decode(video=0)][:70]
    src.episodes[0].videos[0] = VideoRef(key=v.key, kind="frames",
                                         frames=[(i / 30, cv2.imencode(".png", fr)[1].tobytes()) for i, fr in enumerate(frames)])
    out = str(tmp_path / "out")
    s = export_lerobot_v3(src, out)
    # task text is the index of meta/tasks.parquet, as LeRobot writes it
    pd = pytest.importorskip("pandas")
    tasks = pd.read_parquet(os.path.join(out, "meta", "tasks.parquet"))
    assert tasks.index.name == "task" and "task_index" in tasks.columns and tasks.index[0] != "0"
    # one-number features are plain numbers
    t = pq.read_table(os.path.join(out, "data", "chunk-000", "file-000.parquet"))
    assert str(t.schema.field("next.reward").type) == "float"
    # the short camera is padded to its rows, so the next episode starts where its rows start
    fx = s["video_length_fixes"]
    assert [(f["episode"], f["frames"], f["rows"]) for f in fx] == [(0, 70, 120)]
    k = fx[0]["camera"]
    m = pq.read_table(os.path.join(out, "meta", "episodes", "chunk-000", "file-000.parquet")).to_pylist()
    assert abs(m[1][f"videos/{k}/from_timestamp"] - 120 / 30) < 1e-6


def test_duplicate_identical_meta_rows_are_flagged(tmp_path):
    src = synth.write_v21(str(tmp_path / "src"), n_episodes=3, seed=1, n_frames=120)
    p = os.path.join(src, "meta", "episodes.jsonl")
    with open(p) as _f:
        lines = _f.read().splitlines()
    with open(p, "w") as _f:
        _f.write("\n".join(lines + [lines[1]]) + "\n")
    ds = load(src)
    assert any(f.code == "schema.duplicate_episode_meta" for f in ds.load_findings)


def test_lance_folder_gets_a_clear_message(tmp_path):
    d = tmp_path / "ds"
    (d / "frames.lance").mkdir(parents=True)
    (d / "meta").mkdir()
    (d / "meta" / "info.json").write_text("{}")
    with pytest.raises(ValueError, match="Lance"):
        load(str(d))
