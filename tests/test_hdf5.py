"""HDF5 loader tests: ALOHA uncompressed, ALOHA padded JPEG + compress_len, and robomimic multi-demo."""

import json
import os
import subprocess
import sys

import cv2
import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import synth  # noqa: E402

from lampic.engine import run_audit  # noqa: E402
from lampic.loaders import load  # noqa: E402


def _write_aloha_uncompressed(path, action, state, front, wrist):
    with h5py.File(path, "w") as f:
        f.attrs["fps"] = synth.FPS
        f.attrs["robot_type"] = "aloha_synth"
        f.attrs["joint_names"] = json.dumps(synth.NAMES)
        f.create_dataset("action", data=action)
        obs = f.create_group("observations")
        obs.create_dataset("qpos", data=state)
        imgs = obs.create_group("images")
        imgs.create_dataset("cam_high", data=np.asarray(front, dtype=np.uint8))
        imgs.create_dataset("cam_wrist", data=np.asarray(wrist, dtype=np.uint8))


def _write_aloha_compressed(path, action, state, front):
    jpegs = []
    for fr in front:
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(fr, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
        assert ok
        jpegs.append(buf.tobytes())
    max_len = max(len(b) for b in jpegs)
    padded = np.zeros((len(jpegs), max_len), dtype=np.uint8)
    clens = np.zeros((1, len(jpegs)), dtype=np.int64)
    for i, b in enumerate(jpegs):
        arr = np.frombuffer(b, dtype=np.uint8)
        padded[i, : len(arr)] = arr
        clens[0, i] = len(arr)
    with h5py.File(path, "w") as f:
        f.attrs["fps"] = synth.FPS
        f.attrs["compress"] = True
        f.attrs["joint_names"] = json.dumps(synth.NAMES)
        f.create_dataset("action", data=action)
        f.create_dataset("compress_len", data=clens)
        obs = f.create_group("observations")
        obs.create_dataset("qpos", data=state)
        imgs = obs.create_group("images")
        imgs.create_dataset("cam_high", data=padded)


def test_aloha_uncompressed_roundtrip(tmp_path):
    rng = np.random.default_rng(11)
    for i in range(6):
        action, state, frames, wrist = synth.make_episode(0, rng, 150)
        if i == 2:
            action[:, 5] = 60.0 - action[:, 5]  # gripper sign flip
        if i == 4:
            for k in (40, 41, 42, 43):
                frames[k] = np.zeros_like(frames[k])  # black frames
        _write_aloha_uncompressed(str(tmp_path / f"episode_{i}.hdf5"), action, state, frames, wrist)

    ds = load(str(tmp_path))
    assert ds.fmt == "hdf5" and ds.version == "aloha" and len(ds.episodes) == 6
    assert ds.robot_type == "aloha_synth"
    assert ds.episodes[0].state.shape == (150, 6)
    assert ds.episodes[0].names["observation.state"] == synth.NAMES
    assert len(ds.episodes[0].videos) == 2

    res = run_audit(ds, workers=1)
    codes = {(f.episode, f.code) for f in res.findings}
    assert (2, "sign.inverted") in codes, codes
    assert (4, "video.black") in codes, codes
    clean_errs = [f for f in res.findings if f.severity == "error" and f.episode in (0, 1, 3, 5)]
    assert not clean_errs, clean_errs


def test_aloha_compressed_jpeg_with_compress_len(tmp_path):
    rng = np.random.default_rng(12)
    for i in range(6):
        action, state, frames, _ = synth.make_episode(0, rng, 150)
        if i == 1:
            state[50:53, 2] = np.nan
        if i == 3:
            for k in range(60, 75):
                frames[k] = frames[59]  # frozen video while moving
        _write_aloha_compressed(str(tmp_path / f"episode_{i}.hdf5"), action, state, frames)

    ds = load(str(tmp_path))
    assert ds.fmt == "hdf5" and len(ds.episodes) == 6
    res = run_audit(ds, workers=1)
    codes = {(f.episode, f.code) for f in res.findings}
    assert (1, "integrity.nan_inf") in codes, codes
    assert (3, "video.frozen") in codes, codes
    clean_errs = [f for f in res.findings if f.severity == "error" and f.episode in (0, 2, 4, 5)]
    assert not clean_errs, clean_errs


def test_robomimic_multi_demo_roundtrip(tmp_path):
    rng = np.random.default_rng(13)
    h5_path = str(tmp_path / "demos.hdf5")
    with h5py.File(h5_path, "w") as f:
        data = f.create_group("data")
        data.attrs["env_args"] = json.dumps({"env_name": "Lift", "env_kwargs": {"control_freq": synth.FPS}})
        for i in range(6):
            action, state, frames, _ = synth.make_episode(0, rng, 150)
            if i == 1:
                state[80, 1] += 400.0  # glitch
            if i == 3:
                action[:, 5] = 60.0 - action[:, 5]  # gripper sign flip
            g = data.create_group(f"demo_{i}")
            g.create_dataset("actions", data=action)
            obs = g.create_group("obs")
            obs.create_dataset("robot0_joint_pos", data=state[:, :5])
            obs.create_dataset("robot0_gripper_qpos", data=state[:, 5:6])
            obs.create_dataset("agentview_image", data=np.asarray(frames, dtype=np.uint8))

    ds = load(h5_path)
    assert ds.fmt == "hdf5" and ds.version == "robomimic" and len(ds.episodes) == 6
    assert ds.robot_type == "Lift"
    assert abs(ds.fps - synth.FPS) < 0.1
    assert ds.episodes[0].state.shape == (150, 6)
    assert "gripper" in ds.episodes[0].names["observation.state"][5].lower()

    res = run_audit(ds, workers=1)
    codes = {(f.episode, f.code) for f in res.findings}
    assert (1, "spikes.glitch") in codes, codes
    assert (3, "sign.inverted") in codes, codes
    clean_errs = [f for f in res.findings if f.severity == "error" and f.episode in (0, 2, 4, 5)]
    assert not clean_errs, clean_errs


def test_hdf5_cli_audit(tmp_path):
    rng = np.random.default_rng(14)
    data_dir = tmp_path / "aloha"
    data_dir.mkdir()
    for i in range(4):
        action, state, frames, wrist = synth.make_episode(0, rng, 120)
        if i == 1:
            state[40:42, 0] = np.nan
        _write_aloha_uncompressed(str(data_dir / f"ep_{i}.hdf5"), action, state, frames, wrist)

    out = tmp_path / "report"
    p = subprocess.run(
        [sys.executable, "-m", "lampic", "audit", str(data_dir), "--out", str(out), "--workers", "1"],
        capture_output=True, text=True,
    )
    assert p.returncode == 1, p.stdout + p.stderr
    q = json.loads((out / "quarantine.json").read_text())
    assert q["format"] == "hdf5"
    assert q["quarantine_episodes"] == [1]
    assert "data:image/jpeg;base64" in (out / "autopsy.html").read_text()
