"""Clean LeRobot v3.0 export tests across LeRobot v2.1, HDF5, and v3.0 sources."""

import json
import os
import subprocess
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import synth  # noqa: E402

from lampic.engine import run_audit  # noqa: E402
from lampic.export import export_lerobot_v3  # noqa: E402
from lampic.loaders import load  # noqa: E402


def test_export_lerobot_v21_to_v3_with_quarantine(tmp_path):
    src = synth.write_v21(str(tmp_path / "src_v21"), n_episodes=synth.N_EPISODES, seed=2, n_frames=180)
    report_dir = tmp_path / "report"
    p1 = subprocess.run(
        [sys.executable, "-m", "lampic", "audit", src, "--out", str(report_dir), "--workers", "1", "--full-video"],
        capture_output=True, text=True,
    )
    assert p1.returncode == 1, p1.stdout + p1.stderr
    qdoc = json.loads((report_dir / "quarantine.json").read_text())
    expected_clean = qdoc["clean_episodes"]
    assert len(expected_clean) >= 5

    out_v3 = tmp_path / "clean_v3"
    p2 = subprocess.run(
        [
            sys.executable, "-m", "lampic", "export", src,
            "--out", str(out_v3),
            "--quarantine", str(report_dir / "quarantine.json"),
        ],
        capture_output=True, text=True,
    )
    assert p2.returncode == 0, p2.stdout + p2.stderr

    info = json.loads((out_v3 / "meta" / "info.json").read_text())
    assert info["codebase_version"] == "v3.0"
    assert info["total_episodes"] == len(expected_clean)
    assert (out_v3 / "meta" / "stats.json").is_file()
    assert (out_v3 / "meta" / "tasks.parquet").is_file()
    assert (out_v3 / "meta" / "lampic_export.json").is_file()

    ds_v3 = load(str(out_v3))
    assert ds_v3.fmt == "lerobot" and ds_v3.version == "v3.0"
    assert [e.index for e in ds_v3.episodes] == list(range(len(expected_clean)))

    res_v3 = run_audit(ds_v3, workers=1)
    errs = [f for f in res_v3.findings if f.severity == "error"]
    assert not errs, [(f.episode, f.code, f.message) for f in errs]
    assert res_v3.quarantined == []


def test_export_exclude_warn_live_audit(tmp_path):
    src = synth.write_v21(str(tmp_path / "src_v21"), n_episodes=18, seed=4, n_frames=180)
    out_v3 = tmp_path / "strict_v3"
    p = subprocess.run(
        [
            sys.executable, "-m", "lampic", "export", src,
            "--out", str(out_v3),
            "--exclude-warn",
            "--workers", "1",
        ],
        capture_output=True, text=True,
    )
    assert p.returncode == 0, p.stdout + p.stderr
    manifest = json.loads((out_v3 / "meta" / "lampic_export.json").read_text())
    assert 7 in manifest["dropped_original_episodes"]  # idle_tail warning dropped

    res_v3 = run_audit(load(str(out_v3)), workers=1)
    errs = [f for f in res_v3.findings if f.severity == "error"]
    assert not errs, [(f.episode, f.code, f.message) for f in errs]


def test_export_hdf5_to_lerobot_v3(tmp_path):
    rng = np.random.default_rng(21)
    h5_dir = tmp_path / "aloha_raw"
    h5_dir.mkdir()
    for i in range(6):
        action, state, frames, wrist = synth.make_episode(0, rng, 150)
        if i == 1:
            state[50:53, 2] = np.nan
        if i == 4:
            action[:, 5] = 60.0 - action[:, 5]
        with h5py.File(str(h5_dir / f"ep_{i}.hdf5"), "w") as f:
            f.attrs["fps"] = synth.FPS
            f.attrs["robot_type"] = "aloha_test"
            f.attrs["joint_names"] = json.dumps(synth.NAMES)
            f.create_dataset("action", data=action)
            obs = f.create_group("observations")
            obs.create_dataset("qpos", data=state)
            imgs = obs.create_group("images")
            imgs.create_dataset("front", data=np.asarray(frames, dtype=np.uint8))
            imgs.create_dataset("wrist", data=np.asarray(wrist, dtype=np.uint8))

    out_v3 = tmp_path / "aloha_v3"
    p = subprocess.run(
        [sys.executable, "-m", "lampic", "export", str(h5_dir), "--out", str(out_v3), "--workers", "1"],
        capture_output=True, text=True,
    )
    assert p.returncode == 0, p.stdout + p.stderr

    ds_v3 = load(str(out_v3))
    assert ds_v3.fmt == "lerobot" and ds_v3.version == "v3.0"
    assert len(ds_v3.episodes) == 4
    assert ds_v3.robot_type == "aloha_test"
    res_v3 = run_audit(ds_v3, workers=1)
    errs = [f for f in res_v3.findings if f.severity == "error"]
    assert not errs, [(f.episode, f.code, f.message) for f in errs]

    # Re-exporting v3 -> v3 (subset of 3 episodes) slices packed MP4s cleanly
    out_v3_sub = tmp_path / "aloha_v3_sub"
    export_lerobot_v3(ds_v3, str(out_v3_sub), keep_episodes=[0, 2, 3])
    ds_sub = load(str(out_v3_sub))
    assert len(ds_sub.episodes) == 3
    res_sub = run_audit(ds_sub, workers=1)
    sub_errs = [f for f in res_sub.findings if f.severity == "error"]
    assert not sub_errs, [(f.episode, f.code, f.message) for f in sub_errs]


def test_v3_stale_episode_metadata(tmp_path):
    """An edited v3 dataset with a leftover meta/episodes file: duplicated episodes with other
    row ranges, and an episode that has no rows. Reported, not a crash."""
    import glob

    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    src = synth.write_v21(str(tmp_path / "src_v21"), n_episodes=6, seed=5, n_frames=150)
    out_v3 = tmp_path / "v3"
    p = subprocess.run([sys.executable, "-m", "lampic", "export", src, "--out", str(out_v3), "--no-video"],
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stdout + p.stderr
    meta = sorted(glob.glob(str(out_v3 / "meta" / "episodes" / "*" / "*.parquet")))[0]
    t = pq.read_table(meta)
    stale = t.filter(pc.greater_equal(t.column("episode_index"), 3))
    shift = lambda c: pc.add(stale.column(c), 7)  # noqa: E731
    stale = stale.set_column(stale.schema.get_field_index("length"), "length", shift("length"))
    stale = stale.set_column(stale.schema.get_field_index("dataset_from_index"), "dataset_from_index",
                             shift("dataset_from_index"))
    last = stale.slice(len(stale) - 1, 1)
    last = last.set_column(last.schema.get_field_index("episode_index"), "episode_index",
                           pc.add(last.column("episode_index"), 1))
    import pyarrow as pa
    pq.write_table(pa.concat_tables([stale, last]), os.path.join(os.path.dirname(meta), "file-999.parquet"))

    ds = load(str(out_v3))
    assert sorted(e.index for e in ds.episodes) == list(range(len(ds.episodes)))
    res = run_audit(ds, video=False, workers=1)
    codes = {f.code: f for f in res.findings if f.check == "schema"}
    assert "schema.duplicate_episode_meta" in codes and codes["schema.duplicate_episode_meta"].value == len(stale) > 0
    assert "schema.no_rows" in codes
