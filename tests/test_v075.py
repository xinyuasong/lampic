"""Faults of 0.7.4 in the export, the audit command and the acceptance report."""

import json
import os
import subprocess
import sys
import time

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import lampic
from lampic.cli import main

J = ["shoulder", "gripper"]
SRC = os.path.dirname(os.path.dirname(os.path.abspath(lampic.__file__)))


def _lerobot_v21(root, n_episodes=2, size=32, n=40, noise=False, tasks=("pick the cup",)):
    """A small LeRobot v2.1 dataset whose camera pictures are kept inside the parquet files."""
    features = {"action": {"dtype": "float32", "shape": [2], "names": J},
                "observation.state": {"dtype": "float32", "shape": [2], "names": J},
                "timestamp": {"dtype": "float32", "shape": [1], "names": None},
                "observation.images.top": {"dtype": "image", "shape": [size, size, 3],
                                           "names": ["height", "width", "channels"]}}
    (root / "meta").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    pic = np.random.default_rng(99)
    for i in range(n_episodes):
        s = np.cumsum(np.random.default_rng(i).normal(0, 0.02, (n, 2)), axis=0)
        cells = []
        for k in range(n):
            img = pic.integers(0, 255, (size, size, 3), dtype=np.uint8) if noise else np.full((size, size, 3), 60 + 3 * k, np.uint8)
            cells.append({"bytes": cv2.imencode(".jpg", img)[1].tobytes(), "path": None})
        pq.write_table(pa.table({
            "action": (s + 0.001).tolist(), "observation.state": s.tolist(),
            "timestamp": np.arange(n, dtype=np.float32) / 10, "episode_index": [i] * n,
            "observation.images.top": pa.array(cells, type=pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
        }), root / "data" / "chunk-000" / f"episode_{i:06d}.parquet")
    (root / "meta" / "episodes.jsonl").write_text(
        "".join(json.dumps({"episode_index": i, "length": n, "tasks": list(tasks)}) + "\n" for i in range(n_episodes)))
    (root / "meta" / "info.json").write_text(json.dumps(
        {"codebase_version": "v2.1", "total_episodes": n_episodes, "fps": 10, "features": features}))
    return str(root)


def _export_killed_part_way(cwd, args, ready):
    """Start `lampic export ARGS` as its own program and end it once READY() is true. Only that program is ended."""
    env = {**os.environ, "PYTHONPATH": SRC, "LAMPIC_NO_UPDATE_CHECK": "1", "OPENBLAS_NUM_THREADS": "1"}
    proc = subprocess.Popen([sys.executable, "-m", "lampic", "export", *args, "--quiet"], cwd=cwd, env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(400):
            if ready() or proc.poll() is not None:
                break
            time.sleep(0.05)
        time.sleep(0.3)
        if proc.poll() is not None:
            pytest.skip("the export ended before it could be stopped part way")
    finally:
        proc.kill()
        proc.wait()


def test_a_killed_overwrite_is_named_by_the_next_export(tmp_path, capsys):
    _lerobot_v21(tmp_path / "src", n_episodes=10, size=160, noise=True)
    export = ["export", str(tmp_path / "src"), "--out", str(tmp_path / "clean"), "--no-video", "--quiet"]
    assert main(export) == 0
    _export_killed_part_way(tmp_path, ["src", "--out", "clean", "--overwrite"],
                            lambda: any(n.startswith(".clean.lampic-new-") for n in os.listdir(tmp_path)))
    left, = (n for n in os.listdir(tmp_path) if n.startswith("."))
    capsys.readouterr()
    assert main([*export, "--overwrite"]) == 0
    assert left in capsys.readouterr().err
    assert (tmp_path / left).is_dir()                 # it could belong to an export that is still running


def test_export_killed_part_way_can_be_replaced_with_overwrite(tmp_path, capsys):
    _lerobot_v21(tmp_path / "src", n_episodes=10, size=160, noise=True)
    _export_killed_part_way(tmp_path, ["src", "--out", "fresh"], lambda: (tmp_path / "fresh" / "videos").is_dir())
    assert not (tmp_path / "fresh" / "meta" / "info.json").exists()          # it was stopped before the end
    assert main(["export", str(tmp_path / "src"), "--out", str(tmp_path / "fresh"), "--no-video", "--quiet"]) == 2
    assert "--overwrite" in capsys.readouterr().err                           # Lampic's own advice ...
    rc = main(["export", str(tmp_path / "src"), "--out", str(tmp_path / "fresh"), "--no-video", "--overwrite",
               "--quiet"])
    assert rc == 0, capsys.readouterr().err                                   # ... which it then refuses
    assert (tmp_path / "fresh" / "meta" / "info.json").is_file()


def _lerobot_v21_video(root, n_episodes=2, n=60, fps=30, pictures=59, clock_runs_on=True):
    """LeRobot v2.1 with one mp4 per episode. Picture k is brighter than picture k-1 by 3 gray levels."""
    from fractions import Fraction

    import av

    feats = {"action": {"dtype": "float32", "shape": [2], "names": J},
             "observation.state": {"dtype": "float32", "shape": [2], "names": J},
             "observation.images.top": {"dtype": "video", "shape": [64, 64, 3], "names": ["height", "width", "channels"]},
             "timestamp": {"dtype": "float32", "shape": [1], "names": None},
             **{k: {"dtype": "int64", "shape": [1], "names": None}
                for k in ("frame_index", "episode_index", "index", "task_index")}}
    (root / "meta").mkdir(parents=True)
    stripes = np.indices((64, 64)).sum(0) % 16 * 5 - 37
    for i in range(n_episodes):
        s = np.cumsum(np.random.default_rng(i).normal(0, 0.02, (n, 2)), axis=0)
        start = i * n / fps if clock_runs_on else 0.0
        p = root / "data" / "chunk-000" / f"episode_{i:06d}.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table({
            "action": pa.array((s + 0.001).tolist(), type=pa.list_(pa.float32())),
            "observation.state": pa.array(s.tolist(), type=pa.list_(pa.float32())),
            "timestamp": pa.array((start + np.arange(n) / fps).astype(np.float32)),
            "frame_index": pa.array(np.arange(n, dtype=np.int64)),
            "episode_index": pa.array(np.full(n, i, dtype=np.int64)),
            "index": pa.array(np.arange(i * n, i * n + n, dtype=np.int64)),
            "task_index": pa.array(np.zeros(n, dtype=np.int64))}), p)
        v = root / "videos" / "chunk-000" / "observation.images.top" / f"episode_{i:06d}.mp4"
        v.parent.mkdir(parents=True, exist_ok=True)
        with av.open(str(v), "w") as c:
            st = c.add_stream("libx264", rate=fps)
            st.width = st.height = 64
            st.pix_fmt, st.options = "yuv420p", {"crf": "18", "g": "2"}
            for k in range(pictures):
                img = np.clip(20 + 3 * k + stripes, 0, 255).astype(np.uint8)[:, :, None].repeat(3, 2)
                vf = av.VideoFrame.from_ndarray(img, format="rgb24")
                vf.pts, vf.time_base = k, Fraction(1, fps)
                c.mux(st.encode(vf))
            c.mux(st.encode())
    (root / "meta" / "episodes.jsonl").write_text(
        "".join(json.dumps({"episode_index": i, "tasks": ["move"], "length": n}) + "\n" for i in range(n_episodes)))
    (root / "meta" / "tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": "move"}) + "\n")
    (root / "meta" / "info.json").write_text(json.dumps({
        "codebase_version": "v2.1", "robot_type": "x", "total_episodes": n_episodes, "total_frames": n_episodes * n,
        "fps": fps, "chunks_size": 1000,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": feats}))
    return str(root)


def _brightness_per_row(out, episode):
    """Brightness of the picture LeRobot shows for each row of an exported episode (the one at from_timestamp + timestamp)."""
    import av

    from lampic.loaders import load

    ep = load(str(out)).episodes[episode]
    ref = ep.videos[0]
    with av.open(ref.path) as c:
        s = c.streams.video[0]
        shown = [(f.pts * float(s.time_base), float(f.to_ndarray(format="gray").mean())) for f in c.decode(s)]
    ts = np.array([t for t, _ in shown])
    return np.array([shown[int(np.argmin(np.abs(ts - (ref.from_ts + t))))][1] for t in ep.t])


def test_pictures_keep_their_order_when_the_clock_does_not_start_at_zero(tmp_path):
    src = _lerobot_v21_video(tmp_path / "src")
    assert main(["export", src, "--out", str(tmp_path / "out"), "--workers", "1", "--quiet"]) == 0
    m = json.loads((tmp_path / "out" / "meta" / "lampic_export.json").read_text())
    assert m["kept_original_episodes"] == [0, 1]
    for episode in (0, 1):
        got = _brightness_per_row(tmp_path / "out", episode)
        want = 20 + 3 * np.minimum(np.arange(60), 58)           # picture k for row k, the last one twice
        # pictures 0..58 differ by 174 gray levels from first to last
        assert np.abs(got - got[0] - (want - want[0])).max() < 8, f"episode {episode}: {np.round(got).tolist()}"


def _hdf5_folder(root, n=4, seed=1):
    import h5py

    root.mkdir(parents=True)
    for i in range(n):
        s = np.cumsum(np.random.default_rng(seed * 100 + i).normal(0, 0.02, (90, 2)), axis=0)
        with h5py.File(root / f"episode_{i}.hdf5", "w") as f:
            f.attrs["fps"] = 30.0
            f["observations/qpos"], f["action"] = s, s + 0.001
    return str(root)


def test_report_does_not_accept_after_an_audit_that_read_nothing(tmp_path, capsys):
    src, rep = _hdf5_folder(tmp_path / "ds"), str(tmp_path / "rep")
    assert main(["audit", src, "--no-video", "--out", rep, "--quiet"]) == 0
    for p in (tmp_path / "ds").iterdir():
        p.write_bytes(p.read_bytes()[:300])                    # the copy was cut off
    assert main(["audit", src, "--no-video", "--out", rep, "--quiet"]) == 2
    out = tmp_path / "report.html"
    rc = main(["report", rep, "--out", str(out), "--quiet"])
    said = out.read_text(encoding="utf-8") if out.exists() else ""
    assert rc == 2 or "Accept all" not in said, "the report accepts 4 episodes that the last audit could not read"


def test_verdicts_of_another_dataset_from_an_older_lampic_are_refused(tmp_path, capsys):
    import h5py

    a, b = _hdf5_folder(tmp_path / "A", seed=1), _hdf5_folder(tmp_path / "B", seed=2)
    for folder, bad in ((tmp_path / "A", 1), (tmp_path / "B", 2)):          # a reading that is not a number
        with h5py.File(folder / f"episode_{bad}.hdf5", "r+") as f:
            f["observations/qpos"][5, 0] = np.nan
    assert main(["audit", a, "--no-video", "--out", str(tmp_path / "ra"), "--quiet"]) == 1
    q = tmp_path / "ra" / "quarantine.json"
    doc = json.loads(q.read_text(encoding="utf-8"))
    assert doc["quarantine_episodes"] == [1]
    del doc["episode_fingerprints"]                                         # as every audit before 0.7.3 wrote it
    doc["tool_version"] = "0.7.2"
    q.write_text(json.dumps(doc), encoding="utf-8")
    capsys.readouterr()
    rc = main(["export", b, "--out", str(tmp_path / "out"), "--quarantine", str(q), "--no-video", "--quiet"])
    kept = []
    if rc == 0:
        kept = json.loads((tmp_path / "out" / "meta" / "lampic_export.json").read_text())["kept_original_episodes"]
    assert rc == 2, f"B was exported with A's verdicts: kept {kept}, of which episode 2 holds a NaN. " + capsys.readouterr().err


@pytest.mark.skipif(os.name != "nt", reason="Windows drops a space at the end of a folder name")
def test_out_folder_with_a_space_after_its_name_is_an_error_not_a_crash(tmp_path, capsys):
    """Windows: `export --out "clean " --overwrite` on an existing export ends in a traceback (FileNotFoundError) instead of exit 2."""
    src = _lerobot_v21(tmp_path / "src")
    assert main(["export", src, "--out", str(tmp_path / "clean"), "--no-video", "--quiet"]) == 0
    try:
        rc = main(["export", src, "--out", str(tmp_path / "clean") + " ", "--no-video", "--overwrite", "--quiet"])
    except OSError as e:
        pytest.fail(f"export crashed with {type(e).__name__}: {e}")
    assert rc in (0, 2)
    assert (tmp_path / "clean" / "meta" / "info.json").is_file()            # the old export is still whole


@pytest.mark.parametrize("how", ["relative", "absolute"])
def test_report_reads_no_file_outside_the_audit_folder(tmp_path, how):
    (tmp_path / "private").mkdir()
    (tmp_path / "received").mkdir()
    (tmp_path / "private" / "notes.json").write_text(json.dumps({
        "source": "another customer", "summary": {"episodes_checked": 3, "checks": {}},
        "quarantine_episodes": [1], "clean_episodes": [0, 2], "warn_episodes": [],
        "episodes": {"1": {"findings": [{"severity": "error", "code": "x", "check": "schema",
                                         "message": "PRIVATE TEXT from outside the audit folder"}]}},
        "dataset_findings": []}))
    where = "../private/notes.json" if how == "relative" else str(tmp_path / "private" / "notes.json")
    (tmp_path / "received" / "summary.json").write_text(json.dumps({"exit_code": 0, "totals": {}, "datasets": [
        {"slug": "ds", "source": "ds", "exit_code": 0, "quarantine": where, "report": None}]}))
    out = tmp_path / "report.html"
    main(["report", str(tmp_path / "received"), "--out", str(out), "--quiet"])
    assert not out.exists() or "PRIVATE TEXT" not in out.read_text(encoding="utf-8")


def test_hdf5_task_text_per_row_is_kept(tmp_path):
    import h5py

    (tmp_path / "ds").mkdir()
    s = np.cumsum(np.random.default_rng(0).normal(0, 0.02, (60, 2)), axis=0)
    want = ["pick the cup"] * 35 + ["close the lid"] * 25
    with h5py.File(tmp_path / "ds" / "episode_0.hdf5", "w") as f:
        f.attrs["fps"] = 30.0
        f["observations/qpos"], f["action"] = s, s + 0.001
        f.create_dataset("language_instruction", data=[t.encode() for t in want])
    assert main(["export", str(tmp_path / "ds"), "--out", str(tmp_path / "out"), "--no-video", "--quiet"]) == 0
    t = pq.read_table(tmp_path / "out" / "meta" / "tasks.parquet").to_pydict()
    names = dict(zip(t["task_index"], t["task"], strict=True))
    rows = pq.read_table(tmp_path / "out" / "data" / "chunk-000" / "file-000.parquet", columns=["task_index"])
    assert [names[i] for i in rows.column("task_index").to_pylist()] == want


def test_verdicts_of_an_older_lampic_for_this_dataset_are_used_with_a_warning(tmp_path, capsys, monkeypatch):
    src, rep = _hdf5_folder(tmp_path / "ds"), tmp_path / "rep"
    monkeypatch.chdir(src)
    assert main(["audit", ".", "--no-video", "--out", str(rep), "--quiet"]) == 0
    doc = json.loads((rep / "quarantine.json").read_text(encoding="utf-8"))
    del doc["episode_fingerprints"]
    for source in (".", "ds/", "D:\\data\\ds"):
        (rep / "quarantine.json").write_text(json.dumps({**doc, "source": source}), encoding="utf-8")
        capsys.readouterr()
        assert main(["export", src, "--out", str(tmp_path / "out"), "--quarantine", str(rep / "quarantine.json"),
                     "--no-video", "--overwrite", "--quiet"]) == 0
        assert "older Lampic" in capsys.readouterr().err


def test_a_failed_audit_keeps_the_verdicts_before_it_under_another_name(tmp_path, capsys):
    rep = tmp_path / "rep"
    assert main(["audit", _hdf5_folder(tmp_path / "ds"), "--no-video", "--out", str(rep), "--quiet"]) == 0
    before = (rep / "quarantine.json").read_text(encoding="utf-8")
    assert main(["audit", str(tmp_path / "typo"), "--no-video", "--out", str(rep), "--quiet"]) == 2
    assert (rep / "quarantine.previous.json").read_text(encoding="utf-8") == before
    assert "quarantine.previous.json" in capsys.readouterr().err
    assert main(["report", str(rep), "--out", str(tmp_path / "r.html"), "--quiet"]) == 2


@pytest.mark.parametrize("pictures", [59, 60])
def test_a_clock_that_starts_at_zero_is_left_as_it_is(tmp_path, pictures):
    src = _lerobot_v21_video(tmp_path / "src", n_episodes=1, pictures=pictures, clock_runs_on=False)
    assert main(["export", src, "--out", str(tmp_path / "out"), "--workers", "1", "--quiet"]) == 0
    got = _brightness_per_row(tmp_path / "out", 0)
    want = 20 + 3 * np.minimum(np.arange(60), pictures - 1)
    assert np.abs(got - got[0] - (want - want[0])).max() < 8
