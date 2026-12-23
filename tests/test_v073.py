"""0.7.3: export never touches files outside its folder and keeps the old copy until the new one is done;
broken clocks, missing picture columns and mixed episodes no longer hide problems."""

import json
import os
import re
import subprocess
import sys

import cv2
import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_v056 import _ds, _ep  # noqa: E402

from lampic import export as ex  # noqa: E402
from lampic.cli import main  # noqa: E402
from lampic.engine import run_audit  # noqa: E402
from lampic.loaders import load  # noqa: E402
from lampic.schema import VideoRef  # noqa: E402

J = ["a.pos", "b.pos"]


def _arm(idx, n=90, seed=None, fps=30.0):
    rng = np.random.default_rng(idx if seed is None else seed)
    s = np.cumsum(rng.normal(0, 0.02, (n, 2)), axis=0)
    return _ep(idx, s, s + 0.001, J, J, fps=fps)


def _with_camera(ep, key):
    ok, jpg = cv2.imencode(".jpg", np.full((32, 32, 3), 90, np.uint8))
    assert ok
    ep.videos = [VideoRef(key=key, kind="frames", frames=[(float(t), jpg.tobytes()) for t in ep.t])]
    return ep


def _files(root):
    return sorted(os.path.relpath(os.path.join(d, f), root) for d, _, fs in os.walk(root) for f in fs)


def _codes(res, episode=None):
    return {f.code for f in res.findings if episode is None or f.episode == episode}


# --- export: files -------------------------------------------------------------------------------

@pytest.mark.parametrize("key", [
    "observation.images.cam/../../../../other",
    "observation.images.cam\\..\\..\\..\\..\\other",
    "observation.images./../../../../other",
    "../../other",
])
def test_camera_name_cannot_write_outside_the_export(tmp_path, key):
    out = tmp_path / "work" / "out"
    ex.export_lerobot_v3(_ds([_with_camera(_arm(0), key)]), str(out))
    outside = [f for f in _files(tmp_path) if not f.startswith(os.path.join("work", "out") + os.sep)]
    assert outside == []
    videos = [f for f in _files(out) if f.endswith(".mp4")]
    assert len(videos) == 1 and videos[0].startswith("videos" + os.sep)
    # the copy is a normal dataset whose camera can be found again
    again = load(str(out))
    assert len(again.episodes[0].videos) == 1


@pytest.mark.parametrize("key", ["observation.images.front", "observation.images.wrist_cam-1",
                                 "observation.images.robot0.eye", "observation.images.カメラ"])
def test_ordinary_camera_names_stay_the_same(key):
    assert ex.normalize_video_key(key) == key


@pytest.mark.parametrize("tail", ["", ".", ".."])
def test_camera_name_without_a_usable_name(tail):
    assert ex.normalize_video_key("observation.images." + tail) == "observation.images.camera"


def _link(link, target):
    """LINK as another name of the folder TARGET. Windows lets only some users make links, and everyone make junctions."""
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError:
        if os.name != "nt":
            raise
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True)


def _photos(tmp_path):
    real = tmp_path / "photos"
    real.mkdir()
    (real / "holiday.jpg").write_text("keep me")
    return real


def test_overwrite_refuses_a_linked_folder(tmp_path):
    real = _photos(tmp_path)
    link = tmp_path / "out"
    _link(link, real)
    with pytest.raises(ValueError, match="link"):
        ex.export_lerobot_v3(_ds([_arm(0)]), str(link), overwrite=True)
    assert _files(real) == ["holiday.jpg"]


def test_overwrite_works_below_a_linked_parent(tmp_path):
    (tmp_path / "disk").mkdir()
    _link(tmp_path / "short", tmp_path / "disk")
    out = tmp_path / "short" / "out"
    ex.export_lerobot_v3(_ds([_arm(0)]), str(out))
    s = ex.export_lerobot_v3(_ds([_arm(0), _arm(1)]), str(out), overwrite=True)
    assert s["total_episodes"] == 2 and s["out_dir"] == str(out)
    assert os.listdir(tmp_path / "disk") == ["out"]


def test_overwrite_keeps_the_old_export_when_nothing_is_left_to_save(tmp_path):
    out = tmp_path / "out"
    ex.export_lerobot_v3(_ds([_arm(0)]), str(out))
    before = _files(out)
    with pytest.raises(ValueError, match="no episodes remain"):
        ex.export_lerobot_v3(_ds([_arm(0)]), str(out), keep_episodes=[], overwrite=True)
    assert _files(out) == before


def test_overwrite_keeps_the_old_export_when_the_new_one_fails(tmp_path):
    out = tmp_path / "out"
    ex.export_lerobot_v3(_ds([_arm(0)]), str(out))
    before = _files(out)
    bad = _arm(1)
    bad.videos = [VideoRef(key="cam", kind="frames", frames=[(0.0, b"not a picture")])]
    with pytest.raises(ValueError, match="no decodable frames"):
        ex.export_lerobot_v3(_ds([bad]), str(out), overwrite=True)
    assert _files(out) == before
    assert os.listdir(tmp_path) == ["out"]     # no half-written copy left behind


def test_overwrite_replaces_the_whole_old_export(tmp_path):
    out = tmp_path / "out"
    ex.export_lerobot_v3(_ds([_arm(0)]), str(out))
    (out / "stale.txt").write_text("old")
    mode = os.stat(out).st_mode
    ex.export_lerobot_v3(_ds([_arm(0), _arm(1)]), str(out), overwrite=True)
    assert "stale.txt" not in _files(out)
    assert json.loads((out / "meta" / "info.json").read_text())["total_episodes"] == 2
    assert os.listdir(tmp_path) == ["out"]
    assert os.stat(out).st_mode == mode


# --- clocks --------------------------------------------------------------------------------------

@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("at", [0, 40, 89])
def test_unreadable_timestamp_is_an_error(value, at):
    a, b = _arm(0), _arm(1)
    a.t[at] = value
    res = run_audit(_ds([a, b]), video=False)
    f = [f for f in res.findings if f.code == "schema.timestamp_invalid"]
    assert [(x.episode, x.severity, x.frames, x.value) for x in f] == [(0, "error", (at, at), 1.0)]
    assert res.quarantined == [0]
    assert not [c for c in _codes(res) if c.endswith("check_failed") or c.startswith("schema.timestamp_") and
                c != "schema.timestamp_invalid"]


def test_one_infinite_timestamp_does_not_hide_the_other_episodes():
    a, b = _arm(0), _arm(1)
    a.t[5] = 0.0
    b.t[-1] = np.inf
    res = run_audit(_ds([a, b]), video=False)
    assert "schema.timestamp_order" in _codes(res, 0)
    assert res.quarantined == [0, 1]


def test_an_episode_with_no_readable_timestamp_at_all():
    a, b = _arm(0), _arm(1)
    a.t[:] = np.nan
    res = run_audit(_ds([a, b]), video=False)
    assert res.quarantined == [0]
    assert not [c for c in _codes(res) if c.endswith("check_failed")]


def test_the_other_checks_still_run_on_an_episode_with_a_bad_timestamp():
    a = _arm(0, n=300)
    a.t[7] = np.nan
    a.signals["action"][20, 0] = np.nan
    res = run_audit(_ds([a, _arm(1, n=300)]), video=False)
    assert {"schema.timestamp_invalid", "integrity.nan_inf"} <= _codes(res, 0)


def test_camera_checks_survive_a_bad_timestamp():
    a, b = (_with_camera(_arm(i), "cam") for i in (0, 1))
    a.t[3] = np.nan
    a.videos[0].frames[3] = (float("nan"), a.videos[0].frames[3][1])
    good = run_audit(_ds([_with_camera(_arm(0), "cam"), b]), workers=1)
    res = run_audit(_ds([a, b]), workers=1)
    assert _codes(res) == _codes(good) | {"schema.timestamp_invalid"}


def test_the_report_plots_an_episode_with_a_bad_timestamp(tmp_path):
    t = np.arange(40, dtype=np.float32) / 10
    t[4] = np.nan
    src = _write_images(tmp_path / "d", cells=_jpeg_cells(), t=t)
    assert main(["audit", src, "--no-video", "--out", str(tmp_path / "r")]) == 1
    html = (tmp_path / "r" / "autopsy.html").read_text()
    assert "<polyline" in html and not re.search(r'[" ,]nan[" ,]', html)


# --- duplicates ----------------------------------------------------------------------------------

def test_an_episode_with_other_signals_does_not_switch_off_the_duplicate_check():
    a, b, c = _arm(0), _arm(1, seed=0), _arm(2)
    for e in (a, b):
        del e.signals["observation.state"], e.names["observation.state"]
    res = run_audit(_ds([a, b, c]), video=False)
    assert "integrity.duplicate_episode" in _codes(res, 1)
    assert "integrity.check_failed" not in _codes(res)


def test_a_command_is_not_a_duplicate_of_a_measurement():
    a, b = _arm(0), _arm(1)
    b.signals["action"] = a.signals["observation.state"].copy()
    del a.signals["action"], a.names["action"]
    del b.signals["observation.state"], b.names["observation.state"]
    res = run_audit(_ds([a, b]), video=False)
    assert "integrity.duplicate_episode" not in _codes(res)


# --- loaders -------------------------------------------------------------------------------------

def _write_images(root, cells=None, fps=10, declared=True, t=None, n_episodes=2):
    """A small v2.1 dataset whose camera is stored inside the parquet file."""
    n = 40
    features = {"action": {"dtype": "float32", "shape": [2], "names": J},
                "observation.state": {"dtype": "float32", "shape": [2], "names": J},
                "timestamp": {"dtype": "float32", "shape": [1], "names": None}}
    if declared:
        features["observation.images.top"] = {"dtype": "image", "shape": [32, 32, 3],
                                              "names": ["height", "width", "channels"]}
    (root / "meta").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    for i in range(n_episodes):
        e = _arm(i, n=n)
        cols = {"action": e.signals["action"].tolist(), "observation.state": e.signals["observation.state"].tolist(),
                "timestamp": np.arange(n, dtype=np.float32) / 10 if t is None else t,
                "episode_index": [i] * n}
        if cells is not None:
            cols["observation.images.top"] = pa.array(
                cells, type=pa.struct([("bytes", pa.binary()), ("path", pa.string())]))
        pq.write_table(pa.table(cols), root / "data" / "chunk-000" / f"episode_{i:06d}.parquet")
    (root / "meta" / "episodes.jsonl").write_text(
        "".join(json.dumps({"episode_index": i, "length": n}) + "\n" for i in range(n_episodes)))
    (root / "meta" / "info.json").write_text(json.dumps(
        {"codebase_version": "v2.1", "total_episodes": n_episodes, "fps": fps, "features": features}))
    return str(root)


def _jpeg_cells():
    return [{"bytes": cv2.imencode(".jpg", np.full((32, 32, 3), 60 + 3 * i, np.uint8))[1].tobytes(), "path": None}
            for i in range(40)]


def test_a_missing_picture_column_is_an_error(tmp_path):
    res = run_audit(load(_write_images(tmp_path / "d")), video=False)
    f = [f for f in res.findings if f.code == "schema.missing_column"]
    assert [(x.episode, x.severity, x.camera) for x in f] == [(0, "error", "observation.images.top"),
                                                              (1, "error", "observation.images.top")]


def test_a_picture_column_without_pictures_is_an_error(tmp_path):
    cells = [{"bytes": None, "path": None}] * 40
    res = run_audit(load(_write_images(tmp_path / "d", cells=cells)), video=False)
    assert [(f.episode, f.severity) for f in res.findings if f.code == "schema.no_pictures"] == [(0, "error"), (1, "error")]


def test_pictures_kept_in_separate_files_are_reported_as_not_checked(tmp_path):
    cells = [{"bytes": None, "path": f"images/frame_{i:06d}.png"} for i in range(40)]
    res = run_audit(load(_write_images(tmp_path / "d", cells=cells)), video=False)
    assert {f.severity for f in res.findings if f.code == "schema.no_pictures"} == {"warn"}
    assert res.quarantined == []


def test_a_healthy_picture_column_is_quiet(tmp_path):
    ds = load(_write_images(tmp_path / "d", cells=_jpeg_cells()))
    assert len(ds.episodes[0].videos) == 1
    assert not {"schema.no_pictures", "schema.missing_column"} & _codes(run_audit(ds, video=False))


@pytest.mark.parametrize("fps", ["NaN", float("nan"), float("inf"), -10, "fast"])
def test_unusable_fps_is_reported_and_measured_from_the_timestamps(tmp_path, fps):
    ds = load(_write_images(tmp_path / "d", cells=_jpeg_cells(), fps=fps))
    assert ds.fps == pytest.approx(10) and ds.episodes[0].fps == pytest.approx(10)
    res = run_audit(ds, video=False)
    assert [(f.severity, f.episode) for f in res.findings if f.code == "schema.bad_fps"] == [("error", None)]
    assert not [c for c in _codes(res) if c.startswith("schema.timestamp")]


def test_unusable_fps_does_not_crash_the_command(tmp_path, capsys):
    src = _write_images(tmp_path / "d", cells=_jpeg_cells(), fps="NaN")
    assert main(["audit", src, "--no-video", "--out", str(tmp_path / "r")]) == 1
    assert "schema.bad_fps" in (tmp_path / "r" / "quarantine.json").read_text()


def _hdf5(path, stamps, n=60):
    with h5py.File(path, "w") as f:
        for i in range(2):
            s = np.cumsum(np.random.default_rng(i).normal(0, 0.02, (n, 2)), axis=0)
            g = f.create_group(f"data/demo_{i}")
            g["actions"], g["obs/joint_pos"] = s + 0.001, s
            g["timestamps"] = stamps
    return str(path)


def test_hdf5_keeps_a_broken_clock_so_it_can_be_reported(tmp_path):
    stamps = np.arange(60) / 10.0 + 5.0
    stamps[7] = np.nan
    ds = load(_hdf5(tmp_path / "a.hdf5", stamps))
    assert ds.episodes[0].fps == pytest.approx(10)
    res = run_audit(ds, video=False)
    assert "schema.timestamp_invalid" in _codes(res, 0) and res.quarantined == [0, 1]


def test_hdf5_first_timestamp_unreadable(tmp_path):
    stamps = np.arange(60) / 10.0 + 5.0
    stamps[0] = np.nan
    ds = load(_hdf5(tmp_path / "a.hdf5", stamps))
    assert np.isfinite(ds.episodes[0].t[1:]).all() and ds.episodes[0].fps == pytest.approx(10)
    assert "schema.timestamp_invalid" in _codes(run_audit(ds, video=False), 0)


def test_hdf5_says_when_the_clock_has_the_wrong_length(tmp_path):
    ds = load(_hdf5(tmp_path / "a.hdf5", np.arange(59) / 10.0))
    f = [f for f in run_audit(ds, video=False).findings if f.code == "schema.timestamp_length"]
    assert [(x.episode, x.severity) for x in f] == [(0, "warn"), (1, "warn")]


def test_hdf5_healthy_clock_is_quiet(tmp_path):
    ds = load(_hdf5(tmp_path / "a.hdf5", np.arange(60) / 10.0))
    assert not [c for c in _codes(run_audit(ds, video=False)) if c.startswith("schema.timestamp")]


def test_hdf5_single_start_time_is_not_a_clock(tmp_path):
    ds = load(_hdf5(tmp_path / "a.hdf5", np.array([1765000000.0])))
    assert "schema.timestamp_length" not in _codes(run_audit(ds, video=False))


@pytest.mark.parametrize("video", [False, True])
def test_rows_without_a_picture_are_reported_once(tmp_path, video):
    cells = _jpeg_cells()
    cells[20:25] = [{"bytes": None, "path": None}] * 5
    res = run_audit(load(_write_images(tmp_path / "d", cells=cells)), video=video, workers=1)
    found = [f for f in res.findings if f.code in ("schema.no_pictures", "video.missing_frames", "video.dropped_frames")]
    assert [(f.episode, f.severity) for f in found if f.code == "schema.no_pictures"] == [(0, "error"), (1, "error")]
    assert "5 of its 40 rows" in found[0].message and "20" in found[0].message
    assert "video.missing_frames" not in {f.code for f in found}
