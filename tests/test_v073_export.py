"""0.7.3: what `lampic export` may touch on disk, and that the copy says the same as the source."""

import json
import os
import stat
import sys

import cv2
import h5py
import numpy as np
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_v056 import _ds  # noqa: E402
from test_v073 import _arm, _codes, _files, _jpeg_cells, _link, _photos, _with_camera, _write_images  # noqa: E402

from lampic import export as ex  # noqa: E402
from lampic.cli import main  # noqa: E402
from lampic.engine import run_audit  # noqa: E402
from lampic.loaders import load  # noqa: E402
from lampic.schema import VideoRef  # noqa: E402


def _pictures(levels, times):
    """A camera whose picture k is plain gray of brightness LEVELS[k], shown at TIMES[k]."""
    out = []
    for lv, t in zip(levels, times, strict=True):
        out.append((float(t), cv2.imencode(".png", np.full((32, 48, 3), lv, np.uint8))[1].tobytes()))
    return out


def _levels(out, episode=0, cam=0):
    """Brightness of the picture LeRobot finds for each row: the one shown at from_timestamp + timestamp."""
    import av

    ds = load(str(out))
    ep = ds.episodes[episode]
    ref = ep.videos[cam]
    with av.open(ref.path) as c:
        s = c.streams.video[0]
        shown = [(f.pts * float(s.time_base), float(f.to_ndarray(format="gray").mean())) for f in c.decode(s)]
    ts = np.array([t for t, _ in shown])
    k = [int(np.argmin(np.abs(ts - (ref.from_ts + t)))) for t in ep.t]
    assert max(abs(ts[i] - (ref.from_ts + t)) for i, t in zip(k, ep.t, strict=True)) < 1e-4   # LeRobot's tolerance
    return np.array([shown[i][1] for i in k])


# --- the output folder ---------------------------------------------------------------------------

def test_source_folder_is_found_under_any_name(tmp_path, monkeypatch):
    """Two names of one folder (Mac capitals, `\\\\?\\` on Windows): realpath can't tell, the disk can."""
    src = tmp_path / "Robots"
    (src / "meta").mkdir(parents=True)
    (src / "meta" / "info.json").write_text("{}")
    alias = tmp_path / "second"
    _link(alias, src)
    real = os.path.realpath
    monkeypatch.setattr(os.path, "realpath", lambda p, **k: os.path.abspath(p) if "second" in str(p) else real(p, **k))
    for out in (alias, alias / "sub"):
        with pytest.raises(ValueError, match="source"):
            ex._check_out_dir(str(out), [str(src)], True)
    with pytest.raises(ValueError, match="source"):
        ex._check_out_dir(str(alias), [str(src / "meta")], True)


def test_overwrite_refuses_a_folder_that_is_no_dataset(tmp_path):
    """`--out ~/Documents --overwrite` must not empty ~/Documents."""
    docs = _photos(tmp_path)
    with pytest.raises(ValueError, match="no dataset"):
        ex.export_lerobot_v3(_ds([_arm(0)]), str(docs), overwrite=True)
    assert _files(docs) == ["holiday.jpg"]


def test_overwrite_refuses_a_disk_inside_the_old_export(tmp_path, monkeypatch):
    out = tmp_path / "out"
    ex.export_lerobot_v3(_ds([_arm(0)]), str(out))
    (out / "recordings").mkdir()
    (out / "recordings" / "take.bin").write_text("keep")
    real = os.path.ismount
    monkeypatch.setattr(os.path, "ismount", lambda p: os.path.basename(p) == "recordings" or real(p))
    with pytest.raises(ValueError, match="disk"):
        ex.export_lerobot_v3(_ds([_arm(0)]), str(out), overwrite=True)
    assert (out / "recordings" / "take.bin").exists()


def test_failed_swap_and_undo_say_where_the_old_export_is(tmp_path, monkeypatch):
    out = tmp_path / "out"
    ex.export_lerobot_v3(_ds([_arm(0)]), str(out))
    before = _files(out)
    real, calls = os.rename, []

    def rename(a, b):
        calls.append(a)
        if len(calls) > 1:
            raise OSError("in use")
        real(a, b)

    monkeypatch.setattr(os, "rename", rename)
    with pytest.raises(OSError) as e:
        ex.export_lerobot_v3(_ds([_arm(0)]), str(out), overwrite=True)
    old = [p for p in tmp_path.iterdir() if "-old-" in p.name]
    assert len(old) == 1 and str(old[0]) in str(e.value) and _files(old[0]) == before


def test_old_export_that_cannot_be_deleted_is_named(tmp_path, monkeypatch, capsys):
    out = tmp_path / "out"
    ex.export_lerobot_v3(_ds([_arm(0)]), str(out))
    monkeypatch.setattr(ex, "_delete", lambda p: False)
    ex.export_lerobot_v3(_ds([_arm(0)]), str(out), overwrite=True)
    old = [p.name for p in tmp_path.iterdir() if "-old-" in p.name]
    assert len(old) == 1 and old[0] in capsys.readouterr().err


def test_read_only_files_are_deleted_with_the_old_export(tmp_path):
    d = tmp_path / "old" / "sub"
    d.mkdir(parents=True)
    (d / "a.txt").write_text("x")
    os.chmod(d / "a.txt", stat.S_IREAD)
    os.chmod(d, stat.S_IREAD | stat.S_IEXEC)
    assert ex._delete(str(tmp_path / "old")) and not (tmp_path / "old").exists()


def _one_hdf5(path, n=60, seed=0, **attrs):
    path.parent.mkdir(exist_ok=True)
    s = np.cumsum(np.random.default_rng(seed).normal(0, 0.02, (n, 2)), axis=0)
    with h5py.File(path, "w") as f:
        f["observations/qpos"], f["action"] = s, s + 0.001
        f.attrs["fps"] = 30
        f.attrs.update(attrs)
    return str(path)


def test_one_file_can_be_exported_next_to_itself(tmp_path, monkeypatch):
    _one_hdf5(tmp_path / "take.hdf5")
    monkeypatch.chdir(tmp_path)
    assert main(["export", "take.hdf5", "--out", "clean", "--no-video"]) == 0
    assert (tmp_path / "clean" / "meta" / "info.json").is_file()
    assert main(["export", "take.hdf5", "--out", ".", "--no-video", "--overwrite"]) == 2
    assert (tmp_path / "take.hdf5").is_file()


# --- cameras -------------------------------------------------------------------------------------

@pytest.mark.parametrize("a, b", [("wrist/left", "wrist_left"), ("Front", "front")])
def test_two_cameras_never_share_a_folder(tmp_path, a, b):
    ep = _arm(0, n=30)
    ep.videos = [VideoRef(key=f"observation.images.{k}", kind="frames", frames=_pictures([lv] * 30, ep.t))
                 for k, lv in ((a, 60), (b, 180))]
    s = ex.export_lerobot_v3(_ds([ep]), str(tmp_path / "out"))
    assert len({k.casefold() for k in s["video_keys"]}) == 2
    got = {round(float(np.median(_levels(tmp_path / "out", cam=i))) / 60) for i in range(2)}
    assert got == {1, 3}


def test_the_same_folder_name_in_two_episodes_is_not_one_camera(tmp_path, capsys):
    a = _with_camera(_arm(0), "observation.images.wrist/left")
    b = _with_camera(_arm(1), "observation.images.wrist_left")
    s = ex.export_lerobot_v3(_ds([a, b]), str(tmp_path / "out"))
    assert s["video_keys"] == [] and len(s["dropped_cameras"]) == 2
    assert "dropped camera" in capsys.readouterr().err


def test_slow_camera_keeps_its_place_in_time(tmp_path):
    """MCAP: joints at 100 Hz, camera at 25 Hz. Every row gets the picture that was current then."""
    ep = _arm(0, n=200, fps=100.0)
    ep.videos = [VideoRef(key="cam", kind="frames", frames=_pictures(np.arange(50) * 4 + 20, np.arange(50) / 25))]
    ex.export_lerobot_v3(_ds([ep]), str(tmp_path / "out"))
    want = np.clip(np.round(np.arange(200) / 4), 0, 49) * 4 + 20
    assert np.abs(_levels(tmp_path / "out") - want).max() <= 5


def test_camera_that_starts_late_is_not_moved_to_the_start(tmp_path):
    ep = _arm(0, n=60)
    ep.videos = [VideoRef(key="cam", kind="frames", frames=_pictures(np.arange(30) * 6 + 20, 1 + np.arange(30) / 30))]
    ex.export_lerobot_v3(_ds([ep]), str(tmp_path / "out"))
    got = _levels(tmp_path / "out")
    assert np.abs(got[:30] - 20).max() < 3 and np.abs(got[30:] - (np.arange(30) * 6 + 20)).max() < 3


def test_rows_and_pictures_agree_after_a_hole_in_the_clock(tmp_path):
    """A kept episode with a hole in its timestamps: LeRobot looks a picture up by time, so a row after the hole must
    not get a later picture, nor the last rows the next episode's."""
    a, b = _arm(0, n=60), _arm(1, n=60)
    for e, base in ((a, 20), (b, 180)):
        e.videos = [VideoRef(key="cam", kind="frames", frames=_pictures(base + np.arange(60), e.t))]
    hole = np.where(np.arange(60) >= 40, 3 / 30, 0)
    a.t = a.t + hole
    a.videos[0].frames = [(t, p) for t, (_, p) in zip(a.t, a.videos[0].frames, strict=True)]
    s = ex.export_lerobot_v3(_ds([a, b]), str(tmp_path / "out"))
    assert s["retimed_episodes"] == [0]
    assert np.abs(_levels(tmp_path / "out", 0) - (20 + np.arange(60))).max() < 3
    again = load(str(tmp_path / "out"))
    np.testing.assert_allclose(again.episodes[0].t, np.arange(60) / 30, atol=1e-6)


def test_a_measured_rate_becomes_the_whole_number_it_is(tmp_path):
    """LeRobot declares fps as a whole number; a clock measured from an HDF5 file says 29.96."""
    ep = _arm(0, fps=29.96)
    ds = _ds([ep])
    ds.fmt = "hdf5"
    ex.export_lerobot_v3(ds, str(tmp_path / "out"))
    assert json.loads((tmp_path / "out" / "meta" / "info.json").read_text())["fps"] == 30


def test_an_episode_at_another_rate_is_named(tmp_path, capsys):
    s = ex.export_lerobot_v3(_ds([_arm(0), _arm(1), _arm(2, fps=60.0)]), str(tmp_path / "out"))
    assert s["other_rate_episodes"] == [2] and "episodes [2]" in capsys.readouterr().err


def test_camera_statistics_are_written(tmp_path):
    ep = _arm(0, n=40)
    ep.videos = [VideoRef(key="cam", kind="frames", frames=_pictures([51] * 20 + [153] * 20, ep.t))]
    ex.export_lerobot_v3(_ds([ep]), str(tmp_path / "out"))
    st = json.loads((tmp_path / "out" / "meta" / "stats.json").read_text())["cam"]
    assert np.shape(st["mean"]) == (3, 1, 1)
    assert np.allclose(st["mean"], 0.4, atol=0.02) and np.allclose(st["std"], 0.2, atol=0.02)
    assert np.allclose(st["min"], 0.2, atol=0.02) and np.allclose(st["max"], 0.6, atol=0.02)


# --- tasks ---------------------------------------------------------------------------------------

def _tasks(out):
    t = pq.read_table(os.path.join(out, "meta", "tasks.parquet")).to_pydict()
    names = dict(zip(t["task_index"], t["task"], strict=True))
    rows = pq.read_table(os.path.join(out, "data", "chunk-000", "file-000.parquet"), columns=["task_index"])
    return [names[i] for i in rows.column("task_index").to_pylist()]


@pytest.mark.parametrize("text", ["pick up the café cup", "把杯子放在盘子上"])
def test_task_text_survives(tmp_path, text):
    src = _write_images(tmp_path / "d", cells=_jpeg_cells(), n_episodes=1)
    (tmp_path / "d" / "meta" / "episodes.jsonl").write_bytes(
        (json.dumps({"episode_index": 0, "length": 40, "tasks": [text]}, ensure_ascii=False) + "\n").encode())
    ex.export_lerobot_v3(load(src), str(tmp_path / "out"))
    assert set(_tasks(tmp_path / "out")) == {text}


def test_a_task_that_changes_inside_the_episode_survives(tmp_path):
    import pyarrow as pa

    src = _write_images(tmp_path / "d", cells=_jpeg_cells(), n_episodes=1)
    p = tmp_path / "d" / "data" / "chunk-000" / "episode_000000.parquet"
    t = pq.read_table(p)
    pq.write_table(t.append_column("task_index", pa.array([1] * 25 + [0] * 15)), p)
    (tmp_path / "d" / "meta" / "tasks.jsonl").write_text(
        '{"task_index": 0, "task": "close the lid"}\n{"task_index": 1, "task": "pick the cup"}\n')
    first = ex.export_lerobot_v3(load(src), str(tmp_path / "out"))
    assert first["total_episodes"] == 1
    want = ["pick the cup"] * 25 + ["close the lid"] * 15
    assert _tasks(tmp_path / "out") == want
    ex.export_lerobot_v3(load(str(tmp_path / "out")), str(tmp_path / "again"))      # and out of a v3 dataset
    assert _tasks(tmp_path / "again") == want


def test_libero_instruction_becomes_the_task(tmp_path):
    n = 60
    s = np.cumsum(np.random.default_rng(0).normal(0, 0.02, (n, 2)), axis=0)
    with h5py.File(tmp_path / "libero.hdf5", "w") as f:
        g = f.create_group("data/demo_0")
        g["actions"], g["obs/joint_states"] = s, s
        f["data"].attrs["problem_info"] = json.dumps({"language_instruction": "put the bowl on the plate"})
    src = str(tmp_path / "libero.hdf5")
    ex.export_lerobot_v3(load(src), str(tmp_path / "out"), source=src)
    assert set(_tasks(tmp_path / "out")) == {"put the bowl on the plate"}


def test_lost_task_text_is_said(tmp_path, capsys):
    ex.export_lerobot_v3(_ds([_arm(0)]), str(tmp_path / "out"))
    assert "names no task" in capsys.readouterr().err


# --- what was left out ---------------------------------------------------------------------------

def test_unreadable_episodes_count_as_dropped(tmp_path, capsys):
    src = _write_images(tmp_path / "d", cells=_jpeg_cells(), n_episodes=3)
    p = tmp_path / "d" / "data" / "chunk-000" / "episode_000001.parquet"
    p.write_bytes(p.read_bytes()[:100])
    assert main(["export", src, "--out", str(tmp_path / "out"), "--no-video"]) == 0
    m = json.loads((tmp_path / "out" / "meta" / "lampic_export.json").read_text())
    assert m["kept_original_episodes"] == [0, 2] and m["dropped_original_episodes"] == [1]
    said = capsys.readouterr().out
    assert "1 dropped" in said and "without camera pictures, because of --no-video" in said


def test_verdicts_of_another_dataset_are_refused(tmp_path, capsys):
    a, b = _one_hdf5(tmp_path / "a" / "0.hdf5", seed=1), _one_hdf5(tmp_path / "b" / "0.hdf5", seed=2)
    main(["audit", a, "--no-video", "--out", str(tmp_path / "ra")])
    q = str(tmp_path / "ra" / "quarantine.json")
    assert main(["export", b, "--out", str(tmp_path / "out"), "--quarantine", q, "--no-video"]) == 2
    assert "another dataset" in capsys.readouterr().err and not (tmp_path / "out").exists()


def test_verdicts_from_before_an_edit_are_refused(tmp_path, capsys):
    a = _write_images(tmp_path / "a", cells=_jpeg_cells())
    main(["audit", a, "--no-video", "--out", str(tmp_path / "ra")])
    q = str(tmp_path / "ra" / "quarantine.json")
    assert main(["export", a, "--out", str(tmp_path / "ok"), "--quarantine", q, "--no-video"]) == 0
    p = tmp_path / "a" / "data" / "chunk-000" / "episode_000001.parquet"
    t = pq.read_table(p)
    x = np.asarray(t.column("action").to_pylist())
    x[7] = np.nan
    pq.write_table(t.set_column(t.schema.get_field_index("action"), "action", [x.tolist()]), p)
    assert main(["export", a, "--out", str(tmp_path / "out"), "--quarantine", q, "--no-video"]) == 2
    assert "changed since" in capsys.readouterr().err


def test_exporting_cameras_that_were_never_checked_is_said(tmp_path, capsys):
    a = _write_images(tmp_path / "a", cells=_jpeg_cells())
    main(["audit", a, "--no-video", "--out", str(tmp_path / "ra")])
    capsys.readouterr()
    assert main(["export", a, "--out", str(tmp_path / "out"), "--quarantine", str(tmp_path / "ra" / "quarantine.json")]) == 0
    assert "did not check" in capsys.readouterr().err


def test_export_passes_its_own_audit(tmp_path):
    eps = []
    for i in range(3):
        e = _arm(i, n=90)
        lv = 90 + 60 * np.sin(np.arange(90) / 9 + i)
        e.videos = [VideoRef(key="cam", kind="frames", frames=_pictures(lv.astype(int), e.t))]
        eps.append(e)
    ex.export_lerobot_v3(_ds(eps), str(tmp_path / "out"))
    res = run_audit(load(str(tmp_path / "out")), workers=1)
    assert not [c for c in _codes(res) if c.startswith("schema.")]



def test_a_camera_of_a_lerobot_dataset_keeps_its_name(tmp_path):
    """LeRobot's own sets have cameras called 'observation.image': a policy trained on them looks for that name."""
    assert ex.camera_names(["observation.image", "observation.images.top"], "lerobot") == {
        "observation.image": "observation.image", "observation.images.top": "observation.images.top"}
    assert ex.camera_names(["wrist"], "mcap") == {"wrist": "observation.images.wrist"}
    assert ex.camera_names(["../x"], "lerobot")["../x"].count("/") == 0


def test_a_file_that_is_open_elsewhere_is_said_and_the_old_export_stays(tmp_path, monkeypatch):
    """Windows refuses to move a folder while another program has a file in it open."""
    out = tmp_path / "out"
    out.mkdir()
    (out / "old.txt").write_text("old")
    (tmp_path / "new").mkdir()

    def refuse(src, dst):
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr(ex.os, "rename", refuse)
    with pytest.raises(PermissionError, match="(?s)Access is denied.*open.*[Cc]lose it.*old export is unchanged"):
        ex._swap_in(str(tmp_path / "new"), str(out))
    assert (out / "old.txt").read_text() == "old"
