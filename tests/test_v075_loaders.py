"""Recordings with a part missing (MCAP topics, RLDS shards, Zarr chunks, cut videos), and folders that Windows
won't let go of."""

import io
import json
import os
import shutil
import struct
import sys
from fractions import Fraction

import numpy as np
import pyarrow as pa
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_v073_loaders import _found, _js, _mcap, _rlds, _rlds_ep, _walk, _zarr  # noqa: E402

import lampic.export as ex  # noqa: E402
from lampic.engine import run_audit  # noqa: E402
from lampic.live.hooks import watch_folder  # noqa: E402
from lampic.live.supervisor import LiveSupervisor  # noqa: E402
from lampic.loaders import load  # noqa: E402
from lampic.loaders.lerobot import _to_matrix  # noqa: E402

T = np.arange(400) / 50          # 8 s


def _take(tmp_path, topics):
    ds = load(_mcap(tmp_path / "a.mcap", topics))
    return ds, ds.episodes[0]


# --- MCAP ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("first, severity", [(5, "info"), (150, "warn"), (300, "error")])
def test_a_take_that_is_mostly_without_commands_is_held(tmp_path, first, severity):
    s = _walk(400)
    ds, ep = _take(tmp_path, {"/joint_states": (T, _js(s)), "/command": (T[first:], _js(s[first:]))})
    (f,) = _found(ds, "schema.rows_before_command")
    assert f.severity == severity and ep.length == 400 - first
    assert (0 in run_audit(ds, video=False).quarantined) == (severity == "error")


@pytest.mark.parametrize("last, severity", [(380, None), (300, "warn"), (100, "error")])
def test_commands_that_stop_while_the_robot_moves_on_are_named(tmp_path, last, severity):
    s = _walk(400)
    ds, _ = _take(tmp_path, {"/joint_states": (T, _js(s)), "/command": (T[:last], _js(s[:last]))})
    assert [f.severity for f in _found(ds, "schema.topic_stops_early")] == ([severity] if severity else [])


def test_commands_that_stop_when_the_robot_is_done_are_fine(tmp_path):
    s = _walk(400)
    s[200:] = s[200]
    ds, _ = _take(tmp_path, {"/joint_states": (T, _js(s)), "/command": (T[:210], _js(s[:210]))})
    assert not _found(ds, "schema.topic_stops_early")


def test_a_topic_that_only_sends_changes_is_fine(tmp_path):
    s, g = _walk(400), np.arange(24.)[:, None] % 2
    at = np.sort(np.random.default_rng(0).choice(250, 24, replace=False))
    at[12:] += 100                                    # it paused for 2 s before, too
    ds, _ = _take(tmp_path, {"/joint_states": (T, _js(s)), "/command": (T[at], _js(g, ("grip",)))})
    assert not _found(ds, "schema.topic_stops_early")


@pytest.mark.parametrize("dead", ["left", "right"])
def test_an_arm_that_stops_reporting_half_way_is_named(tmp_path, dead):
    arm = {side: _walk(400, seed=i) for i, side in enumerate(("left", "right"))}
    ds, ep = _take(tmp_path, {
        **{f"/{side}/joint_states": (T[:200 if side == dead else 400], _js(x[:200 if side == dead else 400]))
           for side, x in arm.items()},
        **{f"/{side}/command": (T, _js(x)) for side, x in arm.items()}})
    (f,) = _found(ds, "schema.topic_stops_early")
    assert f"/{dead}/joint_states" in f.message
    assert ep.length == 400                           # what the other arm did is not thrown away
    other = slice(2, 4) if dead == "left" else slice(0, 2)
    np.testing.assert_allclose(ep.state[:, other], arm["right" if dead == "left" else "left"])


def test_two_arms_named_with_one_letter_keep_their_names_apart(tmp_path):
    s, names = _walk(400), ("shoulder_pan", "elbow_lift")
    _, ep = _take(tmp_path, {f"/arm_{a}/{what}": (T, _js(s, names)) for a in "lr" for what in ("joint_states", "command")})
    got = ep.names["observation.state"]
    assert len(set(got)) == 4 and got == ep.names["action"]


# --- RLDS ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("shard, keep, gone", [(1, 0, [4, 5, 6, 7]), (1, 2, [6, 7]), (2, 1, [9, 10, 11])])
def test_episodes_that_an_rlds_shard_lacks_are_named(tmp_path, shard, keep, gone):
    d = _rlds(tmp_path, [_rlds_ep(i) for i in range(12)])
    _keep_records(d / f"toy-train.tfrecord-0000{shard}-of-00003", keep)
    ds = load(str(d), fps=30)
    assert sorted(e.index for e in ds.episodes) == sorted(set(range(12)) - set(gone))
    assert [f.episode for f in _found(ds, "schema.unreadable_episode")] == gone
    assert not _found(load(str(d), fps=30, max_episodes=2), "schema.unreadable_episode")


def test_episodes_that_the_only_rlds_shard_lacks_are_named(tmp_path):
    d = _rlds(tmp_path, [_rlds_ep(i) for i in range(4)])
    _keep_records(d / "toy-train.tfrecord-00000-of-00001", 3)
    assert [f.episode for f in _found(load(str(d), fps=30), "schema.unreadable_episode")] == [3]


def _keep_records(path, n):
    b, i = path.read_bytes(), 0
    for _ in range(n):
        i += 12 + struct.unpack("<Q", b[i:i + 8])[0] + 4
    path.write_bytes(b[:i])


# --- Zarr ----------------------------------------------------------------------------------------

def _add_array(root, key, x, chunk=50):
    """As zarr writes it: a chunk with only the fill value is left out."""
    d = root / key
    d.mkdir(parents=True)
    (d / ".zarray").write_text(json.dumps({"zarr_format": 2, "shape": x.shape, "chunks": [chunk, x.shape[1]],
                                           "dtype": x.dtype.str, "compressor": None, "filters": None, "fill_value": 0,
                                           "order": "C"}))
    for i in range(0, len(x), chunk):
        if x[i:i + chunk].any():
            (d / f"{i // chunk}.0").write_bytes(x[i:i + chunk].tobytes())


def test_zarr_chunks_that_were_never_written_are_not_missing(tmp_path):
    root = _zarr(tmp_path, [100, 200, 300])
    reward = np.zeros((300, 1), "<f4")
    reward[[99, 199, 299]] = 1
    _add_array(root, "data/reward", reward)
    _add_array(root, "data/success", np.zeros((300, 1), "<f4"))
    ds = load(str(root), fps=30)
    assert not _found(ds, "schema.missing_file")
    np.testing.assert_array_equal(ds.episodes[1].signals["observation.reward"][:, 0], reward[100:200, 0])


def test_a_missing_zarr_chunk_of_commands_that_can_be_zero_is_a_warning(tmp_path):
    root = _zarr(tmp_path, [100, 200, 300])
    shutil.rmtree(root / "data" / "action")
    action = _walk(300).astype("<f4")
    action[95:160] = 0                                # the operator waits, so chunk 2 (rows 100 to 149) is not written
    _add_array(root, "data/action", action)
    (f,) = _found(load(str(root), fps=30), "schema.missing_file")
    assert f.episode == 1 and f.severity == "warn"


def test_a_zarr_array_of_commands_without_any_chunk_is_an_error(tmp_path):
    root = _zarr(tmp_path, [100, 200, 300])
    for p in (root / "data" / "action").glob("[0-9]*"):
        p.unlink()
    assert {f.severity for f in _found(load(str(root), fps=30), "schema.missing_file")} == {"error"}


# --- videos --------------------------------------------------------------------------------------

@pytest.mark.parametrize("ending, codec", [("matroska", "libx264"), ("webm", "libvpx-vp9")])
def test_a_matroska_video_that_was_cut_off_is_an_error(tmp_path, ending, codec):
    from lampic.video_decode import decode_mp4

    av = pytest.importorskip("av")
    buf, rng = io.BytesIO(), np.random.default_rng(0)
    with av.open(buf, "w", format=ending) as c:
        s = c.add_stream(codec, rate=30)
        s.codec_context.width, s.codec_context.height, s.codec_context.pix_fmt = 64, 48, "yuv420p"
        for k in range(180):
            f = av.VideoFrame.from_ndarray(rng.integers(0, 255, (48, 64, 3), dtype=np.uint8), format="rgb24")
            f.pts, f.time_base = k, Fraction(1, 30)
            c.mux(s.encode(f))
        c.mux(s.encode())
    whole = buf.getvalue()
    (tmp_path / "whole.mkv").write_bytes(whole)
    (tmp_path / "cut.mkv").write_bytes(whole[:len(whole) // 2])
    got = decode_mp4(str(tmp_path / "whole.mkv"), 0.0, None, 30.0)
    assert len(got.t) == 180 and not got.errors
    got = decode_mp4(str(tmp_path / "cut.mkv"), 0.0, None, 30.0)
    assert 0 < len(got.t) < 120 and "cut off" in got.errors[0]


# --- files that are held open --------------------------------------------------------------------

def test_an_export_waits_for_a_program_that_holds_a_file_for_a_moment(tmp_path, monkeypatch):
    real, calls = os.rename, []

    def rename(src, dst):
        calls.append(src)
        if len(calls) in (1, 3, 4):                   # the first try of the first move, two tries of the second
            raise PermissionError(13, "Access is denied")
        real(src, dst)

    for name in ("out", "new"):
        (tmp_path / name).mkdir()
        (tmp_path / name / name).touch()
    monkeypatch.setattr(ex.os, "rename", rename)
    ex._swap_in(str(tmp_path / "new"), str(tmp_path / "out"))
    assert len(calls) == 5 and os.listdir(tmp_path) == ["out"] and os.listdir(tmp_path / "out") == ["new"]


def test_an_export_that_cannot_be_moved_into_place_says_why(tmp_path, monkeypatch):
    real = os.rename

    def rename(src, dst):
        if src.endswith("new"):
            raise PermissionError(13, "Access is denied")
        real(src, dst)

    for name in ("out", "new"):
        (tmp_path / name).mkdir()
        (tmp_path / name / name).touch()
    monkeypatch.setattr(ex.os, "rename", rename)
    monkeypatch.setattr(ex._move, "__defaults__", (0.1,))
    with pytest.raises(PermissionError, match="Another program may have a file in it open.*The old export is unchanged"):
        ex._swap_in(str(tmp_path / "new"), str(tmp_path / "out"))
    assert os.listdir(tmp_path / "out") == ["out"]


def test_watch_lets_go_of_the_video_of_a_take_it_has_judged(tmp_path):
    from test_watch import _SimulatedLeRobotRecorder

    from lampic import video_decode

    _SimulatedLeRobotRecorder(str(tmp_path)).save_episode(n_frames=60)
    opened, held = [], []
    real = video_decode._open

    def spy(path):
        opened.append(path)
        return real(path)

    with pytest.MonkeyPatch.context() as m:
        m.setattr(video_decode, "_open", spy)
        watch_folder(str(tmp_path), LiveSupervisor(source=str(tmp_path), video=True), poll_s=0.01, settle_s=0.05,
                     max_episodes=1, idle_timeout_s=10.0, on_result=lambda *_: held.append(len(video_decode._containers)))
    assert opened and held == [0]


@pytest.mark.parametrize("kind", ["lists", "fixed size", "mixed"])
@pytest.mark.parametrize("shape", [(5, 3), (3, 1, 1), (4,), (1, 4), (2, 3, 2)])
def test_a_column_of_tables_is_read_however_it_is_stored(kind, shape):
    want = np.arange(7 * np.prod(shape), dtype=np.float32).reshape(7, *shape)
    t = pa.float32()
    for level, size in enumerate(reversed(shape)):
        t = pa.list_(t, size if kind == "fixed size" or (kind == "mixed" and level % 2) else -1)
    col = pa.array(want.tolist(), type=t)
    assert (_to_matrix(col) == want.reshape(7, -1)).all()
    assert (_to_matrix(pa.chunked_array([col[:3], col[3:]])) == want.reshape(7, -1)).all()
    assert (_to_matrix(col[2:5]) == want[2:5].reshape(3, -1)).all()


@pytest.mark.parametrize("rows", [
    [[[1, 2], [3, 4]], [[1, 2, 3], [4]]],        # as many numbers, in another shape
    [[[1, 2], [3, 4]], [[1, 2]]],
    [[[1, 2], [3, 4]], None],
    [[[1, 2], [3, 4]], [[1, 2], None]],
])
def test_a_column_whose_rows_differ_in_shape_is_not_guessed(rows):
    with pytest.raises((TypeError, ValueError)):
        _to_matrix(pa.array(rows, type=pa.list_(pa.list_(pa.float32()))))


@pytest.mark.parametrize("shape", [[-1], [None]])
def test_a_column_that_declares_no_size_has_no_wrong_size(tmp_path, shape):
    from test_v073 import _write_images

    _write_images(tmp_path / "d", t=np.arange(40, dtype=np.float32) / 10)
    p = tmp_path / "d" / "meta" / "info.json"
    info = json.loads(p.read_text())
    info["features"]["observation.state"]["shape"] = shape
    p.write_text(json.dumps(info))
    ds = load(str(tmp_path / "d"))
    assert ds.episodes and not [f for e in ds.episodes for f in e.load_findings if f.code == "schema.shape_mismatch"]
