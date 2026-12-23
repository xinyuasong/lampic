"""0.7.3: damaged, cut or unusual recordings are named, and never cost the report on the healthy ones."""

import json
import os
import struct
import sys

import cv2
import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from mcap.writer import Writer

sys.path.insert(0, os.path.dirname(__file__))
from test_v073 import _codes, _jpeg_cells, _write_images  # noqa: E402

from lampic.engine import run_audit  # noqa: E402
from lampic.loaders import load  # noqa: E402


def _walk(n, d=2, seed=0):
    return np.cumsum(np.random.default_rng(seed).normal(0, 0.02, (n, d)), axis=0)


def _found(ds, code, episode=None):
    fs = [f for f in [*ds.load_findings, *(f for e in ds.episodes for f in e.load_findings)] if f.code == code]
    return [f for f in fs if episode is None or f.episode == episode]


# --- LeRobot -------------------------------------------------------------------------------------

def test_a_cut_stats_file_does_not_lose_the_report(tmp_path):
    src = _write_images(tmp_path / "d", cells=_jpeg_cells())
    (tmp_path / "d" / "meta" / "stats.json").write_text('{"action": {"mean": [0.1, ')
    ds = load(src)
    assert len(ds.episodes) == 2
    (f,) = _found(ds, "schema.damaged_metadata")
    assert f.severity == "error" and "stats.json" in f.message


def test_a_cut_episode_list_does_not_lose_the_report(tmp_path):
    src = _write_images(tmp_path / "d", cells=_jpeg_cells(), n_episodes=3)
    p = tmp_path / "d" / "meta" / "episodes.jsonl"
    p.write_text(p.read_text()[:-20])
    ds = load(src)
    assert [e.index for e in ds.episodes] == [0, 1]
    assert "line 3" in _found(ds, "schema.damaged_metadata")[0].message
    assert "episodes 2" in _found(ds, "schema.orphan_data_files")[0].message


def test_cut_info_json_is_named(tmp_path):
    src = _write_images(tmp_path / "d", cells=_jpeg_cells())
    p = tmp_path / "d" / "meta" / "info.json"
    p.write_text(p.read_text()[:60])
    with pytest.raises(ValueError, match="info.json is damaged"):
        load(src)


def test_recordings_that_the_metadata_leaves_out_are_named(tmp_path):
    src = _write_images(tmp_path / "d", cells=_jpeg_cells(), n_episodes=4)
    p = tmp_path / "d" / "meta" / "episodes.jsonl"
    p.write_text("".join(p.read_text().splitlines(True)[:3]))
    (f,) = _found(load(src), "schema.orphan_data_files")
    assert f.severity == "warn" and "episodes 3" in f.message


def test_pictures_stored_as_plain_bytes_are_read(tmp_path):
    src = _write_images(tmp_path / "d", cells=_jpeg_cells(), n_episodes=1)
    p = tmp_path / "d" / "data" / "chunk-000" / "episode_000000.parquet"
    t = pq.read_table(p)
    raw = pa.array([c["bytes"] for c in _jpeg_cells()], type=pa.binary())
    pq.write_table(t.set_column(t.schema.get_field_index("observation.images.top"), "observation.images.top", raw), p)
    ds = load(src)
    assert not _found(ds, "schema.no_pictures") and len(ds.episodes[0].videos[0].frames) == 40


@pytest.mark.parametrize("fps", [True, None, "fast", 0])
def test_a_frame_rate_that_is_no_number_is_an_error(tmp_path, fps):
    ds = load(_write_images(tmp_path / "d", cells=_jpeg_cells(), fps=fps))
    assert ds.fps == 10 and _found(ds, "schema.bad_fps")


def _v3(tmp_path, n=3):
    from lampic.export import export_lerobot_v3
    export_lerobot_v3(load(_write_images(tmp_path / "v2", cells=_jpeg_cells(), n_episodes=n)), str(tmp_path / "v3"))
    return tmp_path / "v3"


def _edit_episodes(root, edit):
    p = root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    rows = pq.read_table(p).to_pylist()
    edit(rows)
    pq.write_table(pa.Table.from_pylist(rows), p)


def test_v3_episode_without_a_video_end_still_loads(tmp_path):
    root = _v3(tmp_path)
    _edit_episodes(root, lambda rows: rows[1].update({"videos/observation.images.top/to_timestamp": None}))
    ds = load(str(root))
    assert [e.index for e in ds.episodes] == [0, 1, 2]
    ref = ds.episodes[1].videos[0]
    assert ref.to_ts == pytest.approx(ref.from_ts + 4.0)


def test_v3_metadata_row_without_a_number_is_named(tmp_path):
    root = _v3(tmp_path)
    _edit_episodes(root, lambda rows: rows[2].update(episode_index=None))
    ds = load(str(root))
    assert [e.index for e in ds.episodes] == [0, 1] and _found(ds, "schema.damaged_metadata")


def test_v3_rows_of_an_episode_may_be_scattered(tmp_path):
    root = _v3(tmp_path)
    p = root / "data" / "chunk-000" / "file-000.parquet"
    t = pq.read_table(p)
    want = load(str(root)).episodes[1].state
    order = np.argsort(t.column("frame_index").to_numpy(), kind="stable")      # episodes interleaved
    pq.write_table(t.take(order), p)
    np.testing.assert_array_equal(load(str(root)).episodes[1].state, want)


# --- HDF5 ----------------------------------------------------------------------------------------

def _hdf5(path, n=100, clock=None, seed=0, action=True, **attrs):
    s = _walk(n, seed=seed)
    with h5py.File(path, "w") as f:
        f["observations/qpos"] = s
        if action:
            f["action"] = s + 0.001
        for k, v in (clock or {}).items():
            f[k] = v
        f.attrs.update(attrs)
    return str(path)


def test_an_empty_clock_does_not_hide_a_good_one(tmp_path):
    good = np.arange(100) / 50.0
    good[60:] += 2.0
    p = _hdf5(tmp_path / "a.hdf5", clock={"timestamps": np.full(100, np.nan), "observations/timestamps": good})
    ep = load(p).episodes[0]
    assert ep.fps == pytest.approx(50) and np.diff(ep.t).max() == pytest.approx(2.02)


@pytest.mark.parametrize("unit", [1e3, 1e6, 1e9])
@pytest.mark.parametrize("start", [0, 1_760_000_000])
def test_a_1_khz_clock_is_not_read_as_1_hz(tmp_path, unit, start):
    t = start * int(unit) + (np.arange(100) * unit / 1000).astype(np.int64)
    assert load(_hdf5(tmp_path / "a.hdf5", clock={"timestamps": t}, fps=1000)).fps == pytest.approx(1000)
    if start or unit > 1e3:      # without help from the file, 0, 1, 2, ... is a row number
        assert load(_hdf5(tmp_path / "b.hdf5", clock={"timestamps": t})).fps == pytest.approx(1000)


def test_a_row_number_is_not_a_clock(tmp_path):
    assert load(_hdf5(tmp_path / "a.hdf5", clock={"timestamps": np.arange(100)}, fps=25)).fps == 25


@pytest.mark.parametrize("fps", [0, 1e9, 1e-6])
def test_an_impossible_rate_in_the_file_is_not_used(tmp_path, fps):
    assert load(_hdf5(tmp_path / "a.hdf5", fps=fps)).fps == 30


def test_an_unreadable_file_is_reported_under_its_own_number(tmp_path):
    for i in range(3):
        _hdf5(tmp_path / f"episode_{i}.hdf5", seed=i)
    (tmp_path / "episode_1.hdf5").write_bytes(b"\x89HDF broken")
    (tmp_path / ".lampic_episode_map.json").write_text(json.dumps({f"episode_{i}.hdf5": 10 + i for i in range(3)}))
    ds = load(str(tmp_path))
    assert [e.index for e in ds.episodes] == [10, 12]
    assert [f.episode for f in _found(ds, "schema.unreadable_episode")] == [11]
    assert not _found(load(str(tmp_path), episodes=[10]), "schema.unreadable_episode")


def test_files_that_the_episode_list_does_not_name_get_their_own_number(tmp_path):
    for i in range(4):
        _hdf5(tmp_path / f"episode_{i}.hdf5", seed=i)
    (tmp_path / ".lampic_episode_map.json").write_text(json.dumps({"episode_2.hdf5": 0, "episode_3.hdf5": 1}))
    ds = load(str(tmp_path))
    assert len({e.index for e in ds.episodes}) == 4


def test_the_length_table_of_aloha_pictures_cannot_cut_them(tmp_path):
    """ALOHA writes compress_len in the order the cameras were recorded, HDF5 lists them by name."""
    small = cv2.imencode(".jpg", np.full((48, 64, 3), 90, np.uint8))[1]
    noise = np.random.default_rng(0).integers(0, 255, (48, 64, 3), np.uint8)
    big = cv2.imencode(".jpg", noise)[1]
    with h5py.File(tmp_path / "a.hdf5", "w") as f:
        f["observations/qpos"], f["action"] = _walk(60), _walk(60)
        for name, jpg in (("b_top", small), ("a_wrist", big)):
            rows = np.zeros((60, len(big)), np.uint8)
            rows[:, :len(jpg)] = jpg
            f[f"observations/images/{name}"] = rows
        f["compress_len"] = np.array([[len(small)] * 60, [len(big)] * 60])
    from lampic.export import _pictures
    ref = next(v for v in load(str(tmp_path / "a.hdf5")).episodes[0].videos if "a_wrist" in v.key)
    want = cv2.cvtColor(cv2.imdecode(big, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    assert np.array_equal(next(_pictures(ref, 30.0))[1], want)


def test_one_episode_without_commands_is_an_error(tmp_path):
    for i in range(5):
        _hdf5(tmp_path / f"episode_{i}.hdf5", seed=i, action=i != 3)
    res = run_audit(load(str(tmp_path)), workers=1)
    assert [(f.episode, f.severity) for f in res.findings if f.code == "schema.missing_signal"] == [(3, "error")]
    assert not [c for c in _codes(res) if c.endswith("check_failed")]


# --- MCAP ----------------------------------------------------------------------------------------

T0 = 1_760_000_000 * 10**9


def _mcap(path, topics, images=()):
    """TOPICS: {topic: (times in s, message per time)}. IMAGES: [(topic, schema, times, messages)]."""
    msgs = [(t, topic, "sensor_msgs/msg/JointState" if isinstance(m, dict) and "name" in m else "x", m)
            for topic, (ts, ms) in topics.items() for t, m in zip(ts, ms, strict=True)]
    msgs += [(t, topic, schema, m) for topic, schema, ts, ms in images for t, m in zip(ts, ms, strict=True)]
    with open(path, "wb") as f:
        w = Writer(f)
        w.start()
        ch = {}
        for t, topic, schema, m in sorted(msgs, key=lambda x: x[0]):
            if topic not in ch:
                ch[topic] = w.register_channel(topic, "json", w.register_schema(schema, "jsonschema", b"{}"))
            ns = T0 + int(t * 1e9)
            w.add_message(ch[topic], ns, json.dumps(m).encode(), ns)
        w.finish()
    return str(path)


def _js(x, names=("j1", "j2")):
    return [{"name": list(names), "position": r.tolist()} for r in x]


def _raw(enc, h=24, w=32, step=None, value=120, ch=3, dtype=np.uint8):
    import base64
    row = np.full((h, w * ch), value, dtype).tobytes()
    pad = (step or len(row) // h) - len(row) // h
    data = b"".join(row[i * len(row) // h:(i + 1) * len(row) // h] + b"\xff" * pad for i in range(h))
    return {"encoding": enc, "height": h, "width": w, "step": step or len(row) // h, "data": base64.b64encode(data).decode()}


def test_a_command_that_starts_late_does_not_condemn_the_recording(tmp_path):
    t = np.arange(100) / 50
    s = _walk(100)
    p = _mcap(tmp_path / "a.mcap", {"/joint_states": (t, _js(s)), "/command": (t[3:] + 0.002, _js(s[3:]))})
    ep = load(p).episodes[0]
    assert np.isfinite(ep.action).all() and ep.length == 96 and ep.t[0] == 0
    np.testing.assert_allclose(ep.state, s[4:])
    assert [f.severity for f in ep.load_findings if f.code == "schema.rows_before_command"] == ["info"]


def test_a_command_that_starts_seconds_late_is_a_warning(tmp_path):
    t = np.arange(200) / 50
    s = _walk(200)
    p = _mcap(tmp_path / "a.mcap", {"/joint_states": (t, _js(s)), "/command": (t[100:], _js(s[100:]))})
    assert [f.severity for f in load(p).episodes[0].load_findings if f.code == "schema.rows_before_command"] == ["warn"]


@pytest.mark.parametrize("a, b", [("/left/{}", "/right/{}"), ("/arm_1/{}", "/arm_2/{}"), ("/{}_l", "/{}_r")])
def test_both_arms_are_read(tmp_path, a, b):
    t = np.arange(100) / 50
    left, right = _walk(100, seed=1), _walk(100, seed=2)
    p = _mcap(tmp_path / "a.mcap", {
        b.format("joint_states"): (t, _js(right)), a.format("joint_states"): (t, _js(left)),
        a.format("command"): (t, _js(left)), b.format("command"): (t, _js(right))})
    ep = load(p).episodes[0]
    np.testing.assert_allclose(ep.state, np.c_[left, right])
    np.testing.assert_allclose(ep.action, np.c_[left, right])
    assert len(set(ep.names["observation.state"])) == 4 and ep.names["observation.state"] == ep.names["action"]


def test_joint_topics_that_were_not_read_are_named(tmp_path):
    t = np.arange(100) / 50
    p = _mcap(tmp_path / "a.mcap", {"/joint_states": (t, _js(_walk(100))), "/head/pan_tilt": (t, _js(_walk(100)))})
    assert "/head/pan_tilt" in _found(load(p), "schema.topics_not_read")[0].message


def test_a_single_number_in_a_json_topic_is_no_problem(tmp_path):
    t = np.arange(100) / 50
    p = _mcap(tmp_path / "a.mcap", {"/battery": (t[:5], [{"data": 12.5}] * 5), "/mode": (t[:2], [{"data": True}, {"data": "x"}]),
                                    "/joint_states": (t, _js(_walk(100)))})
    assert load(p).episodes[0].state.shape == (100, 2)


def test_more_positions_than_names(tmp_path):
    t = np.arange(100) / 50
    p = _mcap(tmp_path / "a.mcap", {"/joint_states": (t, _js(_walk(100, d=3)))})
    ep = load(p).episodes[0]
    assert ep.state.shape == (100, 3) and len(ep.names["observation.state"]) == 3
    run_audit(load(p), workers=1)


@pytest.mark.parametrize("enc, ch", [("rgb8", 3), ("bgr8", 3), ("rgba8", 4), ("bgra8", 4), ("mono8", 1), ("yuv422_yuy2", 2)])
def test_raw_pictures_with_padded_rows(tmp_path, enc, ch):
    t = np.arange(60) / 30
    msg = _raw(enc, ch=ch, step=32 * ch + 32, value=128)
    p = _mcap(tmp_path / "a.mcap", {"/joint_states": (t, _js(_walk(60)))}, [("/cam", "sensor_msgs/msg/Image", t, [msg] * 60)])
    (ref,) = load(p).episodes[0].videos
    img = cv2.imdecode(np.frombuffer(ref.frames[0][1], np.uint8), cv2.IMREAD_COLOR)
    assert img.shape == (24, 32, 3) and np.abs(img.astype(int) - 128).max() <= 3


def test_a_camera_that_cannot_be_read_is_named(tmp_path):
    t = np.arange(60) / 30
    p = _mcap(tmp_path / "a.mcap", {"/joint_states": (t, _js(_walk(60)))},
              [("/cam", "sensor_msgs/msg/Image", t, [_raw("bayer_rggb8", ch=1)] * 60),
               ("/depth", "sensor_msgs/msg/Image", t, [_raw("16UC1", ch=1, dtype=np.uint16)] * 60)])
    fs = _found(load(p), "video.not_checked")
    assert {(f.camera, f.severity) for f in fs} == {("/cam", "warn"), ("/depth", "info")}


@pytest.mark.parametrize("keep, sev", [(slice(0, 60), "error"), (slice(60, 120), "error"), (slice(0, 118), None)])
def test_a_camera_that_covers_part_of_the_recording(tmp_path, keep, sev):
    t = np.arange(120) / 30
    p = _mcap(tmp_path / "a.mcap", {"/joint_states": (t, _js(_walk(120)))},
              [("/cam", "sensor_msgs/msg/Image", t[keep], [_raw("rgb8")] * len(t[keep]))])
    fs = _found(load(p), "video.missing_frames")
    assert [f.severity for f in fs] == ([sev] if sev else [])


def test_without_video_no_picture_is_held(tmp_path):
    t = np.arange(60) / 30
    p = _mcap(tmp_path / "a.mcap", {"/joint_states": (t, _js(_walk(60)))},
              [("/cam", "sensor_msgs/msg/Image", t, [_raw("rgb8")] * 60)])
    assert not load(p, video=False).episodes[0].videos


# --- RLDS ----------------------------------------------------------------------------------------

def _pb(fn, data):
    def varint(v):
        out = b""
        while v > 0x7F:
            out, v = out + bytes([v & 0x7F | 0x80]), v >> 7
        return out + bytes([v])
    return varint(fn << 3 | 2) + varint(len(data)) + data


def _example(features):
    entries = b""
    for k, v in features.items():
        text = isinstance(v, list)
        feat = _pb(1, b"".join(_pb(1, x) for x in v)) if text else _pb(2, _pb(1, np.asarray(v, "<f4").tobytes()))
        entries += _pb(1, _pb(1, k.encode()) + _pb(2, feat))
    return _pb(1, entries)


def _rlds(root, episodes, per_shard=4, lengths=True):
    d = root / "toy" / "1.0.0"
    d.mkdir(parents=True)
    tensor = {"tensor": {"dtype": "float32", "shape": {"dimensions": ["2"]}}}
    feats = {"action": tensor, "observation": {"featuresDict": {"features": {
        "state": tensor, "image": {"image": {"shape": {"dimensions": ["32", "32", "3"]}}}}}},
        "is_first": {"tensor": {"dtype": "float32", "shape": {}}}, "language_instruction": {"tensor": {"dtype": "string", "shape": {}}}}
    (d / "features.json").write_text(json.dumps({"featuresDict": {"features": {
        "steps": {"sequence": {"feature": {"featuresDict": {"features": feats}}}}}}}))
    shards = [episodes[i:i + per_shard] for i in range(0, len(episodes), per_shard)]
    if lengths:
        (d / "dataset_info.json").write_text(json.dumps(
            {"splits": [{"name": "train", "shardLengths": [str(len(s)) for s in shards]}]}))
    for i, s in enumerate(shards):
        with open(d / f"toy-train.tfrecord-{i:05d}-of-{len(shards):05d}", "wb") as f:
            for ex in s:
                b = _example(ex)
                f.write(struct.pack("<Q", len(b)) + b"0000" + b + b"0000")
    return d


def _rlds_ep(i, n=60, n_action=None, n_img=None):
    s = _walk(n, seed=i)
    img = cv2.imencode(".jpg", np.full((32, 32, 3), 90, np.uint8))[1].tobytes()
    return {"steps/is_first": np.zeros(n), "steps/action": (s + .001)[:n_action].ravel(), "steps/observation/state": s.ravel(),
            "steps/observation/image": [img] * (n if n_img is None else n_img),
            "steps/language_instruction": ["pick the café cup".encode()] * n}


def test_rlds_task_text(tmp_path):
    ep = load(str(_rlds(tmp_path, [_rlds_ep(0)]))).episodes[0]
    assert ep.tasks == ["pick the café cup"] and ep.task_row is None


def test_rlds_list_of_the_wrong_length_is_an_error(tmp_path):
    ds = load(str(_rlds(tmp_path, [_rlds_ep(0), _rlds_ep(1, n_action=59), _rlds_ep(2, n_img=20)])))
    (f,) = _found(ds, "schema.length_mismatch")
    assert f.episode == 1 and f.severity == "error" and "steps/action" in f.message
    res = run_audit(ds, workers=1)
    assert "video.missing_frames" in _codes(res, 2) and "video.missing_frames" not in _codes(res, 0)


@pytest.mark.parametrize("lengths", [True, False])
def test_a_damaged_rlds_shard_keeps_the_other_numbers(tmp_path, lengths):
    eps = [_rlds_ep(i) for i in range(12)]
    d = _rlds(tmp_path, eps, lengths=lengths)
    p = d / "toy-train.tfrecord-00001-of-00003"
    p.write_bytes(p.read_bytes()[:-3000])      # its last record is cut
    ds = load(str(d))
    assert [e.index for e in ds.episodes] == [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11]
    np.testing.assert_allclose(ds.episodes[-1].state, _walk(60, seed=11), atol=1e-6)
    assert [f.episode for f in _found(ds, "schema.unreadable_episode")] == [7]


def test_a_lying_rlds_record_length_costs_nothing(tmp_path):
    d = _rlds(tmp_path, [_rlds_ep(i) for i in range(8)])
    p = d / "toy-train.tfrecord-00000-of-00002"
    p.write_bytes(struct.pack("<Q", 2**62) + p.read_bytes()[8:])
    ds = load(str(d))
    assert [e.index for e in ds.episodes] == [4, 5, 6, 7]
    assert [f.episode for f in _found(ds, "schema.unreadable_episode")] == [0, 1, 2, 3]


def test_one_damaged_rlds_record(tmp_path):
    d = _rlds(tmp_path, [_rlds_ep(i) for i in range(4)])
    p = d / "toy-train.tfrecord-00000-of-00001"
    b = bytearray(p.read_bytes())
    n = struct.unpack("<Q", b[:8])[0]
    b[12 + n + 4 + 12:12 + n + 4 + 40] = b"\xff" * 28
    p.write_bytes(b)
    ds = load(str(d))
    assert [e.index for e in ds.episodes] == [0, 2, 3] and _found(ds, "schema.unreadable_episode", 1)


def test_a_missing_rlds_shard_is_named(tmp_path):
    d = _rlds(tmp_path, [_rlds_ep(i) for i in range(12)])
    (d / "toy-train.tfrecord-00001-of-00003").unlink()
    ds = load(str(d))
    assert [e.index for e in ds.episodes] == [0, 1, 2, 3, 8, 9, 10, 11]
    assert _found(ds, "schema.missing_file")[0].severity == "warn"
    assert not _found(load(str(d), max_episodes=2), "schema.missing_file")      # a partial download


# --- Zarr ----------------------------------------------------------------------------------------

def _zarr(root, ends, rows=None, chunk=50, name="toy.zarr"):
    pytest.importorskip("numcodecs")
    root = root / name
    rows = rows or max(ends)

    def put(key, x):
        d = root / key
        d.mkdir(parents=True)
        c = [chunk if len(x) >= chunk else len(x), *x.shape[1:]]
        (d / ".zarray").write_text(json.dumps({"zarr_format": 2, "shape": x.shape, "chunks": c, "dtype": x.dtype.str,
                                               "compressor": None, "filters": None, "fill_value": 0, "order": "C"}))
        for i in range(0, len(x), c[0]):
            part = np.zeros(c, x.dtype)
            part[:len(x[i:i + c[0]])] = x[i:i + c[0]]
            (d / ".".join([str(i // c[0])] + ["0"] * (x.ndim - 1))).write_bytes(part.tobytes())

    s = _walk(rows)
    put("data/state", s.astype("<f4"))
    put("data/action", (s + .001).astype("<f4"))
    put("meta/episode_ends", np.array(ends, "<i8"))
    return root


@pytest.mark.skipif(sys.version_info >= (3, 11), reason="Zarr can be read here")
def test_python_310_is_told_that_zarr_needs_a_newer_python(tmp_path):
    for key in ("meta/episode_ends", "data/state"):
        (tmp_path / "toy.zarr" / key).mkdir(parents=True)
        (tmp_path / "toy.zarr" / key / ".zarray").write_text('{"zarr_format": 2}')
    with pytest.raises(ImportError, match=r"needs Python 3\.11 or newer"):
        load(str(tmp_path / "toy.zarr"))


def test_a_lost_zarr_chunk_is_an_error(tmp_path):
    root = _zarr(tmp_path, [100, 200, 300])
    (root / "data" / "action" / "2.0").unlink()
    ds = load(str(root))
    (f,) = _found(ds, "schema.missing_file")
    assert f.episode == 1 and f.severity == "error" and "data/action" in f.message


@pytest.mark.parametrize("ends, good", [([100, 100, 200], [0, 2]), ([100, 50, 200], [0, 2]), ([100, 200, 320], [0, 1])])
def test_a_damaged_zarr_episode_list_costs_one_episode(tmp_path, ends, good):
    ds = load(str(_zarr(tmp_path, ends, rows=200 if ends[2] == 320 else None)))
    assert [e.index for e in ds.episodes] == good
    assert {f.episode for f in ds.load_findings if f.severity == "error"} == {0, 1, 2} - set(good)


def test_a_damaged_zarr_chunk_costs_one_episode(tmp_path):
    root = _zarr(tmp_path, [100, 200, 300])
    (root / "data" / "state" / "3.0").write_bytes(b"xx")
    ds = load(str(root))
    assert [e.index for e in ds.episodes] == [0, 2] and _found(ds, "schema.unreadable_episode", 1)


def test_a_lying_zarr_size_is_refused_before_memory_is_taken(tmp_path):
    root = _zarr(tmp_path, [100, 200])
    p = root / "data" / "state" / ".zarray"
    z = json.loads(p.read_text())
    z["chunks"] = [2**40, 2]
    p.write_text(json.dumps(z))
    ds = load(str(root))
    assert ds.episodes == [] and len(_found(ds, "schema.unreadable_episode")) == 2


def test_other_zarr_stores_in_the_folder_are_named(tmp_path):
    _zarr(tmp_path, [100, 200], name="a.zarr")
    _zarr(tmp_path, [100, 200], name="b.zarr")
    assert "b.zarr" in _found(load(str(tmp_path)), "schema.not_checked")[0].message


# --- WebDataset ----------------------------------------------------------------------------------

def _video(path, n=180, fps=30, **options):
    import av
    with av.open(str(path), "w", options=options) as c:
        s = c.add_stream("libx264", rate=fps)
        s.width, s.height, s.pix_fmt = 64, 48, "yuv420p"
        rng = np.random.default_rng(0)
        base = rng.integers(0, 255, (48, 64, 3), np.uint8)
        for i in range(n):
            c.mux(s.encode(av.VideoFrame.from_ndarray(np.roll(base, i, axis=1), format="rgb24")))
        c.mux(s.encode())
    return path


def _tar(tmp_path, files):
    import io
    import tarfile
    with tarfile.open(tmp_path / "shard-00000.tar", "w") as t:
        for name, data in files.items():
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            t.addfile(ti, io.BytesIO(data))
    return str(tmp_path / "shard-00000.tar")


def test_a_video_cut_in_half_is_an_error(tmp_path):
    whole = _video(tmp_path / "v.mp4", movflags="faststart").read_bytes()
    src = _tar(tmp_path, {"a.mp4": whole, "a.json": b"{}", "b.mp4": whole[:len(whole) // 2], "b.json": b"{}"})
    res = run_audit(load(src), workers=1)
    assert "video.decode_error" in _codes(res, 1) and "video.decode_error" not in _codes(res, 0)


@pytest.mark.parametrize("said", [900, 10**12])
def test_a_matroska_video_is_compared_with_its_description(tmp_path, said):
    v = _video(tmp_path / "v.mkv").read_bytes()
    ds = load(_tar(tmp_path, {"a.mkv": v, "a.json": json.dumps({"num_frames": said}).encode(),
                              "b.mkv": v, "b.json": b'{"num_frames": 180}'}))
    assert [f.episode for f in _found(ds, "video.frame_count")] == [0]
    assert ds.episodes[0].length == pytest.approx(180, abs=2)





def test_a_frame_rate_the_files_do_not_give_is_said_to_be_assumed(tmp_path):
    root = tmp_path / "none"
    root.mkdir()
    for i in range(3):
        _hdf5(root / f"episode_{i}.hdf5", seed=i)
    f = _found(load(str(root)), "schema.fps_unknown")
    assert len(f) == 1 and "30 Hz" in f[0].message and "--fps" in f[0].message
    assert not _found(load(str(root), fps=50), "schema.fps_unknown")
    for name, kw in (("said", {"fps": 50.0}), ("clock", {"clock": {"timestamps": np.arange(100) / 50}})):
        (tmp_path / name).mkdir()
        _hdf5(tmp_path / name / "episode_0.hdf5", **kw)
        assert not _found(load(str(tmp_path / name)), "schema.fps_unknown"), name


@pytest.mark.skipif(os.name != "nt", reason="Windows' long form of a path")
def test_the_long_form_of_a_windows_path_is_read(tmp_path):
    root = _v3(tmp_path)
    ds = load("\\\\?\\" + os.path.abspath(str(root)))
    assert len(ds.episodes) == 3 and all(os.path.isfile(v.path) for e in ds.episodes for v in e.videos)
