"""WebDataset shards: tar files of video + JSON (+ sensor CSV), one sample per recording."""

import io
import json
import os
import subprocess
import sys
import tarfile
from fractions import Fraction

import numpy as np
import pytest

from lampic.engine import run_audit
from lampic.loaders import load, webdataset_loader

av = pytest.importorskip("av")

FPS, W, H = 30, 160, 120
T0 = 351285.0          # sensor clocks count seconds since the phone booted, not since the video began


def _turning(seconds: float, seed: int) -> np.ndarray:
    """Turn rate (rad/s) at 100 Hz of a head that looks around: bursts of turning with pauses."""
    rng = np.random.default_rng(seed)
    n = int(round(seconds * 100))
    knots = rng.normal(0, 0.8, n // 25 + 4) * (rng.random(n // 25 + 4) > 0.35)
    return np.interp(np.arange(n) / 25, np.arange(len(knots)), knots)


def _frames(rate: np.ndarray, seconds: float, late_s: float = 0.0, seed: int = 0) -> list[np.ndarray]:
    """Pictures a head camera would take while turning at RATE: a wide, soft-edged scene slides
    sideways, with the grain a real sensor adds."""
    import cv2

    rng = np.random.default_rng(100 + seed)
    scene = cv2.resize(rng.integers(0, 255, (6, 60, 3), dtype=np.uint8), (60 * 20, H), interpolation=cv2.INTER_CUBIC)
    angle = np.concatenate([[0.0], np.cumsum(rate) / 100])
    out = []
    for i in range(int(round(seconds * FPS))):
        a = np.interp((i / FPS - late_s) * 100, np.arange(len(angle)), angle)
        view = cv2.getRectSubPix(scene, (W, H), (600 + float(np.clip(a * 120, -500, 500)), H / 2))
        out.append(np.clip(view + rng.normal(0, 3, view.shape), 0, 255).astype(np.uint8))
    return out


def _mp4(frames: list[np.ndarray], pts: list[int] | None = None) -> bytes:
    buf = io.BytesIO()
    with av.open(buf, "w", format="mp4") as c:
        s = c.add_stream("libx264", rate=FPS)
        s.codec_context.width, s.codec_context.height, s.codec_context.pix_fmt = W, H, "yuv420p"
        s.codec_context.options = {"crf": "20", "g": "15"}
        for i, fr in enumerate(frames):
            vf = av.VideoFrame.from_ndarray(fr, format="rgb24")
            vf.pts, vf.time_base = (pts[i] if pts else i), Fraction(1, FPS)
            c.mux(s.encode(vf))
        c.mux(s.encode())
    return buf.getvalue()


def _imu(rate: np.ndarray, t: np.ndarray | None = None) -> bytes:
    t = T0 + np.arange(len(rate)) / 100 if t is None else t
    rng = np.random.default_rng(1)
    rows = ["acc_x,acc_y,acc_z,gyro_x,gyro_y,gyro_z,timestamp_mono_s"]
    for r, ts in zip(rate, t, strict=True):
        a, g = rng.normal(0, 0.02, 3), rng.normal(0, 0.01, 3)
        rows.append(f"{a[0]:.6f},{a[1]:.6f},{a[2] - 1:.6f},{g[0]:.6f},{r + g[1]:.6f},{g[2]:.6f},{ts:.6f}")
    return ("\n".join(rows) + "\n").encode()


def _sample(i: int, seconds: float = 6.0, imu: bool = True, late_s: float = 0.0) -> dict[str, bytes]:
    rate = _turning(seconds, i)
    n = int(round(seconds * FPS))
    side = {"video_id": f"rec{i}", "duration_s": seconds, "fps": FPS, "width": W, "height": H, "num_frames": n}
    out = {"mp4": _mp4(_frames(rate, seconds, late_s, i))}
    if imu:
        side["imu"] = {"sync": {"video_t_start_s": T0}}
        out["imu.csv"] = _imu(rate)
        out["frames.csv"] = ("frame_index,timestamp_mono_s\n" + "".join(
            f"{k},{T0 + k / FPS:.6f}\n" for k in range(n + 4))).encode()   # recorders log a few spare frames
    out["json"] = json.dumps(side).encode()
    return out


def _shard(path, samples: dict[str, dict[str, bytes]]) -> str:
    os.makedirs(os.path.dirname(str(path)), exist_ok=True)
    with tarfile.open(path, "w") as t:
        for key, files in samples.items():
            for ext, data in files.items():
                ti = tarfile.TarInfo(f"{key}.{ext}")
                ti.size = len(data)
                t.addfile(ti, io.BytesIO(data))
    return str(path)


def _side(sample: dict[str, bytes], **kw) -> dict[str, bytes]:
    return {**sample, "json": json.dumps({**json.loads(sample["json"]), **kw}).encode()}


def _audit(path, **kw):
    return run_audit(load(str(path)), workers=1, **kw)


def _codes(res, episode=None, sev=("error", "warn")) -> set[str]:
    return {f.code for f in res.findings if f.severity in sev and (episode is None or f.episode == episode)}


@pytest.fixture(scope="module")
def good() -> dict[str, dict[str, bytes]]:
    return {f"rec{i}": _sample(i) for i in range(4)}


# ------------------------------------------------------------------ reading


def test_folder_of_shards_loads_one_episode_per_recording(tmp_path, good):
    keys = list(good)
    _shard(tmp_path / "a/shard-00000.tar", {k: good[k] for k in keys[:3]})
    _shard(tmp_path / "a/shard-00001.tar", {k: good[k] for k in keys[3:]})
    ds = load(str(tmp_path / "a"))
    assert ds.fmt == "webdataset"
    assert [ds.episode_labels[e.index] for e in ds.episodes] == keys
    assert [e.length for e in ds.episodes] == [180] * 4
    assert ds.fps == pytest.approx(30)
    assert [v.key for v in ds.episodes[0].videos] == ["video"]


def test_single_tar_file_loads(tmp_path, good):
    assert len(load(_shard(tmp_path / "s.tar", good)).episodes) == 4


def test_episode_choice_and_limit(tmp_path, good):
    p = _shard(tmp_path / "s.tar", good)
    assert [e.index for e in load(p, episodes=[1, 3]).episodes] == [1, 3]
    ds = load(p, max_episodes=2)
    assert [e.index for e in ds.episodes] == [0, 1]
    assert ds.total_episodes == 4


def test_tar_without_video_is_refused_in_plain_words(tmp_path):
    p = _shard(tmp_path / "s.tar", {"a": {"jpg": b"x", "cls": b"1"}, "b": {"jpg": b"x", "cls": b"2"}})
    with pytest.raises(ValueError, match="no video"):
        load(p)


def test_other_formats_next_to_a_tar_still_win(tmp_path, good):
    import h5py

    _shard(tmp_path / "d/backup.tar", good)
    with h5py.File(tmp_path / "d/episode_0.hdf5", "w") as f:
        f["action"] = np.random.rand(50, 7)
        f["observations/qpos"] = np.random.rand(50, 7)
    assert load(str(tmp_path / "d"), fps=30).fmt == "hdf5"


# ------------------------------------------------------------------ good data stays clean


def test_clean_recordings_raise_nothing(tmp_path, good):
    res = _audit(_shard(tmp_path / "s.tar", good))
    assert _codes(res) == set()
    assert len(res.videos) == 4
    assert all(len(v[0].t) == 180 for v in res.videos.values())


def test_robot_checks_are_reported_as_not_run(tmp_path, good):
    from lampic.report import quarantine

    doc = quarantine.build(_audit(_shard(tmp_path / "s.tar", good)), "s.tar")
    ran = {k for k, c in doc["summary"]["checks"].items() if c["ran"]}
    assert ran == {"schema", "integrity", "video", "lag"}
    assert not {"schema", "integrity", "video", "lag"} & set(doc["not_checked"]["0"])


def test_plain_video_without_sensors_is_clean(tmp_path):
    p = _shard(tmp_path / "s.tar", {f"r{i}": _sample(i, 3.0, imu=False) for i in range(2)})
    assert _codes(_audit(p)) == set()


# ------------------------------------------------------------------ faults in the files


def test_missing_video_and_missing_json(tmp_path, good):
    s = dict(good)
    s["rec1"] = {k: v for k, v in good["rec1"].items() if k != "mp4"}
    s["rec2"] = {k: v for k, v in good["rec2"].items() if k != "json"}
    res = _audit(_shard(tmp_path / "s.tar", s), video=False)
    assert _codes(res, 1) == {"schema.missing_video"}
    assert _codes(res, 2) == {"schema.missing_file"}
    assert res.quarantined == [1]


def test_unreadable_video_and_json(tmp_path, good):
    s = dict(good)
    s["rec0"] = {**good["rec0"], "mp4": good["rec0"]["mp4"][:2000]}
    s["rec3"] = {**good["rec3"], "json": b'{"video_id": "rec3", '}
    res = _audit(_shard(tmp_path / "s.tar", s), video=False)
    assert "video.unreadable" in _codes(res, 0, ("error",))
    assert "schema.bad_json" in _codes(res, 3, ("error",))


def test_shard_cut_off_mid_file(tmp_path, good):
    p = _shard(tmp_path / "s.tar", good)
    size = os.path.getsize(p)
    with open(p, "r+b") as f:
        f.truncate(size - 60_000)
    res = _audit(p, video=False)
    assert "schema.shard_cut_off" in _codes(res, None, ("error",))
    assert {0, 1, 2} <= {e.index for e in res.dataset.episodes} - set(res.quarantined)


def test_same_recording_twice(tmp_path, good):
    res = _audit(_shard(tmp_path / "s.tar", {**good, "copy": good["rec1"]}), video=False)
    assert _codes(res, 4) == {"integrity.duplicate_episode"}


def test_same_name_in_two_shards(tmp_path, good):
    _shard(tmp_path / "d/0.tar", good)
    _shard(tmp_path / "d/1.tar", {"rec1": _sample(9)})
    res = _audit(tmp_path / "d", video=False)
    assert "schema.duplicate_name" in _codes(res, 4)


def test_json_that_disagrees_with_the_video(tmp_path, good):
    s = {**good, "rec2": _side(good["rec2"], num_frames=300, duration_s=10.0)}
    res = _audit(_shard(tmp_path / "s.tar", s), video=False)
    assert _codes(res, 2, ("error",)) >= {"video.frame_count"}
    assert _codes(res, 0) == set()


# ------------------------------------------------------------------ sensor faults


def _with_imu(sample, rate, t=None):
    return {**sample, "imu.csv": _imu(rate, t)}


def test_sensor_time_goes_backwards(tmp_path, good):
    r = _turning(6, 1)
    t = T0 + np.arange(600) / 100
    t[300:] -= 0.5
    res = _audit(_shard(tmp_path / "s.tar", {**good, "rec1": _with_imu(good["rec1"], r, t)}), video=False)
    assert "integrity.sensor_time_order" in _codes(res, 1, ("error",))


def test_sensor_gap(tmp_path, good):
    r, t = _turning(6, 1), T0 + np.arange(600) / 100
    keep = (t < T0 + 2) | (t > T0 + 3.5)
    res = _audit(_shard(tmp_path / "s.tar", {**good, "rec1": _with_imu(good["rec1"], r[keep], t[keep])}), video=False)
    assert _codes(res, 1, ("error",)) == {"integrity.sensor_gap"}


def _mag(sample, edit=lambda rows: None):
    """Add a magnetometer with its own clock; EDIT changes its (value, time) rows in place."""
    lines = sample["imu.csv"].decode().splitlines()
    rows = [["1.5", x.split(",")[-1]] for x in lines[1:]]
    edit(rows)
    body = [f"{x},{m},{m},{m},{t}" for x, (m, t) in zip(lines[1:], rows, strict=True)]
    head = lines[0] + ",raw_mag_x,raw_mag_y,raw_mag_z,raw_mag_ts_mono_s"
    return {**sample, "imu.csv": "\n".join([head] + body).encode()}


def test_first_row_left_over_from_before_the_recording(tmp_path, good):
    """Phones hand out the last magnetometer reading they had when a recording starts. It is one old
    row, not minutes of missing data."""
    s = {k: _mag(v) for k, v in good.items()}
    s["rec1"] = _mag(good["rec1"], lambda r: r[0].__setitem__(1, f"{T0 - 170:.6f}"))
    res = _audit(_shard(tmp_path / "s.tar", s), video=False)
    assert _codes(res, 1) == set()
    f = [f for f in res.findings if f.code == "integrity.sensor_old_rows" and f.episode is None]
    assert len(f) == 1 and f[0].value == 1
    assert "1 of 4 recordings" in f[0].message and "2.8 min" in f[0].message


def test_a_few_blank_cells_are_counted_once_for_the_dataset(tmp_path, good):
    s = {k: _mag(v, lambda r: r[0].__setitem__(slice(None), ["", ""])) for k, v in good.items()}
    res = _audit(_shard(tmp_path / "s.tar", s), video=False)
    assert res.quarantined == res.warned == []
    f = [f for f in res.findings if f.code == "integrity.sensor_blank" and f.episode is None]
    assert len(f) == 1 and "4 of 4 recordings" in f[0].message


def test_one_tiny_step_back_is_not_an_error(tmp_path, good):
    t = T0 + np.arange(600) / 100
    t[300] -= 0.02
    res = _audit(_shard(tmp_path / "s.tar", {**good, "rec1": _with_imu(good["rec1"], _turning(6, 1), t)}), video=False)
    assert _codes(res, 1, ("error",)) == set()
    assert _codes(res, 1) == {"integrity.sensor_time_order"}


def test_a_hole_in_a_side_sensor_does_not_condemn_the_recording(tmp_path, good):
    s = {**good, "rec1": _mag(good["rec1"], lambda r: [x.__setitem__(slice(None), ["", ""]) for x in r[200:350]])}
    res = _audit(_shard(tmp_path / "s.tar", s), video=False)
    assert res.quarantined == []
    assert {"integrity.sensor_gap", "integrity.sensor_blank"} & _codes(res, 1)


def test_sensor_stops_before_the_video(tmp_path, good):
    r = _turning(6, 1)[:350]
    res = _audit(_shard(tmp_path / "s.tar", {**good, "rec1": _with_imu(good["rec1"], r)}), video=False)
    assert _codes(res, 1, ("error",)) == {"integrity.sensor_coverage"}


def test_sensor_reading_stuck(tmp_path, good):
    lines = good["rec1"]["imu.csv"].decode().splitlines()
    stuck = lines[:200] + [",".join(x.split(",")[:3] + ["0.5", "0.5", "0.5"] + x.split(",")[6:]) for x in lines[200:450]]
    s = {**good, "rec1": {**good["rec1"], "imu.csv": "\n".join(stuck + lines[450:]).encode()}}
    res = _audit(_shard(tmp_path / "s.tar", s), video=False)
    assert _codes(res, 1, ("error",)) == {"integrity.sensor_stuck"}


def test_video_late_against_the_gyro(tmp_path):
    s = {f"r{i}": _sample(i, 12.0, late_s=0.3 if i == 2 else 0.0) for i in range(4)}
    res = _audit(_shard(tmp_path / "s.tar", s))
    lags = {e.episode: e.lag_ms for e in res.lag}
    assert all(abs(lags[i]) < 30 for i in (0, 1, 3))
    assert lags[2] == pytest.approx(300, abs=30)
    assert _codes(res, 2) == {"lag.desync"}
    assert not any(_codes(res, i) for i in (0, 1, 3))


# ------------------------------------------------------------------ picture faults


def test_frozen_picture_while_the_head_turns(tmp_path, good):
    fr = _frames(_turning(6, 1), 6.0, seed=1)
    fr[60:120] = [fr[60]] * 60
    res = _audit(_shard(tmp_path / "s.tar", {**good, "rec1": {**good["rec1"], "mp4": _mp4(fr)}}))
    assert "video.frozen" in _codes(res, 1, ("error",))


def test_freeze_is_followed_across_encoder_refreshes():
    from lampic.checks.capture import _bridge

    still, diff = np.ones(60, bool), np.zeros(60)
    still[[20, 21]], diff[[20, 21]] = False, 0.8     # the encoder redraws the same picture
    still[40], diff[40] = False, 30.0                # a real change
    assert _bridge(still, diff)[:40].all()
    assert not _bridge(still, diff)[40]


def test_a_few_dropped_frames_do_not_condemn_a_recording(tmp_path):
    fr = _frames(_turning(20, 1), 20.0, seed=1)
    keep = [i for i in range(600) if i not in (100, 250, 251, 400)]
    s = _side({**_sample(1, 20.0), "mp4": _mp4([fr[i] for i in keep], keep)}, num_frames=len(keep))
    res = _audit(_shard(tmp_path / "s.tar", {"rec1": s}))
    assert _codes(res, 0, ("error",)) == set()


def test_black_stretch(tmp_path, good):
    fr = _frames(_turning(6, 1), 6.0, seed=1)
    fr[60:120] = [np.zeros_like(fr[0])] * 60
    res = _audit(_shard(tmp_path / "s.tar", {**good, "rec1": {**good["rec1"], "mp4": _mp4(fr)}}))
    assert "video.black" in _codes(res, 1, ("error",))


# ------------------------------------------------------------------ activity labels


def _tl(*spans):
    return [{"start_s": a, "end_s": b, "activity": "washing dishes"} for a, b in spans]


def test_label_timeline_that_covers_the_recording_is_clean(tmp_path, good):
    s = {k: _side(v, activity_timeline=_tl((0, 3), (3, 6))) for k, v in good.items()}
    assert _codes(_audit(_shard(tmp_path / "s.tar", s), video=False)) == set()


def test_label_timeline_that_stops_early(tmp_path):
    s = {"a": _side(_sample(0, 90.0, imu=False), activity_timeline=_tl((0, 15), (15, 20)))}
    res = _audit(_shard(tmp_path / "s.tar", s), video=False)
    f = [f for f in res.findings if f.code == "schema.labels_stop_early"]
    assert len(f) == 1
    assert f[0].severity == "warn"
    assert f[0].value == pytest.approx(70, abs=0.1)


def test_label_timeline_past_the_end(tmp_path, good):
    s = {**good, "rec0": _side(good["rec0"], activity_timeline=_tl((0, 3), (3, 30)))}
    res = _audit(_shard(tmp_path / "s.tar", s), video=False)
    assert "schema.labels_past_end" in _codes(res, 0)


def test_clips_prove_their_recording_outlasts_its_labels(tmp_path):
    """Clips cut from one recording carry that recording's timeline. Together they can be longer than
    the timeline, which proves labels are missing even though the full recording is not here."""
    clip = _sample(0, 30.0, imu=False)
    alt = _sample(1, 30.0, imu=False)
    third = _sample(2, 30.0, imu=False)
    s = {f"recA_clip_{i}": _side(c, clip_id=f"recA_clip_{i}", video_id="recA", activity_timeline=_tl((0, 20)))
         for i, c in enumerate([clip, alt, third])}
    s["recB_clip_0"] = _side(_sample(3, 30.0, imu=False), clip_id="recB_clip_0", video_id="recB",
                             activity_timeline=_tl((0, 300)))
    res = _audit(_shard(tmp_path / "s.tar", s), video=False)
    f = [f for f in res.findings if f.code == "schema.labels_stop_early"]
    assert len(f) == 1 and f[0].episode == 0 and "recA" in f[0].message
    assert f[0].value == pytest.approx(70, abs=0.1)
    assert "schema.labels_past_end" not in _codes(res)


# ------------------------------------------------------------------ command line, long videos, download


def test_command_line_report(tmp_path, good):
    p = _shard(tmp_path / "s.tar", good)
    r = subprocess.run([sys.executable, "-m", "lampic.cli", "audit", p, "--out", str(tmp_path / "out")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "4 episodes checked" in r.stdout
    assert "no robot joint data" in r.stdout
    assert (tmp_path / "out/autopsy.html").stat().st_size > 1000


def test_long_videos_keep_small_pictures_compressed():
    from lampic.video_decode import Thumbs

    t = Thumbs()
    img = _frames(np.zeros(10), 0.1)[0][:96, :128]
    for _ in range(Thumbs.PLAIN + 5):
        t.append(img)
    assert len(t) == Thumbs.PLAIN + 5
    assert np.array_equal(t[0], img)
    assert np.abs(t[Thumbs.PLAIN + 1].astype(int) - img).mean() < 5
    assert isinstance(t._items[-1], bytes)


class _Remote:
    """Serves byte ranges of local files and counts what was asked for."""

    def __init__(self, files: dict[str, str]):
        self.files, self.sent = files, 0

    def __call__(self, name: str, start: int, n: int) -> bytes:
        with open(self.files[name], "rb") as f:
            f.seek(start)
            b = f.read(n)
        self.sent += len(b)
        return b


def test_remote_shard_fetches_only_the_samples_asked_for(tmp_path, good):
    p = _shard(tmp_path / "far/s.tar", {k: {**v, "mp4": v["mp4"] + b"\0" * 900_000} for k, v in good.items()})
    remote = _Remote({"data/s.tar": p})
    out = webdataset_loader.fetch_samples([("data/s.tar", os.path.getsize(p))], str(tmp_path / "near"), remote,
                                          max_episodes=2)
    ds = load(out)
    assert [ds.episode_labels[e.index] for e in ds.episodes] == ["rec0", "rec1"]
    assert remote.sent < 0.75 * os.path.getsize(p)
    assert _codes(_audit(out)) == set()


def test_remote_shard_without_video_skips_the_video_bytes(tmp_path):
    big = {f"r{i}": {**_sample(i, 3.0, imu=False)} for i in range(3)}
    for v in big.values():
        v["mp4"] = v["mp4"] + b"\0" * 400_000      # trailing padding, as if the video were large
    p = _shard(tmp_path / "far/s.tar", big)
    remote = _Remote({"s.tar": p})
    out = webdataset_loader.fetch_samples([("s.tar", os.path.getsize(p))], str(tmp_path / "near"), remote,
                                          max_episodes=3, video=False)
    ds = load(out, video=False)
    assert len(ds.episodes) == 3
    assert remote.sent < 0.5 * os.path.getsize(p)
    assert "schema.missing_video" not in _codes(run_audit(ds, video=False))


def test_whole_huge_repo_is_not_downloaded_by_accident(tmp_path):
    with pytest.raises(ValueError, match="--max-episodes"):
        webdataset_loader.fetch_samples([("s.tar", 8_000_000_000)] * 10, str(tmp_path), None)


def test_export_says_it_cannot_write_these(tmp_path, good):
    p = _shard(tmp_path / "s.tar", good)
    r = subprocess.run([sys.executable, "-m", "lampic.cli", "export", p, "--out", str(tmp_path / "out")],
                       capture_output=True, text=True)
    assert r.returncode == 2
    assert "clean_episodes" in r.stderr
    assert not (tmp_path / "out/meta").exists()


def test_reports_name_the_checks_for_what_these_recordings_have(tmp_path, good):
    from lampic.report.html_report import hold_heading, render
    from lampic.report.quarantine import build

    res = _audit(_shard(tmp_path / "s.tar", good))
    page = render(res, build(res, "x"))
    assert "not run (no video)" not in page
    assert "not run (no robot data)" in page
    assert "Camera late vs gyroscope" in page and "vs joints" not in page and "Camera-to-joint" not in page
    assert hold_heading("lag.desync", "lag", worn=True) == "Camera late vs gyroscope"
    assert hold_heading("schema.labels_stop_early", "schema") == "Activity labels that don't match the recording"


def test_terminal_summary_names_label_problems_for_what_they_are(tmp_path):
    s = {"a": _side(_sample(0, 90.0, imu=False), activity_timeline=_tl((0, 15), (15, 20)))}
    r = subprocess.run([sys.executable, "-m", "lampic.cli", "audit", _shard(tmp_path / "s.tar", s), "--no-video",
                        "--out", str(tmp_path / "out")], capture_output=True, text=True)
    text = r.stdout + r.stderr
    assert "stops at 0:20" in text
    assert "Broken files or mislabelled recordings" in text and "columns" not in text


def test_sensor_log_with_a_header_and_no_readings(tmp_path, good):
    head = good["rec1"]["imu.csv"].split(b"\n")[0] + b"\n"
    s = {**good, "rec1": {**good["rec1"], "imu.csv": head}}
    res = _audit(_shard(tmp_path / "s.tar", s), video=False)
    assert "integrity.sensor_empty" in _codes(res, 1, sev=("error",))
    assert not _codes(res, 0)


def test_table_of_words_is_not_an_empty_sensor_log(tmp_path, good):
    s = {**good, "rec1": {**good["rec1"], "notes.csv": b"who,what\na,b\n"}}
    assert _codes(_audit(_shard(tmp_path / "s.tar", s), video=False)) == set()
