"""Tests for WP1 (items 1.1 through 1.16)."""
from __future__ import annotations

import contextlib
import json
import os
import threading
from pathlib import Path

import numpy as np
import pytest

from lampic import net
from lampic.checks import kinematics
from lampic.checks import video as video_checks
from lampic.config import Thresholds
from lampic.context import build_context
from lampic.export import export_lerobot_v3
from lampic.live.hooks import watch_folder
from lampic.live.stream import StreamingMonitor
from lampic.live.supervisor import LiveSupervisor
from lampic.loaders import resolve
from lampic.loaders.mcap_loader import _joint_vector, load_mcap
from lampic.loaders.rlds_loader import _guess_fps as rlds_guess_fps
from lampic.loaders.zarr_loader import _read as zarr_read
from lampic.loaders.zarr_loader import _Store
from lampic.schema import ERROR, WARN, Dataset, Episode, Finding, VideoFeatures


def _simple_episode(index: int = 0, n: int = 120, fps: float = 30.0) -> Episode:
    t = np.arange(n, dtype=np.float64) / fps
    s = np.column_stack([np.sin(2.0 * np.pi * 0.5 * t), np.cos(2.0 * np.pi * 0.5 * t)])
    return Episode(
        index=index,
        fps=fps,
        t=t,
        frame_index=np.arange(n, dtype=np.int64),
        signals={"observation.state": s, "action": s.copy()},
        names={"observation.state": ["j0", "j1"], "action": ["j0", "j1"]},
        videos=[],
    )


def test_wp1_01_watch_fail_on_warn():
    ep = _simple_episode(0)
    ep.load_findings.append(Finding("schema", "schema.minor", WARN, "minor warning", episode=0))

    sup_err = LiveSupervisor(source="test", video=False, fail_on=ERROR)
    s_err = sup_err.audit_episode(ep)
    assert s_err.verdict == "warn"

    sup_warn = LiveSupervisor(source="test", video=False, fail_on=WARN)
    s_warn = sup_warn.audit_episode(ep)
    assert s_warn.verdict == "fail"


def test_wp1_02_watch_passes_dataset_load_findings():
    ep = _simple_episode(0)
    sup = LiveSupervisor(source="test", video=False)
    ds_f = [Finding("schema", "schema.missing_file", ERROR, "missing video file", episode=None)]
    summary = sup.audit_episode(ep, load_findings=ds_f)
    assert summary.verdict == "fail"
    assert any(f.code == "schema.missing_file" for f in summary.findings)


def test_wp1_03_watch_folder_reports_unloadable_take_once(tmp_path):
    bad = tmp_path / "corrupt.mcap"
    bad.write_bytes(b"not a valid mcap file at all")

    sup = LiveSupervisor(source=str(tmp_path), video=False)
    stop = threading.Event()
    seen = []

    def on_res(summary, decision):
        seen.append((summary.verdict, decision))

    watch_folder(
        str(tmp_path),
        sup,
        poll_s=0.02,
        settle_s=0.0,
        idle_timeout_s=0.15,
        stop_event=stop,
        on_result=on_res,
    )
    assert len(seen) == 1
    assert seen[0][0] == "fail"
    assert len(sup.records) == 1


def test_wp1_04_mcap_renumber_updates_load_findings(tmp_path, monkeypatch):
    # Create two dummy .mcap files and stub load_mcap so ep.load_findings has episode=0
    for name in ("a.mcap", "b.mcap"):
        (tmp_path / name).write_bytes(b"\x89MCAP0\r\n" * 2)

    def fake_load_mcap(path, **_kw):
        ep = _simple_episode(0)
        ep.load_findings.append(Finding("schema", "schema.test_mcap_warn", WARN, "mcap warn", episode=0))
        return Dataset(root=str(tmp_path), fmt="mcap", version="mcap", fps=30.0, episodes=[ep])

    monkeypatch.setattr("lampic.live.hooks.load_mcap", fake_load_mcap)
    sup = LiveSupervisor(source=str(tmp_path), video=False)
    watch_folder(str(tmp_path), sup, poll_s=0.02, settle_s=0.0, max_episodes=2)
    assert len(sup.records) == 2
    assert sup.records[1].episode == 1
    assert any(f.code == "schema.test_mcap_warn" and f.episode == 1 for f in sup.records[1].findings)


def test_wp1_05_live_stream_matches_offline_rules():
    # (a) Commanded to 0.0 for > 1 s must NOT raise integrity.stuck_zero
    mon = StreamingMonitor(fps=20.0, th=Thresholds(), joint_names=["j0", "j1"])
    mon.reset(0)
    findings = []
    # First move non-zero, then command both state and action to 0.0 for 2 s
    for i in range(60):
        t = i / 20.0
        val = 1.0 if i < 10 else 0.0
        findings += mon.push_frame(t, state=[val, 0.5], action=[val, 0.5])
    assert not any(f.code == "integrity.stuck_zero" for f in findings)

    # (b) A single late camera frame (1 lost frame) must NOT raise video.dropped_frames ERROR;
    # 3+ lost frames DOES raise it
    mon2 = StreamingMonitor(fps=20.0, th=Thresholds())
    mon2.reset(0)
    img = np.full((64, 64, 3), 120, dtype=np.uint8)
    img[:32, :] = 40
    f1 = mon2.push_frame(0.0, images={"cam": img})
    # Gap of 0.12 s at 20 fps -> ~1 lost frame (period=0.05, 0.12/0.05=2.4 -> lost=1)
    f2 = mon2.push_frame(0.12, images={"cam": img})
    assert not any(f.code == "video.dropped_frames" for f in f1 + f2)
    # Gap of 0.25 s -> ~4 lost frames -> now >= 3 total -> ERROR
    f3 = mon2.push_frame(0.37, images={"cam": img})
    assert any(f.code == "video.dropped_frames" and f.severity == ERROR for f in f3)


def test_wp1_06_cache_folder_includes_revision(tmp_path, monkeypatch):
    seen_dirs = []

    def fake_snapshot(repo_id, repo_type, local_dir, revision, ignore_patterns):
        seen_dirs.append((revision, local_dir))
        return local_dir

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot)
    d_a = resolve("org/repo", cache_dir=str(tmp_path), revision="revA")
    d_b = resolve("org/repo", cache_dir=str(tmp_path), revision="revB")
    assert d_a != d_b
    assert "revA" in os.path.basename(d_a)
    assert "revB" in os.path.basename(d_b)


def test_wp1_07_net_download_restarts_on_etag_change(tmp_path, monkeypatch):
    calls = []
    v1 = b"AAAAABBBBB"
    v2 = b"XXXXYYYYZZ"

    @contextlib.contextmanager
    def fake_open(url, headers, timeout=120):
        calls.append(dict(headers))
        if len(calls) == 1:
            # Cut after 5 bytes of v1
            yield 200, {"ETag": '"v1"', "Content-Length": str(len(v1))}, iter([v1[:5]])
        elif len(calls) == 2:
            # Client sends Range + If-Range: "v1"; server returns 200 with new v2
            assert headers.get("If-Range") == '"v1"'
            yield 200, {"ETag": '"v2"', "Content-Length": str(len(v2))}, iter([v2])
        else:
            raise AssertionError("unexpected extra attempt")

    monkeypatch.setattr(net, "_open", fake_open)
    dst = str(tmp_path / "file.bin")
    net.download("https://example.test/file.bin", dst=dst)
    assert Path(dst).read_bytes() == v2
    assert not os.path.exists(dst + ".part.meta")


def test_wp1_08_mcap_preserves_partial_episode_indices(tmp_path, monkeypatch):
    (tmp_path / "ep_a.mcap").write_bytes(b"a")
    (tmp_path / "ep_b.mcap").write_bytes(b"b")
    (tmp_path / ".lampic_episode_map.json").write_text(
        json.dumps({"ep_a.mcap": 5, "ep_b.mcap": 9}), encoding="utf-8",
    )

    monkeypatch.setattr("lampic.loaders.mcap_loader.load_mcap_file", lambda fp, idx, *a: _simple_episode(idx))
    ds = load_mcap(str(tmp_path), episodes=[5, 9])
    assert [e.index for e in ds.episodes] == [5, 9]


def test_wp1_09_mcap_json_non_numeric_skips_instead_of_crashing():
    vals, names, skipped = _joint_vector({"name": ["j0", "mode", "j1"], "position": [0.5, "auto", 1.25]})
    assert vals is not None
    assert vals.tolist() == [0.5, 1.25]
    assert names == ["j0", "j1"]
    assert skipped == ["mode"]


def test_wp1_10_rlds_guess_fps_ignores_unrelated_parent():
    assert rlds_guess_fps("/tmp/austin/my_custom_dataset") is None
    assert rlds_guess_fps("/tmp/work/austin_buds_dataset/1.0.0") == 20.0
    assert rlds_guess_fps("/tmp/work/libero_10_no_noops") == 20.0


def test_wp1_11_and_12_video_own_fps_and_constant_timestamps():
    # 50 fps robot, 10 fps camera frozen for 15 frames (= 1.5 s at 10 fps, only 0.3 s at 50 fps)
    ep = _simple_episode(0, n=250, fps=50.0)
    ds = Dataset(root=".", fmt="lerobot", version="v3.0", fps=50.0, episodes=[ep])
    ctx = build_context(ds)

    vt = np.arange(50, dtype=np.float64) / 10.0  # 10 fps camera
    diff = np.full(50, 12.0)
    diff[10:25] = 0.0  # 15 frozen frames = 1.5 s at 10 fps (below 50 fps min_run=25, above 10 fps min_run=10)
    vf = VideoFeatures(
        camera="cam_top",
        t=vt,
        luma=np.full(50, 100.0),
        luma_std=np.full(50, 30.0),
        diff=diff,
        flow=np.full(50, 2.0),
        kind="video",
        expected=None,
    )
    findings = video_checks.check_video(ds, ctx, {0: [vf]}, Thresholds(), {"cam_top": True})
    frozen = [f for f in findings if f.code == "video.frozen"]
    assert len(frozen) == 1
    assert "1.60 s" in frozen[0].message or "1.50 s" in frozen[0].message

    # Constant timestamps -> video.timestamps_constant ERROR, no ZeroDivisionError
    vf_const = VideoFeatures(
        camera="cam_const",
        t=np.full(20, 1.0),
        luma=np.full(20, 100.0),
        luma_std=np.full(20, 30.0),
        diff=np.full(20, 5.0),
        flow=np.full(20, 1.0),
        kind="frames",
        expected=None,
    )
    f_const = video_checks.check_video(ds, ctx, {0: [vf_const]}, Thresholds(), {"cam_const": False})
    assert any(f.code == "video.timestamps_constant" and f.severity == ERROR for f in f_const)


def test_wp1_13_export_reports_dropped_signals(tmp_path, capsys):
    ep0 = _simple_episode(0, n=30)
    ep1 = _simple_episode(1, n=30)
    ep0.signals["extra_sensor"] = np.ones((30, 2), dtype=np.float64)
    ds = Dataset(root=str(tmp_path / "src"), fmt="lerobot", version="v3.0", fps=30.0, episodes=[ep0, ep1])

    out_dir = str(tmp_path / "out")
    manifest = export_lerobot_v3(ds, keep_episodes=[0, 1], out_dir=out_dir, include_video=False)
    err = capsys.readouterr().err
    assert "extra_sensor" in err
    assert manifest["dropped_signals"] == {"extra_sensor": 1}


def test_wp1_14_zarr_allocation_cap_and_numcodecs_floor(tmp_path):
    arr_dir = tmp_path / "big"
    arr_dir.mkdir()
    # 10 billion float64s -> 80 GB > 4 GB cap
    (arr_dir / ".zarray").write_text(json.dumps({
        "zarr_format": 2,
        "shape": [10_000_000_000],
        "chunks": [1000],
        "dtype": "<f8",
        "compressor": None,
        "filters": None,
        "fill_value": 0,
        "order": "C",
    }), encoding="utf-8")
    store = _Store(str(tmp_path))
    with pytest.raises(ValueError, match="over lampic's limit"):
        zarr_read(store, "big")

    txt = (Path(__file__).resolve().parent.parent / "pyproject.toml").read_text(encoding="utf-8")
    assert "numcodecs>=0.12" not in txt
    assert "numcodecs>=0.15.2" in txt


def test_wp1_15_velocity_action_skips_spikes_step():
    n = 100
    t = np.arange(n, dtype=np.float64) / 20.0
    # Zero-centred velocity command with a legitimate step jump from -0.5 to +0.5
    vel_act = np.zeros((n, 2), dtype=np.float64)
    vel_act[:40, 0] = -0.5
    vel_act[40:50, 0] = 0.0
    vel_act[50:, 0] = 0.5
    vel_act[:, 1] = np.sin(t)
    # Position state with a teleport jump from 1.0 to 3.0 (not zero-centred)
    pos_state = np.ones((n, 2), dtype=np.float64) + 0.02 * np.sin(t)[:, None]
    pos_state[50:, 0] += 2.0
    pos_state[:, 1] = np.sin(t)

    ep = Episode(
        index=0, fps=20.0, t=t, frame_index=np.arange(n, dtype=np.int64),
        signals={"observation.state": pos_state, "action": vel_act},
        names={"observation.state": ["p0", "p1"], "action": ["vx", "vy"]},
        videos=[],
    )
    ds = Dataset(root=".", fmt="lerobot", version="v3.0", fps=20.0, episodes=[ep])
    findings = kinematics.check_spikes(ds, build_context(ds))
    step_f = [f for f in findings if f.code == "spikes.step"]
    assert not any(f.joint == "vx" for f in step_f)
    assert any(f.joint == "p0" for f in step_f)


def test_wp1_16_camera_role_name_matching():
    assert video_checks.camera_role_from_name("observation.images.elbow_cam") is None
    assert video_checks.camera_role_from_name("observation.images.low_cam") == "fixed"
    assert video_checks.camera_role_from_name("observation.images.wrist") == "mounted"
    assert video_checks.camera_role_from_name("observation.images.hand_left") == "mounted"
    assert video_checks.camera_role_from_name("observation.images.cam_high") == "fixed"
