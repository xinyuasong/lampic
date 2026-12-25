"""Tests for lampic watch: streaming checks, simulated live recorder, hook, shift report, and timing."""

from __future__ import annotations

import io
import json
import os
import threading
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from rich.console import Console
from synth import FPS, NAMES, H, W, make_episode, write_mp4

from lampic.cli import main as cli_main
from lampic.live import (
    DISCARD,
    KEEP,
    RERECORD,
    LiveSupervisor,
    OperatorUI,
    StreamingMonitor,
    watch_folder,
    wrap_lerobot_dataset,
    write_shift_report,
)


def _replace(tmp: str, path: str) -> None:
    """os.replace, tried again for up to 2 s: Windows refuses it at the moment somebody has the old file open."""
    for _ in range(200):
        try:
            return os.replace(tmp, path)
        except PermissionError:
            time.sleep(0.01)
    os.replace(tmp, path)


class _SimulatedLeRobotRecorder:
    """Writes LeRobot v2.1 episodes incrementally to disk, one episode per save_episode()."""

    def __init__(self, root: str, fps: int = FPS, names: list[str] = NAMES):
        self.root = root
        self.fps = fps
        self.names = list(names)
        self.num_episodes = 0
        self._total_frames = 0
        self._episodes_jsonl: list[dict] = []
        self._rng = np.random.default_rng(0)
        os.makedirs(os.path.join(root, "meta"), exist_ok=True)
        os.makedirs(os.path.join(root, "data", "chunk-000"), exist_ok=True)
        os.makedirs(os.path.join(root, "videos", "chunk-000", "observation.images.top"), exist_ok=True)
        self._write_meta()

    def _write_meta(self) -> None:
        info = {
            "codebase_version": "v2.1",
            "robot_type": "so101_follower",
            "total_episodes": self.num_episodes,
            "total_frames": self._total_frames,
            "total_chunks": 1,
            "chunks_size": 1000,
            "fps": self.fps,
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
            "features": {
                "observation.state": {"dtype": "float32", "shape": [len(self.names)], "names": self.names},
                "action": {"dtype": "float32", "shape": [len(self.names)], "names": self.names},
                "observation.images.top": {"dtype": "video", "shape": [H, W, 3]},
                "timestamp": {"dtype": "float32", "shape": [1]},
                "frame_index": {"dtype": "int64", "shape": [1]},
                "episode_index": {"dtype": "int64", "shape": [1]},
                "index": {"dtype": "int64", "shape": [1]},
            },
        }
        tmp = os.path.join(self.root, "meta", "info.json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(info, f)
        _replace(tmp, os.path.join(self.root, "meta", "info.json"))

        ep_tmp = os.path.join(self.root, "meta", "episodes.jsonl.tmp")
        with open(ep_tmp, "w", encoding="utf-8") as f:
            for row in self._episodes_jsonl:
                f.write(json.dumps(row) + "\n")
        _replace(ep_tmp, os.path.join(self.root, "meta", "episodes.jsonl"))

    def add_frame(self, frame: dict) -> None:
        # Accepted for LeRobotDataset API parity.
        pass

    def save_episode(self, synth_idx: int = 0, n_frames: int = 180) -> int:
        idx = self.num_episodes
        ac, st, fr, _wrist = make_episode(synth_idx, self._rng, n=n_frames)
        t = np.arange(len(st), dtype=np.float32) / self.fps

        # Write video first so it is complete before the parquet appears.
        vpath = os.path.join(self.root, "videos", "chunk-000", "observation.images.top", f"episode_{idx:06d}.mp4")
        write_mp4(vpath, fr)

        table = pa.table({
            "observation.state": pa.array([row.tolist() for row in st], type=pa.list_(pa.float32())),
            "action": pa.array([row.tolist() for row in ac], type=pa.list_(pa.float32())),
            "timestamp": pa.array(t, type=pa.float32()),
            "frame_index": pa.array(np.arange(len(st), dtype=np.int64)),
            "episode_index": pa.array(np.full(len(st), idx, dtype=np.int64)),
            "index": pa.array(np.arange(self._total_frames, self._total_frames + len(st), dtype=np.int64)),
        })
        ppath = os.path.join(self.root, "data", "chunk-000", f"episode_{idx:06d}.parquet")
        pq.write_table(table, ppath + ".tmp")
        _replace(ppath + ".tmp", ppath)

        self._total_frames += len(st)
        self.num_episodes += 1
        self._episodes_jsonl.append({"episode_index": idx, "length": len(st)})
        self._write_meta()
        return idx


def test_streaming_monitor_catches_live_faults():
    fps = 30.0
    dt = 1.0 / fps

    # 1. Clean stream -> zero findings
    mon = StreamingMonitor(fps=fps, joint_names=NAMES)
    mon.reset(0)
    rng = np.random.default_rng(7)
    for k in range(90):
        t = k * dt
        s = np.sin(2.0 * np.pi * 0.5 * t + np.arange(6) * 0.4)
        a = s.copy()
        img = rng.integers(30, 220, size=(32, 32, 3), dtype=np.uint8)
        mon.push_frame(t=t, state=s, action=a, images={"observation.images.wrist": img})
    assert mon.findings == []

    # 2. Frozen camera
    mon.reset(1)
    static_img = np.full((32, 32, 3), 120, dtype=np.uint8)
    for k in range(60):
        t = k * dt
        s = np.sin(2.0 * np.pi * 0.6 * t + np.arange(6) * 0.4)
        mon.push_frame(t=t, state=s, action=s, images={"observation.images.wrist": static_img})
    assert any(f.code == "video.frozen" for f in mon.findings)

    # 3. Camera FPS drop
    mon.reset(2)
    for k in range(15):
        t = k * dt if k < 8 else (8 * dt + (k - 7) * 0.25)
        s = np.sin(2.0 * np.pi * 0.6 * t + np.arange(6) * 0.4)
        img = rng.integers(30, 220, size=(32, 32, 3), dtype=np.uint8)
        mon.push_frame(t=t, state=s, action=s, images={"observation.images.wrist": img})
    assert any(f.code == "video.dropped_frames" for f in mon.findings)

    # 4. Stuck-zero encoder
    mon.reset(3)
    for k in range(60):
        t = k * dt
        a = np.sin(2.0 * np.pi * 0.6 * t + np.arange(6) * 0.4)
        s = a.copy()
        s[2] = 0.0
        mon.push_frame(t=t, state=s, action=a)
    assert any(f.code == "integrity.stuck_zero" for f in mon.findings)

    # 5. Flipped gripper direction
    mon.reset(4)
    for k in range(70):
        t = k * dt
        a = np.sin(2.0 * np.pi * 0.6 * t + np.arange(6) * 0.4)
        s = a.copy()
        s[5] = -a[5]
        mon.push_frame(t=t, state=s, action=a)
    assert any(f.code == "sign.inverted" for f in mon.findings)

    # 6. Idle stretch over threshold
    mon.reset(5)
    still = np.zeros(6)
    for k in range(130):
        mon.push_frame(t=k * dt, state=still, action=still)
    assert any(f.code == "idle.live_stretch" for f in mon.findings)

    # 7. Joint jerk spike
    mon.reset(6)
    for k in range(50):
        t = k * dt
        s = np.sin(2.0 * np.pi * 0.4 * t + np.arange(6) * 0.4)
        if k == 35:
            s = s.copy()
            s[1] += 15.0
        mon.push_frame(t=t, state=s, action=s)
    assert any(f.code == "spikes.glitch" for f in mon.findings)


def test_simulated_live_recorder_and_under_3s_timing(tmp_path):
    ds_dir = str(tmp_path / "live_ds")
    out_dir = str(tmp_path / "shift_out")
    rec = _SimulatedLeRobotRecorder(ds_dir)

    # Sequence: 3 clean episodes (0, 20, 21) to establish baseline, then planted faults from synth.FAULTS:
    # 2=frozen_video, 5=gripper_flip, 12=stuck_zero, 7=idle_tail, 6=glitch, 4=video_lag
    plan = [0, 20, 21, 22, 23, 2, 5, 12, 7, 6, 4]

    def writer():
        for synth_idx in plan:
            rec.save_episode(synth_idx=synth_idx, n_frames=240)
            time.sleep(0.05)

    sup = LiveSupervisor(source=ds_dir, video=True)
    buf = io.StringIO()
    ui = OperatorUI(console=Console(file=buf, force_terminal=False), beep=False, prompt=False)

    t = threading.Thread(target=writer, daemon=True)
    t.start()
    records = watch_folder(
        root=ds_dir,
        supervisor=sup,
        ui=ui,
        poll_s=0.05,
        settle_s=0.05,
        max_episodes=len(plan),
        idle_timeout_s=15.0,
    )
    t.join(timeout=15.0)

    assert len(records) == len(plan)

    # Every per-episode audit must finish well under 3.0 s on laptop CPU.
    for r in records:
        assert r.audit_s < 3.0, f"episode {r.episode} audit took {r.audit_s:.2f}s (>= 3.0s)"

    # Clean episodes pass
    for idx in (0, 1, 2, 3, 4):
        assert records[idx].verdict == "pass", f"clean ep {idx} got {records[idx].verdict}: {records[idx].reason}"
        assert records[idx].decision == KEEP

    # Planted faults caught live
    by_ep = {r.episode: r for r in records}
    assert any(f.code == "video.frozen" for f in by_ep[5].findings)
    assert by_ep[5].verdict == "fail"

    assert any(f.code == "sign.inverted" for f in by_ep[6].findings)
    assert by_ep[6].verdict == "fail"

    assert any(f.code == "integrity.stuck_zero" for f in by_ep[7].findings)
    assert by_ep[7].verdict == "fail"

    assert any(f.code in ("idle.trailing", "idle.mostly_idle") for f in by_ep[8].findings)
    assert by_ep[8].verdict in ("warn", "fail")

    assert any(f.code == "spikes.glitch" for f in by_ep[9].findings)
    assert by_ep[9].verdict == "fail"

    assert any(f.code == "lag.desync" for f in by_ep[10].findings)
    assert by_ep[10].verdict in ("warn", "fail")

    # Shift report HTML + JSON
    os.makedirs(out_dir, exist_ok=True)
    html_path = os.path.join(out_dir, "shift_report.html")
    json_path = os.path.join(out_dir, "shift_report.json")
    stats = write_shift_report(sup, html_path, json_path)

    assert stats["episodes_recorded"] == len(plan)
    assert stats["episodes_kept"] >= 3
    assert stats["episodes_discarded"] >= 4
    assert stats["total_minutes"] > 0
    assert 0 < stats["usable_minutes"] < stats["total_minutes"]
    assert len(stats["ranked_causes"]) >= 4
    with open(html_path, encoding="utf-8") as f:
        html = f.read()
    assert "Shift Report" in html
    assert "usable" in html.lower()


class _InMemoryWriterDataset:
    """Mimics LeRobotDataset in write mode: frames go to a buffer, save_episode() writes them.

    Nothing is readable from disk until save, like a LeRobot v3 dataset being recorded.
    """

    def __init__(self, fps: int = FPS, names: list[str] = NAMES):
        self.fps = fps
        self.root = "in-memory"
        self.repo_id = "local/in_memory"
        features = {
            "observation.state": {"dtype": "float32", "shape": [len(names)], "names": list(names)},
            "action": {"dtype": "float32", "shape": [len(names)], "names": list(names)},
            "observation.images.top": {"dtype": "video", "shape": [H, W, 3]},
            "timestamp": {"dtype": "float32", "shape": [1]},
            "frame_index": {"dtype": "int64", "shape": [1]},
            "episode_index": {"dtype": "int64", "shape": [1]},
            "index": {"dtype": "int64", "shape": [1]},
            "task_index": {"dtype": "int64", "shape": [1]},
        }

        class _Meta:
            pass

        self.meta = _Meta()
        self.meta.features = features
        self.meta.fps = fps
        self.meta.total_episodes = 0
        self.meta.robot_type = "so101_follower"
        self.meta.info = {"codebase_version": "v3.0"}
        self.buffer: list[dict] = []
        self.saved: list[int] = []  # lengths of saved episodes
        self.cleared = 0

    def add_frame(self, frame: dict) -> None:
        frame.pop("task")
        self.buffer.append(frame)

    def save_episode(self) -> None:
        self.saved.append(len(self.buffer))
        self.meta.total_episodes += 1
        self.buffer = []

    def clear_episode_buffer(self) -> None:
        self.cleared += 1
        self.buffer = []


def _feed_take(ds, synth_idx: int, n: int = 120, seed: int = 0) -> None:
    ac, st, fr, _wrist = make_episode(synth_idx, np.random.default_rng(seed), n=n)
    for k in range(len(st)):
        ds.add_frame({
            "observation.state": st[k],
            "action": ac[k],
            "observation.images.top": fr[min(k, len(fr) - 1)],
            "task": "pick",
        })


def _lerobot_record_take(session, ds, events, synth_idx: int, seed: int) -> None:
    """lerobot-record's per-take order: record_loop(), our decision, then clear or save."""
    _feed_take(ds, synth_idx, seed=seed)
    session.decide(ds, events)
    if events["rerecord_episode"]:
        events["rerecord_episode"] = False
        events["exit_early"] = False
        ds.clear_episode_buffer()
        return
    ds.save_episode()


def test_record_session_decides_before_save(tmp_path):
    from lampic.live import RecordSession

    ds = _InMemoryWriterDataset()
    sup = LiveSupervisor(source="lerobot-record", video=True)
    answers = iter(["k", "r", "k", "d"])
    ui = OperatorUI(
        console=Console(file=io.StringIO(), force_terminal=False),
        prompt=True,
        prompt_all=True,
        input_fn=lambda _prompt: next(answers),
    )
    session = RecordSession(sup, ui=ui)
    session.attach(ds)
    events = {"exit_early": False, "rerecord_episode": False, "stop_recording": False}

    _lerobot_record_take(session, ds, events, synth_idx=0, seed=0)    # clean -> keep
    _lerobot_record_take(session, ds, events, synth_idx=2, seed=1)    # frozen camera -> re-record
    assert ds.cleared == 1 and ds.saved == [120]
    assert sup.records[-1].verdict == "fail"
    assert any(f.code == "video.frozen" for f in sup.records[-1].findings)
    assert sup.records[-1].decision == RERECORD
    assert sup.records[-1].dataset_episode is None                    # never written
    _lerobot_record_take(session, ds, events, synth_idx=20, seed=2)   # retake -> keep
    _lerobot_record_take(session, ds, events, synth_idx=5, seed=3)    # gripper flip -> discard
    assert ds.saved == [120, 120, 120]
    assert [r.dataset_episode for r in sup.records] == [0, None, 1, 2]
    assert [r.label for r in sup.records] == ["take 0", "take 1", "take 2", "take 3"]
    assert sup.discarded_dataset_episodes == [2]
    stats = sup.shift_stats()
    assert stats["episodes_rerecorded"] == 1 and stats["episodes_discarded"] == 1
    assert "delete_episodes" in stats["delete_discarded_command"]
    assert all(r.audit_s < 3.0 for r in sup.records)


def test_wrap_lerobot_dataset_rerecord_without_events_skips_save():
    ds = _InMemoryWriterDataset()
    sup = LiveSupervisor(source="custom loop", video=True)
    ui = OperatorUI(console=Console(file=io.StringIO(), force_terminal=False), input_fn=lambda _p: "r")
    unwrap = wrap_lerobot_dataset(ds, supervisor=sup, ui=ui)
    try:
        _feed_take(ds, 0)
        ds.save_episode()
        assert ds.saved == [120] and sup.records[-1].decision == KEEP
        _feed_take(ds, 2, seed=1)
        ds.save_episode()                       # audited just before writing: re-record
        assert ds.saved == [120] and ds.cleared == 1
        assert sup.records[-1].decision == RERECORD
    finally:
        unwrap()
    assert "save_episode" not in vars(ds)


def test_hooks_attach_to_real_lerobot_create(tmp_path):
    """Against the installed lerobot (skipped when it is not installed)."""
    pytest = __import__("pytest")
    pytest.importorskip("lerobot")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.scripts import lerobot_record

    from lampic.live import RecordSession, install_lerobot_record_hooks

    orig_loop = lerobot_record.record_loop
    sup = LiveSupervisor(source="lerobot-record", video=True)
    answers = iter(["r", "k"])
    ui = OperatorUI(console=Console(file=io.StringIO(), force_terminal=False),
                    input_fn=lambda _p: next(answers))
    session = RecordSession(sup, ui=ui)
    uninstall = install_lerobot_record_hooks(session)
    try:
        assert lerobot_record.record_loop is not orig_loop
        ds = LeRobotDataset.create(
            "local/lampic_hook_test", FPS, root=tmp_path / "ds", robot_type="so101_follower", use_videos=True,
            features={
                "observation.state": {"dtype": "float32", "shape": (len(NAMES),), "names": list(NAMES)},
                "action": {"dtype": "float32", "shape": (len(NAMES),), "names": list(NAMES)},
                "observation.images.top": {"dtype": "video", "shape": (H, W, 3), "names": ["height", "width", "channels"]},
            },
        )
        assert session.attached and session.attached[0].dataset is ds
        events = {"exit_early": False, "rerecord_episode": False, "stop_recording": False}
        _lerobot_record_take(session, ds, events, synth_idx=2, seed=1)   # frozen camera: re-record
        assert ds.num_episodes == 0
        _lerobot_record_take(session, ds, events, synth_idx=0, seed=0)   # clean: keep, saved
        assert ds.num_episodes == 1
        ds.finalize()
    finally:
        uninstall()
    assert lerobot_record.record_loop is orig_loop
    assert [r.decision for r in sup.records] == [RERECORD, KEEP]
    assert [r.dataset_episode for r in sup.records] == [None, 0]


def test_cli_watch_folder_writes_shift_report(tmp_path):
    ds_dir = str(tmp_path / "cli_ds")
    out_dir = str(tmp_path / "cli_shift")
    rec = _SimulatedLeRobotRecorder(ds_dir)
    rec.save_episode(synth_idx=0, n_frames=120)
    rec.save_episode(synth_idx=20, n_frames=120)
    rec.save_episode(synth_idx=5, n_frames=120)

    rc = cli_main([
        "watch",
        ds_dir,
        "--out",
        out_dir,
        "--no-prompt",
        "--max-episodes",
        "3",
        "--poll",
        "0.05",
        "--quiet",
    ])
    assert rc == 0
    assert os.path.isfile(os.path.join(out_dir, "shift_report.html"))
    assert os.path.isfile(os.path.join(out_dir, "shift_report.json"))
    with open(os.path.join(out_dir, "shift_report.json"), encoding="utf-8") as f:
        doc = json.load(f)
    assert doc["episodes_recorded"] == 3
    assert doc["episodes_kept"] == 2
    assert doc["episodes_discarded"] == 1
    assert DISCARD in [r["decision"] for r in doc["episodes"]]
