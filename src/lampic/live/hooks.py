"""Recorder hooks for LeRobot (lerobot-record) and generic folder watching.

How the `--record` hook fits lerobot-record (checked against lerobot 0.7.1):

* lerobot-record builds its dataset with ``LeRobotDataset.create()`` or ``.resume()``. Both
  skip ``__init__``, so those two classmethods are wrapped to attach lampic to the dataset.
* Each take is copied as it streams through ``add_frame()``: numeric features row by row and
  every camera as a small lossless thumbnail. Nothing is read back from disk, because a v3
  dataset keeps its parquet file open and buffers episode metadata until ``finalize()``.
* The decision is taken right after the take's ``record_loop()`` returns, before lerobot-record
  checks ``events["rerecord_episode"]`` and before ``save_episode()``. Re-record sets that flag,
  so lerobot-record itself throws the take away and records it again.
* Discard is not destructive: the take is saved as usual and its dataset index is listed in the
  shift report with the ``lerobot-edit-dataset`` command that deletes it.
"""

from __future__ import annotations

import functools
import glob
import json
import os
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

import cv2
import numpy as np

from ..loaders.lerobot import NON_SIGNAL, _names, is_lerobot, load_lerobot
from ..loaders.mcap_loader import load_mcap
from ..schema import Episode, VideoRef
from ..video_decode import THUMB_H, THUMB_W
from .stream import StreamingMonitor
from .supervisor import DISCARD, KEEP, RERECORD, EpisodeSummary, LiveSupervisor
from .ui import OperatorUI

_EP_PARQUET_RE = re.compile(r"episode_(\d+)\.parquet$")


def _to_1d_float(v: Any) -> np.ndarray | None:
    if v is None:
        return None
    if hasattr(v, "detach"):
        v = v.detach().cpu().numpy()
    try:
        arr = np.asarray(v, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    return arr.reshape(-1)


def _to_image(v: Any) -> np.ndarray | None:
    if v is None:
        return None
    if hasattr(v, "detach"):
        v = v.detach().cpu().numpy()
    arr = np.asarray(v)
    if arr.ndim != 3:
        return None
    # Convert CHW -> HWC if needed.
    if arr.shape[0] in (1, 3, 4) and arr.shape[2] not in (1, 3, 4):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating) and float(np.nanmax(arr)) <= 1.05:
            arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def _extract_stream_frame(frame: dict[str, Any]) -> tuple[np.ndarray | None, np.ndarray | None, dict[str, np.ndarray]]:
    state = _to_1d_float(frame.get("observation.state"))
    action = _to_1d_float(frame.get("action"))
    cams: dict[str, np.ndarray] = {}
    for k, v in frame.items():
        if k.startswith("observation.images."):
            img = _to_image(v)
            if img is not None:
                cams[k] = img
    return state, action, cams


def _dataset_episode_count(dataset: Any) -> int:
    meta = getattr(dataset, "meta", None)
    if meta is not None and hasattr(meta, "total_episodes"):
        try:
            return int(meta.total_episodes)
        except Exception:
            pass
    if hasattr(dataset, "num_episodes"):
        try:
            return int(dataset.num_episodes)
        except Exception:
            pass
    return 0


def _dataset_features(dataset: Any) -> dict[str, Any]:
    meta = getattr(dataset, "meta", None)
    feats = getattr(meta, "features", None) if meta is not None else None
    if not isinstance(feats, dict):
        feats = getattr(dataset, "features", None)
    return dict(feats) if isinstance(feats, dict) else {}


def _dataset_fps(dataset: Any) -> float:
    for obj in (dataset, getattr(dataset, "meta", None)):
        v = getattr(obj, "fps", None) if obj is not None else None
        if v:
            try:
                return float(v)
            except (TypeError, ValueError):
                pass
    return 30.0


class LiveEpisodeCapture:
    """What one take sent to ``add_frame()``: numeric features as rows, each camera as small PNGs.

    The thumbnails are THUMB_W x THUMB_H, the size lampic's video checks work at anyway, and PNG
    keeps a repeated camera frame byte-identical so a freeze still reads as a freeze.
    """

    def __init__(self, features: dict[str, Any], fps: float) -> None:
        self.features = features
        self.fps = float(fps)
        self.numeric = [
            k for k, s in features.items()
            if isinstance(s, dict) and s.get("dtype") not in ("video", "image", "string") and k not in NON_SIGNAL
        ]
        self.cameras = [k for k, s in features.items() if isinstance(s, dict) and s.get("dtype") in ("video", "image")]
        self.reset()

    def reset(self) -> None:
        self.n = 0
        self.rows: dict[str, list[np.ndarray]] = {k: [] for k in self.numeric}
        self.frames: dict[str, list[tuple[float, bytes]]] = {k: [] for k in self.cameras}

    def push(self, frame: dict[str, Any]) -> None:
        t = self.n / self.fps
        for k in self.numeric:
            if k in frame:
                v = _to_1d_float(frame[k])
                if v is not None:
                    self.rows[k].append(v)
        for k in self.cameras:
            img = _to_image(frame.get(k))
            if img is None:
                continue
            if img.shape[2] == 1:
                img = np.repeat(img, 3, axis=2)
            small = cv2.resize(img[:, :, :3], (THUMB_W, THUMB_H), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".png", cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1])
            if ok:
                self.frames[k].append((t, buf.tobytes()))
        self.n += 1

    def to_episode(self, index: int) -> Episode:
        n = self.n
        signals: dict[str, np.ndarray] = {}
        names: dict[str, list[str]] = {}
        for k in self.numeric:
            rows = self.rows[k]
            if len(rows) != n or n == 0 or len({len(r) for r in rows}) != 1:
                continue
            m = np.stack(rows).astype(np.float64).reshape(n, -1)
            signals[k] = m
            names[k] = _names(k, self.features.get(k, {}), m.shape[1])
        videos = [VideoRef(key=k, kind="frames", frames=list(self.frames[k])) for k in self.cameras if self.frames[k]]
        return Episode(
            index=index,
            fps=self.fps,
            t=np.arange(n, dtype=np.float64) / self.fps,
            frame_index=np.arange(n, dtype=np.int64),
            signals=signals,
            names=names,
            videos=videos,
            expected_length=n,
        )


class _Attached:
    """Per-dataset hook state."""

    def __init__(self, dataset: Any, session: RecordSession) -> None:
        self.dataset = dataset
        self.features = _dataset_features(dataset)
        self.fps = _dataset_fps(dataset)
        names = None
        st = self.features.get("observation.state") or {}
        if isinstance(st, dict) and isinstance(st.get("names"), list):
            names = [str(n) for n in st["names"]]
        self.capture = LiveEpisodeCapture(self.features, self.fps)
        self.monitor = StreamingMonitor(
            fps=self.fps, joint_names=names, th=session.supervisor.th, gripper_names=session.supervisor.grippers,
        )
        self.take_start = time.perf_counter()
        self.pending: tuple[EpisodeSummary, str] | None = None
        self.unwrap: Callable[[], None] = lambda: None
        self.reset()

    def reset(self) -> None:
        self.capture.reset()
        self.monitor.reset(_dataset_episode_count(self.dataset))
        self.take_start = time.perf_counter()
        self.pending = None


class RecordSession:
    """Audits each LeRobot take from memory and asks keep / re-record / discard before it is saved."""

    def __init__(
        self,
        supervisor: LiveSupervisor,
        ui: OperatorUI | None = None,
        on_result: Callable[[EpisodeSummary, str], None] | None = None,
    ) -> None:
        self.supervisor = supervisor
        self.ui = ui
        self.on_result = on_result
        self.attached: list[_Attached] = []
        self.takes = 0
        self.frames_seen = 0

    def _state(self, dataset: Any) -> _Attached | None:
        for a in self.attached:
            if a.dataset is dataset:
                return a
        return None

    # -- wiring ---------------------------------------------------------------------------
    def attach(self, dataset: Any, events: dict[str, Any] | None = None) -> Callable[[], None]:
        """Wrap add_frame / save_episode / clear_episode_buffer on one dataset instance."""
        existing = self._state(dataset)
        if existing is not None:
            return existing.unwrap
        st = _Attached(dataset, self)
        self.attached.append(st)
        orig_add = getattr(dataset, "add_frame", None)
        orig_save = dataset.save_episode
        orig_clear = getattr(dataset, "clear_episode_buffer", None)

        if orig_add is not None:
            def add_frame(frame: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
                res = orig_add(frame, *args, **kwargs)
                try:
                    self.frames_seen += 1
                    st.capture.push(frame)
                    state, action, cams = _extract_stream_frame(frame)
                    st.monitor.push_frame(t=time.perf_counter() - st.take_start, state=state, action=action, images=cams)
                except Exception as e:  # never break the recorder
                    print(f"lampic watch: live capture error: {e}", file=sys.stderr)
                return res
            dataset.add_frame = add_frame

        def save_episode(*args: Any, **kwargs: Any) -> Any:
            # A take that reached save_episode() without going through record_loop() (a custom
            # recording script): audit it now, still before it is written.
            if st.pending is None and st.capture.n > 0:
                decision = self.decide(dataset, events)
                if decision == RERECORD and events is None and orig_clear is not None:
                    orig_clear()
                    st.reset()
                    return None
            ep_idx = _dataset_episode_count(dataset)
            res = orig_save(*args, **kwargs)
            if st.pending is not None:
                summary, decision = st.pending
                summary.dataset_episode = ep_idx
                if decision == DISCARD:
                    self.supervisor.discarded_dataset_episodes.append(ep_idx)
            st.reset()
            return res
        dataset.save_episode = save_episode

        if orig_clear is not None:
            def clear_episode_buffer(*args: Any, **kwargs: Any) -> Any:
                res = orig_clear(*args, **kwargs)
                st.reset()
                return res
            dataset.clear_episode_buffer = clear_episode_buffer

        root = getattr(dataset, "root", None)
        if root is not None:
            self.supervisor.dataset_root = str(root)
        repo_id = getattr(dataset, "repo_id", None) or getattr(getattr(dataset, "meta", None), "repo_id", None)
        if repo_id:
            self.supervisor.repo_id = str(repo_id)

        def unwrap() -> None:
            for name, fn in (("add_frame", orig_add), ("save_episode", orig_save), ("clear_episode_buffer", orig_clear)):
                if fn is not None:
                    try:
                        delattr(dataset, name)
                    except AttributeError:
                        setattr(dataset, name, fn)
            if st in self.attached:
                self.attached.remove(st)

        st.unwrap = unwrap
        return unwrap

    # -- the decision ---------------------------------------------------------------------
    def decide(self, dataset: Any, events: dict[str, Any] | None = None) -> str | None:
        """Audit the buffered take, show the panel and ask keep / re-record / discard.

        With an ``events`` dict (lerobot-record's), re-record sets ``events["rerecord_episode"]``
        so the recorder clears the buffer and records the take again.
        """
        st = self._state(dataset)
        if st is None or st.capture.n == 0:
            return None
        if events is not None and events.get("rerecord_episode"):
            return None  # the operator already chose re-record on the recorder's own keys
        ep_idx = _dataset_episode_count(dataset)
        ep = st.capture.to_episode(ep_idx)
        meta = getattr(dataset, "meta", None)
        info = getattr(meta, "info", None)
        version = str(info.get("codebase_version", "live")) if isinstance(info, dict) else "live"
        summary = self.supervisor.audit_episode(
            ep,
            fmt="lerobot",
            version=version,
            robot_type=getattr(meta, "robot_type", None) if meta is not None else None,
            features=st.features,
            label=f"take {self.takes}",
            stream_findings=list(st.monitor.findings),
        )
        self.takes += 1
        exit_early = events.get("exit_early") if events is not None else None
        if self.ui is not None:
            self.ui.show_episode(self.supervisor, summary)
            decision = self.ui.ask_decision(summary)
        else:
            decision = DISCARD if summary.verdict == "fail" else KEEP
        self.supervisor.record_decision(summary, decision)
        if events is not None:
            # Typing r/n/q at our prompt can also reach lerobot's global key listener; our
            # prompt's answer wins.
            events["exit_early"] = exit_early
            events["rerecord_episode"] = decision == RERECORD
        st.pending = (summary, decision)
        if self.on_result is not None:
            self.on_result(summary, decision)
        return decision


def wrap_lerobot_dataset(
    dataset: Any,
    supervisor: LiveSupervisor,
    ui: OperatorUI | None = None,
    events: dict[str, Any] | None = None,
    on_result: Callable[[EpisodeSummary, str], None] | None = None,
) -> Callable[[], None]:
    """Attach live lampic auditing to one LeRobotDataset in write mode.

    For a custom recording loop: call ``dataset.save_episode()`` as usual and each take is
    audited from memory just before it is written. Re-record then clears the buffer and skips
    the save (or, if you pass your ``events`` dict, sets ``events["rerecord_episode"]`` and
    leaves the buffer to you). Returns ``unwrap()``.
    """
    session = RecordSession(supervisor, ui=ui, on_result=on_result)
    return session.attach(dataset, events=events)


def install_lerobot_record_hooks(session: RecordSession) -> Callable[[], None]:
    """Hook lerobot-record in this process; returns a function that undoes it."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset  # type: ignore[import-not-found]
    from lerobot.scripts import lerobot_record  # type: ignore[import-not-found]

    undo: list[Callable[[], None]] = []
    for name in ("create", "resume"):
        raw = LeRobotDataset.__dict__.get(name)
        if not isinstance(raw, classmethod):
            continue
        fn = raw.__func__

        def make(fn: Callable[..., Any]) -> classmethod:
            @functools.wraps(fn)
            def wrapper(cls: type, *args: Any, **kwargs: Any) -> Any:
                obj = fn(cls, *args, **kwargs)
                session.attach(obj)
                return obj
            return classmethod(wrapper)

        setattr(LeRobotDataset, name, make(fn))
        undo.append(lambda name=name, raw=raw: setattr(LeRobotDataset, name, raw))

    orig_loop = lerobot_record.record_loop

    @functools.wraps(orig_loop)
    def record_loop(*args: Any, **kwargs: Any) -> Any:
        res = orig_loop(*args, **kwargs)
        dataset = kwargs.get("dataset")
        events = kwargs.get("events", args[1] if len(args) > 1 else None)
        if dataset is not None:
            session.decide(dataset, events)
        return res

    lerobot_record.record_loop = record_loop
    undo.append(lambda: setattr(lerobot_record, "record_loop", orig_loop))

    def uninstall() -> None:
        for u in reversed(undo):
            u()

    return uninstall


def _discover_lerobot_episodes(root: str) -> list[int]:
    """Return sorted episode indices currently present on disk in a LeRobot dataset."""
    info_path = os.path.join(root, "meta", "info.json")
    if not os.path.isfile(info_path):
        return []
    try:
        with open(info_path, encoding="utf-8") as f:
            info = json.load(f)
    except Exception:
        return []

    # v2.x: one parquet per episode under data/chunk-*/episode_*.parquet
    ep_files = glob.glob(os.path.join(root, "data", "chunk-*", "episode_*.parquet"))
    if ep_files:
        ids = []
        for p in ep_files:
            m = _EP_PARQUET_RE.search(os.path.basename(p))
            if m:
                ids.append(int(m.group(1)))
        return sorted(set(ids))

    # v3.0: episode count in meta/info.json once meta/episodes parquet exists
    total = int(info.get("total_episodes") or 0)
    if total > 0 and glob.glob(os.path.join(root, "meta", "episodes", "*", "*.parquet")):
        return list(range(total))
    return []


def _lerobot_episode_files(root: str, ep_idx: int) -> list[str]:
    """Return existing data and video files for a LeRobot episode (for stability checks)."""
    tag = f"episode_{ep_idx:06d}"
    files = glob.glob(os.path.join(root, "data", "chunk-*", f"{tag}.parquet"))
    files.extend(glob.glob(os.path.join(root, "videos", "chunk-*", "*", f"{tag}.mp4")))
    files.extend(glob.glob(os.path.join(root, "videos", "*", "chunk-*", f"{tag}.mp4")))
    return files


def _wait_stable(paths: list[str], settle_s: float) -> bool:
    """Wait until all paths exist and their sizes stop changing for settle_s."""
    if not paths:
        return True
    if settle_s <= 0:
        return all(os.path.isfile(p) for p in paths)
    try:
        s1 = [os.path.getsize(p) for p in paths]
    except OSError:
        return False
    time.sleep(settle_s)
    try:
        s2 = [os.path.getsize(p) for p in paths]
    except OSError:
        return False
    return s1 == s2 and all(sz > 0 for sz in s2)


_V3_FOLDER_NOTE = (
    "lampic watch: this is a LeRobot v3 dataset. While lerobot-record is writing it, the data file "
    "stays open and episode metadata is flushed in batches (10 episodes by default), so folder mode "
    "only sees episodes in batches or after the recorder finishes, and cannot ask for a re-record. "
    "For a decision after every take, run `lampic watch --record -- <lerobot-record args>`."
)


def _lerobot_version(root: str) -> str:
    try:
        with open(os.path.join(root, "meta", "info.json"), encoding="utf-8") as f:
            return str(json.load(f).get("codebase_version", ""))
    except Exception:
        return ""


def watch_folder(
    root: str,
    supervisor: LiveSupervisor,
    ui: OperatorUI | None = None,
    poll_s: float = 0.4,
    settle_s: float = 0.2,
    stop_event: threading.Event | None = None,
    max_episodes: int | None = None,
    idle_timeout_s: float | None = None,
    state_topic: str | None = None,
    action_topic: str | None = None,
    time_source: str = "log",
    on_result: Callable[[EpisodeSummary, str], None] | None = None,
) -> list[EpisodeSummary]:
    """Poll a directory for new LeRobot episodes or .mcap files and audit each live."""
    seen_lerobot: set[int] = set()
    seen_mcap: set[str] = set()
    mcap_idx = 0
    last_activity = time.monotonic()
    v3_noted = False

    try:
        while True:
            if stop_event is not None and stop_event.is_set():
                break
            if max_episodes is not None and len(supervisor.records) >= max_episodes:
                break

            found_new = False

            if os.path.isdir(root) and is_lerobot(root):
                if not v3_noted and _lerobot_version(root).startswith("v3"):
                    v3_noted = True
                    print(_V3_FOLDER_NOTE, file=sys.stderr)
                for ep_idx in _discover_lerobot_episodes(root):
                    if ep_idx in seen_lerobot:
                        continue
                    files = _lerobot_episode_files(root, ep_idx)
                    if files and not _wait_stable(files, settle_s):
                        continue
                    try:
                        ds = load_lerobot(root, episodes=[ep_idx])
                    except Exception as ex:
                        seen_lerobot.add(ep_idx)
                        found_new = True
                        last_activity = time.monotonic()
                        summary = supervisor.record_load_failure(ep_idx, str(ex))
                        if ui is not None:
                            ui.show_episode(supervisor, summary)
                        supervisor.record_decision(summary, DISCARD)
                        if on_result is not None:
                            on_result(summary, DISCARD)
                        continue
                    if not ds.episodes:
                        seen_lerobot.add(ep_idx)
                        if ds.load_findings:
                            found_new = True
                            last_activity = time.monotonic()
                            err_msg = "; ".join(f.message for f in ds.load_findings)
                            summary = supervisor.record_load_failure(ep_idx, err_msg)
                            if ui is not None:
                                ui.show_episode(supervisor, summary)
                            supervisor.record_decision(summary, DISCARD)
                            if on_result is not None:
                                on_result(summary, DISCARD)
                        continue
                    seen_lerobot.add(ep_idx)
                    found_new = True
                    last_activity = time.monotonic()
                    summary = supervisor.audit_episode(
                        ds.episodes[0],
                        fmt=ds.fmt,
                        version=ds.version,
                        robot_type=ds.robot_type,
                        features=ds.features,
                        load_findings=ds.load_findings,
                    )
                    if ui is not None:
                        ui.show_episode(supervisor, summary)
                        decision = ui.ask_decision(summary)
                    else:
                        decision = DISCARD if summary.verdict == "fail" else KEEP
                    supervisor.record_decision(summary, decision)
                    if on_result is not None:
                        on_result(summary, decision)
                    if max_episodes is not None and len(supervisor.records) >= max_episodes:
                        break

            elif os.path.isdir(root):
                mcap_files = sorted(glob.glob(os.path.join(root, "**", "*.mcap"), recursive=True))
                for p in mcap_files:
                    if p in seen_mcap:
                        continue
                    if not _wait_stable([p], settle_s):
                        continue
                    try:
                        ds = load_mcap(
                            p,
                            state_topic=state_topic,
                            action_topic=action_topic,
                            time_source=time_source,
                        )
                    except Exception as ex:
                        seen_mcap.add(p)
                        found_new = True
                        last_activity = time.monotonic()
                        summary = supervisor.record_load_failure(mcap_idx, str(ex), label=os.path.basename(p))
                        mcap_idx += 1
                        if ui is not None:
                            ui.show_episode(supervisor, summary)
                        supervisor.record_decision(summary, DISCARD)
                        if on_result is not None:
                            on_result(summary, DISCARD)
                        continue
                    if not ds.episodes:
                        seen_mcap.add(p)
                        if ds.load_findings:
                            found_new = True
                            last_activity = time.monotonic()
                            err_msg = "; ".join(f.message for f in ds.load_findings)
                            summary = supervisor.record_load_failure(mcap_idx, err_msg, label=os.path.basename(p))
                            mcap_idx += 1
                            if ui is not None:
                                ui.show_episode(supervisor, summary)
                            supervisor.record_decision(summary, DISCARD)
                            if on_result is not None:
                                on_result(summary, DISCARD)
                        continue
                    seen_mcap.add(p)
                    found_new = True
                    last_activity = time.monotonic()
                    ep = ds.episodes[0]
                    old_idx = ep.index
                    ep.index = mcap_idx
                    for f in ep.load_findings:
                        if f.episode == old_idx:
                            f.episode = mcap_idx
                    for f in ds.load_findings:
                        if f.episode == old_idx:
                            f.episode = mcap_idx
                    mcap_idx += 1
                    summary = supervisor.audit_episode(
                        ep,
                        fmt=ds.fmt,
                        version=ds.version,
                        robot_type=ds.robot_type,
                        features=ds.features,
                        label=os.path.basename(p),
                        load_findings=ds.load_findings,
                    )
                    if ui is not None:
                        ui.show_episode(supervisor, summary)
                        decision = ui.ask_decision(summary)
                    else:
                        decision = DISCARD if summary.verdict == "fail" else KEEP
                    supervisor.record_decision(summary, decision)
                    if on_result is not None:
                        on_result(summary, decision)
                    if max_episodes is not None and len(supervisor.records) >= max_episodes:
                        break

            if max_episodes is not None and len(supervisor.records) >= max_episodes:
                break
            if idle_timeout_s is not None and (time.monotonic() - last_activity) >= idle_timeout_s:
                break
            if not found_new:
                time.sleep(poll_s)
    except KeyboardInterrupt:
        pass

    return list(supervisor.records)


def _extract_record_root(record_args: list[str]) -> str | None:
    for i, arg in enumerate(record_args):
        if arg.startswith("--dataset.root="):
            return arg.split("=", 1)[1]
        if arg == "--dataset.root" and i + 1 < len(record_args):
            return record_args[i + 1]
    return None




def run_lerobot_record_wrapped(
    record_args: list[str],
    supervisor: LiveSupervisor,
    ui: OperatorUI | None = None,
    poll_s: float = 0.4,
    executable: str = "lerobot-record",
) -> int:
    """Run ``lerobot-record`` with live lampic episode supervision.

    If ``lerobot`` is importable in this Python environment, runs lerobot-record in-process and
    hooks it (see the module docstring). Otherwise launches ``lerobot-record`` as a subprocess
    and watches its ``--dataset.root`` folder, which only sees episodes once they are on disk.
    """
    try:
        from lerobot.scripts import lerobot_record  # type: ignore[import-not-found]
    except Exception:
        root = _extract_record_root(record_args)
        if not root:
            raise RuntimeError(
                "lerobot is not installed in this Python environment; pass --dataset.root=<dir> "
                "so lampic can watch the output folder alongside the lerobot-record subprocess."
            ) from None
        print(
            "lampic watch: lerobot is not importable here, so lerobot-record runs as a subprocess and "
            "lampic can only watch its folder. Keep/re-record cannot reach the recorder in this mode, "
            "and LeRobot v3 datasets only show episodes once their metadata is flushed. Install lampic "
            "into the same environment as lerobot for per-take decisions.",
            file=sys.stderr,
        )
        stop_ev = threading.Event()
        watcher = threading.Thread(
            target=watch_folder,
            kwargs={"root": root, "supervisor": supervisor, "ui": ui, "poll_s": poll_s, "stop_event": stop_ev},
            daemon=True,
        )
        watcher.start()
        try:
            proc = subprocess.run([executable, *record_args], check=False)
            return int(proc.returncode)
        finally:
            time.sleep(max(poll_s * 1.5, 0.3))
            stop_ev.set()
            watcher.join(timeout=5.0)

    session = RecordSession(supervisor, ui=ui)
    uninstall = install_lerobot_record_hooks(session)
    old_argv = sys.argv
    sys.argv = [executable, *record_args]
    try:
        lerobot_record.main()
    finally:
        sys.argv = old_argv
        uninstall()
    if session.frames_seen and not supervisor.records:
        print("lampic watch: frames were recorded but no take was audited", file=sys.stderr)
        return 1
    if not session.attached and not supervisor.records:
        print("lampic watch: lerobot-record never created a dataset, so nothing was audited", file=sys.stderr)
    return 0
