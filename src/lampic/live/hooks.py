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
  shift report with the ``lerobot-edit-dataset`` command that makes a copy
  without it.
"""

from __future__ import annotations

import contextlib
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
from dataclasses import dataclass, replace
from typing import Any

import cv2
import numpy as np

from ..loaders.lerobot import NON_SIGNAL, _names, is_lerobot, load_lerobot
from ..loaders.mcap_loader import load_mcap
from ..schema import Dataset, Episode, VideoRef
from ..video_decode import THUMB_H, THUMB_W, close_videos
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
        act = self.features.get("action") or {}
        told = [str(n) for n in act["names"]] if isinstance(act, dict) and isinstance(act.get("names"), list) else None
        self.capture = LiveEpisodeCapture(self.features, self.fps)
        self.monitor = StreamingMonitor(
            fps=self.fps, joint_names=names, th=session.supervisor.th, gripper_names=session.supervisor.grippers,
            action_names=told,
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
        exit_early = events.get("exit_early") if events is not None else None
        noted = len(self.supervisor.records)
        try:
            summary, decision = self._judge(st)
        except Exception as e:  # noqa: BLE001  the operator's recording matters more than its check
            why = f"{type(e).__name__}: {e}"
            print(f"lampic watch: a fault in Lampic, so this take is kept ({why})", file=sys.stderr)
            summary, decision = next(iter(self.supervisor.records[noted:]), None), KEEP
            if summary is None:
                summary = self.supervisor.record_unchecked(_dataset_episode_count(dataset), st.capture.n / st.fps,
                                                           st.fps, why, label=f"take {self.takes}")
        self.takes += 1
        if events is not None:
            # Typing r/n/q at our prompt can also reach lerobot's global key listener; our
            # prompt's answer wins.
            events["exit_early"] = exit_early
            events["rerecord_episode"] = decision == RERECORD
        st.pending = (summary, decision)
        if self.on_result is not None:
            self.on_result(summary, decision)
        return decision

    def _judge(self, st: _Attached) -> tuple[EpisodeSummary, str]:
        dataset = st.dataset
        ep = st.capture.to_episode(_dataset_episode_count(dataset))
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
        if self.ui is not None:
            self.ui.show_episode(self.supervisor, summary)
            decision = self.ui.ask_decision(summary)
        else:
            decision = DISCARD if summary.verdict == "fail" else KEEP
        self.supervisor.record_decision(summary, decision)
        return summary, decision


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


MCAP_END = b"\x89MCAP0\r\n"       # the last bytes of every finished .mcap file
PARQUET_END = b"PAR1"
STALLED_S = 30.0                # an unfinished take that hasn't grown for this long: the recorder died
STALLED_BEFORE_S = 5.0          # ... and when a newer take is there already


@dataclass
class _Take:
    """One recording in a watched folder."""
    key: int | str                          # its episode number (LeRobot) or path (MCAP)
    files: list[str]
    finished: Callable[[], bool]            # does it say of itself that it is complete?
    load: Callable[[], Dataset]
    label: str | None = None
    pauses: bool = False                    # its files may stay open and unchanged for as long as someone records


def _ends_with(path: str, mark: bytes) -> bool:
    try:
        with open(path, "rb") as f:
            size = f.seek(0, os.SEEK_END)
            f.seek(max(0, size - len(mark)))
            return size >= 2 * len(mark) and f.read() == mark              # files also begin with these bytes
    except OSError:
        return False


def _mcap_takes(root: str, **options: Any) -> list[_Take]:
    return [_Take(key=p, files=[p], label=os.path.basename(p), finished=functools.partial(_ends_with, p, MCAP_END),
                  load=functools.partial(load_mcap, p, **options))
            for p in sorted(glob.glob(os.path.join(root, "**", "*.mcap"), recursive=True))]


class _MetaFolder:
    """What a LeRobot dataset that is still being recorded says about itself, in meta/.

    Windows refuses to replace a file that anyone has open, so a look at the wrong moment could stop a recorder
    that writes a new copy and swaps it in. A file is opened only after it has changed and then stayed as it is for
    SETTLE_S. Whether it changed is read from the folder's listing, which opens nothing.
    """

    def __init__(self, root: str, settle_s: float) -> None:
        self.folder = os.path.join(root, "meta")
        self.settle_s = settle_s
        self._seen: dict[str, tuple[tuple[int, int], float]] = {}     # file -> its time and size, and since when
        self._read: dict[str, tuple[tuple[int, int], Any]] = {}       # file -> the same of what was read, and that
        self.shared = _SharedFiles(root)

    def info(self) -> dict:
        """meta/info.json, or {} while there is none to read."""
        found = self._load("info.json", json.loads, {})
        return found if isinstance(found, dict) else {}

    def listed(self) -> set[int]:
        """The episodes in meta/episodes.jsonl. LeRobot 2.x adds a take there last, after its videos are encoded."""
        return self._load("episodes.jsonl", _episode_numbers, set())

    def _load(self, name: str, parse: Callable[[str], Any], nothing: Any) -> Any:
        stamp, value = self._read.get(name, (None, nothing))
        now = self._stamp(name)
        if now is None or now == stamp:
            return value
        before, since = self._seen.get(name, (None, 0.0))
        if now != before:
            since = time.monotonic()
            self._seen[name] = (now, since)
        if time.monotonic() - since < self.settle_s:
            return value
        try:
            with open(os.path.join(self.folder, name), encoding="utf-8") as f:
                value = parse(f.read())
        except OSError:                               # look again at the next poll
            return value
        except ValueError:                            # half written: it will change once more
            pass
        self._read[name] = (now, value)
        return value

    def _stamp(self, name: str) -> tuple[int, int] | None:
        try:
            with os.scandir(self.folder) as entries:
                for e in entries:
                    if e.name == name:
                        st = e.stat()
                        return st.st_mtime_ns, st.st_size
        except OSError:
            pass
        return None


class _SharedFiles:
    """The parquet files of a LeRobot v3 dataset, which hold many episodes each.

    A recorder keeps them open until the recording ends. Before that they have no footer, so nobody can read them.
    """

    def __init__(self, root: str) -> None:
        self.root = root
        self.changed = time.monotonic()               # when a take was last added
        self._files: dict[str, tuple[int, int]] = {}
        self._closed: dict[str, tuple[int, int]] = {}

    def closed(self, settle_s: float) -> bool:
        """Is the recorder done with all of them?"""
        episodes = glob.glob(os.path.join(self.root, "meta", "episodes", "*", "*.parquet"))
        files = {}
        with contextlib.suppress(OSError):
            for p in [os.path.join(self.root, "meta", "info.json"), *episodes,
                      *glob.glob(os.path.join(self.root, "data", "*", "*.parquet"))]:
                st = os.stat(p)
                files[p] = st.st_mtime_ns, st.st_size
        if files != self._files:
            self._files, self.changed = files, time.monotonic()
        if not episodes or time.monotonic() - self.changed < settle_s:
            return False
        for p, stamp in files.items():
            if p.endswith(".parquet") and self._closed.get(p) != stamp:
                if not _ends_with(p, PARQUET_END):
                    return False
                self._closed[p] = stamp
        return True


def _episode_numbers(text: str) -> set[int]:
    out = set()
    for line in text.splitlines():
        with contextlib.suppress(ValueError, KeyError, TypeError):      # the last line may be half written
            out.add(int(json.loads(line)["episode_index"]))
    return out


def _lerobot_takes(root: str, meta: _MetaFolder) -> list[_Take]:
    info = meta.info()
    if not info:
        return []

    def take(i: int, files: list[str], finished: bool) -> _Take:
        return _Take(key=i, files=files, finished=lambda: finished,
                     load=functools.partial(load_lerobot, root, episodes=[i]))

    # v2.x: files of its own for every episode
    parquet = {int(m[1]): p for p in glob.glob(os.path.join(root, "data", "chunk-*", "episode_*.parquet"))
               if (m := _EP_PARQUET_RE.search(p))}
    if parquet:
        listed = meta.listed()
        cameras = sum(isinstance(v, dict) and v.get("dtype") == "video" for v in (info.get("features") or {}).values())
        videos: dict[int, list[str]] = {}
        for p in glob.glob(os.path.join(root, "videos", "*", "*", "episode_*.mp4")):
            if m := re.search(r"episode_(\d+)\.mp4$", p):
                videos.setdefault(int(m[1]), []).append(p)
        return [take(i, [p, *videos.get(i, [])], i in listed and len(videos.get(i, [])) >= cameras)
                for i, p in sorted(parquet.items())]

    # v3.0: many episodes in one file, there to read once the recorder has closed it
    if str(info.get("codebase_version", "")).startswith("v3"):
        closed = meta.shared.closed(meta.settle_s)
        return [replace(take(i, [], closed), pauses=True) for i in range(int(info.get("total_episodes") or 0))]
    return []


class _Patience:
    """Decides when a take is ready to be read."""

    def __init__(self, settle_s: float) -> None:
        self.settle_s = settle_s
        self.last_change = time.monotonic()                          # of any take
        self._sizes: dict[int | str, tuple[list[int], float]] = {}   # take -> its file sizes, and since when

    def ready(self, take: _Take, newer: bool) -> bool:
        """NEWER: a later take exists."""
        now = time.monotonic()
        try:
            sizes = [os.path.getsize(p) for p in take.files]
        except OSError:
            return False
        before, since = self._sizes.get(take.key, (None, now))
        if sizes != before:
            since = self.last_change = now
            self._sizes[take.key] = (sizes, since)
        still = now - since
        if all(sizes) and take.finished():
            return still >= self.settle_s
        return not take.pauses and still >= (STALLED_BEFORE_S if newer else STALLED_S)


_V3_FOLDER_NOTE = (
    "lampic watch: this is a LeRobot v3 dataset. lerobot-record keeps its files open until the recording "
    "ends, so folder mode checks the takes after that, and cannot ask for a re-record. "
    "For a decision after every take, run `lampic watch --record -- <lerobot-record args>`."
)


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
    seen: set[int | str] = set()
    patience = _Patience(settle_s)
    meta: _MetaFolder | None = None                   # set once the folder holds a LeRobot dataset
    v3_noted = False
    n_mcap = 0

    def full() -> bool:
        return max_episodes is not None and len(supervisor.records) >= max_episodes

    def judge(take: _Take) -> None:
        nonlocal n_mcap
        seen.add(take.key)
        if isinstance(take.key, int):
            number = take.key
        else:
            number, n_mcap = n_mcap, n_mcap + 1       # each .mcap file calls its own episode 0
        summary = _audit_take(supervisor, take, number)
        close_videos()                                # a bad take can be deleted or recorded again right away
        decision = DISCARD if summary.verdict == "fail" else KEEP
        if ui is not None:
            ui.show_episode(supervisor, summary)
            if summary.fps:                           # there is something to keep
                decision = ui.ask_decision(summary)
        supervisor.record_decision(summary, decision)
        if on_result is not None:
            on_result(summary, decision)

    waiting: list[_Take] = []
    try:
        while not full():
            ending = stop_event is not None and stop_event.is_set()    # the recorder is done: one last look
            takes: list[_Take] = []
            if meta is None and is_lerobot(root):
                meta = _MetaFolder(root, settle_s)
            if meta is not None:
                if ending:
                    meta.settle_s = 0.0               # nobody writes any more
                if not v3_noted and str(meta.info().get("codebase_version", "")).startswith("v3"):
                    v3_noted = True
                    print(_V3_FOLDER_NOTE, file=sys.stderr)
                takes = _lerobot_takes(root, meta)
                patience.last_change = max(patience.last_change, meta.shared.changed)
            elif os.path.isdir(root):
                takes = _mcap_takes(root, state_topic=state_topic, action_topic=action_topic, time_source=time_source)
            waiting = []
            for i, take in enumerate(takes):
                if take.key in seen or full():
                    continue
                if ending or patience.ready(take, newer=i + 1 < len(takes)):
                    judge(take)
                    patience.last_change = time.monotonic()
                else:
                    waiting.append(take)
            if ending:
                break
            if idle_timeout_s is not None and time.monotonic() - patience.last_change >= idle_timeout_s:
                for take in waiting:                  # nothing grew all that time, so these never will
                    if not take.pauses:
                        judge(take)
                waiting = [t for t in waiting if t.pauses]
                break
            time.sleep(poll_s)
    except KeyboardInterrupt:
        pass
    if waiting and not full():
        names = ", ".join(str(t.label or f"episode {t.key}") for t in waiting[:10])
        more = f" and {len(waiting) - 10} more" if len(waiting) > 10 else ""
        then = f". Once the recorder is done, run `lampic audit {root}`" if waiting[0].pauses else ""
        print(f"lampic watch: still being written when the watch ended, and not checked: {names}{more}{then}",
              file=sys.stderr)
    return list(supervisor.records)


def _audit_take(supervisor: LiveSupervisor, take: _Take, number: int) -> EpisodeSummary:
    """Load one take and check it as episode NUMBER. A take that can't be read is a failed one."""
    try:
        ds = take.load()
    except Exception as e:  # noqa: BLE001  whatever is wrong with the file, the shift goes on
        why = str(e) or type(e).__name__
        return supervisor.record_load_failure(number, why if take.finished() else f"it was never finished ({why})",
                                              label=take.label)
    if not ds.episodes:
        why = "; ".join(f.message for f in ds.load_findings) or (
            "it is empty or was never finished" if not take.finished() else "it holds no episode")
        return supervisor.record_load_failure(number, why, label=take.label)
    ep = ds.episodes[0]
    for f in [*ep.load_findings, *ds.load_findings]:
        if f.episode == ep.index:
            f.episode = number
    ep.index = number
    try:
        return supervisor.audit_episode(ep, fmt=ds.fmt, version=ds.version, robot_type=ds.robot_type,
                                        features=ds.features, label=take.label, load_findings=ds.load_findings)
    except Exception as e:  # noqa: BLE001
        return supervisor.record_unchecked(number, ep.length / ep.fps, ep.fps, f"{type(e).__name__}: {e}", take.label)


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
            "and the takes of a LeRobot v3 dataset are only checked after the recording ends. Install lampic "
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
            stop_ev.set()
            watcher.join()          # it still reads the takes that came last, and may be asking about one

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
