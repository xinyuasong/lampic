"""Export clean (non-quarantined) episodes from any supported dataset to LeRobot v3.0.

Writes:
  meta/info.json
  meta/stats.json                          (recomputed over kept episodes only)
  meta/tasks.parquet
  meta/episodes/chunk-000/file-000.parquet (contiguous episode_index, row ranges, video timestamps)
  meta/lampic_export.json                  (provenance: old -> new episode mapping)
  data/chunk-{c:03d}/file-{f:03d}.parquet
  videos/{video_key}/chunk-{c:03d}/file-{f:03d}.mp4

Row k of an episode is written at k / fps seconds, and picture k of its video too: LeRobot finds a row's
picture by that time. Which picture belongs to row k comes from the source's own clocks.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import stat
import sys
import time
from collections.abc import Iterable, Iterator
from fractions import Fraction
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import __version__
from ._paths import inside, same_or_nested, stays_below
from .schema import Dataset, Episode, VideoRef

_SAFE_CAM_RE = re.compile(r"[^A-Za-z0-9_.-]+")
_CAM_PREFIX = "observation.images."
_NOT_IN_A_FOLDER_NAME = re.compile(r'[/\\:*?"<>|\x00-\x1f]')
_QUANTILES = {"q01": 0.01, "q10": 0.10, "q50": 0.50, "q90": 0.90, "q99": 0.99}
MANIFEST = "lampic_export.json"


def _note(msg: str) -> None:
    print(f"lampic export: {msg}", file=sys.stderr)


# ------------------------------------------------------------------ camera names

def normalize_video_key(key: str, fmt: str = "") -> str:
    """The camera's name in the export. It is also a folder name there, so it can't hold a path. FMT: the source's
    format. A LeRobot camera keeps its name ('observation.image'), because a policy looks its cameras up by name."""
    if fmt == "lerobot" and not key.startswith(_CAM_PREFIX) and key.strip(". "):
        return _NOT_IN_A_FOLDER_NAME.sub("_", key)
    if key.startswith(_CAM_PREFIX):
        s = _NOT_IN_A_FOLDER_NAME.sub("_", key[len(_CAM_PREFIX):])
        return _CAM_PREFIX + (s if s.strip(". ") else "camera")
    s = key.strip("/").replace("/", "_")
    s = _SAFE_CAM_RE.sub("_", s).strip("_")
    return f"observation.images.{s or 'camera'}"


def camera_names(keys: Iterable[str], fmt: str = "") -> dict[str, str]:
    """{camera name in the source: name in the export}. No two get the same folder, also on a disk that ignores
    capitals (Windows, Mac): the second of 'wrist/left' and 'wrist_left' becomes 'wrist_left_2'."""
    out: dict[str, str] = {}
    taken: set[str] = set()
    # names that need no change go first, so that they keep their name
    for key in sorted(dict.fromkeys(keys), key=lambda k: normalize_video_key(k, fmt) != k):
        base = name = normalize_video_key(key, fmt)
        i = 2
        while name.casefold() in taken:
            name, i = f"{base}_{i}", i + 1
        taken.add(name.casefold())
        out[key] = name
    return out


# ------------------------------------------------------------------ pictures

def _mp4_window(ref: VideoRef, fps: float) -> tuple[float, float]:
    half = 0.5 / fps
    return ref.from_ts - half, (ref.to_ts - half) if ref.to_ts is not None else float("inf")


def _mp4_times(ref: VideoRef, fps: float) -> list[float]:
    """When each picture of this episode is shown (seconds on the episode clock), without decoding any."""
    from .loaders.webdataset_loader import open_video

    start, end = _mp4_window(ref, fps)
    out = []
    with open_video(ref.path) as c:
        s = c.streams.video[0]
        tb = float(s.time_base)
        c.seek(max(0, int((ref.from_ts - 1.0) / tb)), stream=s, backward=True, any_frame=False)
        for p in c.demux(s):
            if p.pts is None:
                continue
            t = p.pts * tb
            if t > end + 2.0:      # packets come in decoding order, a few frames away from showing order
                break
            if start <= t < end:
                out.append(t - ref.from_ts)
    return sorted(out)


def _pictures(ref: VideoRef, fps: float) -> Iterator[tuple[float, np.ndarray]]:
    """Full-size RGB pictures of one camera in one episode, each with its time on the episode clock. One at a
    time: a minute of 1080p does not fit in memory."""
    import cv2

    from . import video_decode as vd

    if ref.kind == "mp4":
        from .loaders.webdataset_loader import open_video

        start, end = _mp4_window(ref, fps)
        with open_video(ref.path) as c:
            s = c.streams.video[0]
            s.codec_context.thread_type = "AUTO"
            tb = float(s.time_base)
            c.seek(max(0, int((ref.from_ts - 1.0) / tb)), stream=s, backward=True, any_frame=False)
            for frame in c.decode(s):
                if frame.pts is None or frame.pts * tb < start:
                    continue
                if frame.pts * tb >= end:
                    break
                yield frame.pts * tb - ref.from_ts, frame.to_ndarray(format="rgb24")
    elif ref.kind == "hdf5":
        import h5py

        with h5py.File(ref.path, "r") as f:
            ds = f[ref.dataset_path]
            times = ref.timestamps
            for i in range(int(ds.shape[0]) if ds.ndim else 0):
                rgb = vd.decode_hdf5_frame_rgb(ds[i], ndim=ds.ndim)
                if rgb is not None:
                    yield float(times[i]) if times is not None and i < len(times) else i / fps, rgb
    else:
        for t, b in ref.frames or []:
            img = cv2.imdecode(np.frombuffer(b, dtype=np.uint8), cv2.IMREAD_COLOR) if b else None
            if img is not None:
                yield t, cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _row_times(ref: VideoRef, ep: Episode, fps: float) -> tuple[np.ndarray, int]:
    """The time on this camera's clock that belongs to each row, and how many pictures the camera has."""
    if ref.kind == "mp4":
        shown = _mp4_times(ref, fps)
        if len(shown) == ep.length:      # one picture was recorded with each row
            return np.asarray(shown), len(shown)
        since = ep.t - ep.t[0]           # some datasets keep one clock running through all episodes
        own_clock = shown and abs(since[-1] - shown[-1]) < abs(ep.t[-1] - shown[-1])
        return since if own_clock else ep.t, len(shown)
    if ref.kind == "hdf5":
        import h5py

        with h5py.File(ref.path, "r") as f:
            return ep.t, int(f[ref.dataset_path].shape[0])
    return ep.t, len(ref.frames or [])


def _one_per_row(pictures: Iterator[tuple[float, np.ndarray]], row_t: np.ndarray) -> Iterator[np.ndarray]:
    """For every row the picture nearest in time (the earlier one when two are equally near)."""
    cur = next(pictures, None)
    if cur is None:
        return
    nxt = next(pictures, None)
    for t in np.maximum.accumulate(row_t):
        while nxt is not None and abs(nxt[0] - t) < abs(cur[0] - t) - 1e-6:
            cur, nxt = nxt, next(pictures, None)
        yield cur[1]


class _PixelStats:
    """Per-colour statistics of a camera in LeRobot's layout (shape [3, 1, 1], pixel values 0 to 1)."""

    def __init__(self) -> None:
        self.hist = np.zeros((3, 256), dtype=np.int64)
        self.pictures = 0

    def __iadd__(self, other: _PixelStats) -> _PixelStats:
        self.hist += other.hist
        self.pictures += other.pictures
        return self

    def add(self, rgb: np.ndarray) -> None:
        small = rgb[::4, ::4]
        for ch in range(3):
            self.hist[ch] += np.bincount(small[:, :, ch].reshape(-1), minlength=256)
        self.pictures += 1

    def doc(self) -> dict[str, Any]:
        x = np.arange(256) / 255.0
        n = self.hist.sum(axis=1)
        mean = self.hist @ x / n
        cum = np.cumsum(self.hist, axis=1)
        out = {
            "min": [x[np.nonzero(h)[0][0]] for h in self.hist],
            "max": [x[np.nonzero(h)[0][-1]] for h in self.hist],
            "mean": mean,
            "std": np.sqrt(np.maximum(self.hist @ x**2 / n - mean**2, 0.0)),
            **{k: [x[np.searchsorted(c, q * m)] for c, m in zip(cum, n, strict=True)] for k, q in _QUANTILES.items()},
        }
        return {**{k: [[[float(v)]] for v in vals] for k, vals in out.items()}, "count": [self.pictures]}


# AV1 with the settings of LeRobot's own recorder
_ENCODERS = {"h264": ("libx264", {"crf": "23", "g": "2"}), "av1": ("libsvtav1", {"crf": "30", "g": "2", "preset": "12"})}


def _keeps_av1(ds: Dataset, video_key: str) -> bool:
    """Is this camera's video AV1 in the LeRobot dataset DS? Then the export stays AV1, because LeRobot merges only
    datasets whose videos have the same codec. All others become H.264, which every player reads."""
    info = (ds.features or {}).get(video_key)
    said = {**(info.get("info") or {}), **(info.get("video_info") or {})} if isinstance(info, dict) else {}
    if ds.fmt != "lerobot" or str(said.get("video.codec")).lower() != "av1":
        return False
    import av

    try:
        av.codec.Codec(_ENCODERS["av1"][0], "w")
    except ValueError:       # av.codec.UnknownCodecError: this build of PyAV can't write it
        return False
    if "SVT_LOG" not in os.environ:            # errors only: it prints its settings for every file
        os.environ["SVT_LOG"] = "1"
        if os.name == "nt":                    # there it reads the settings of an older C library, which Python doesn't fill
            import ctypes

            with contextlib.suppress(OSError, AttributeError):
                ctypes.CDLL("msvcrt")._putenv(b"SVT_LOG=1")
    return True


class _VideoPacker:
    """Packs multiple episodes' frames for one camera into chunked LeRobot v3 MP4 files."""

    def __init__(self, out_dir: str, video_key: str, fps: float, chunk_size: int, max_frames_per_file: int,
                 av1: bool = False):
        self.out_dir = out_dir
        self.video_key = video_key
        self.codec = "av1" if av1 else "h264"
        self.fps = fps
        self.whole_fps = float(fps).is_integer()
        self.tick = Fraction(1, int(fps)) if self.whole_fps else Fraction(1, 90000)
        self.chunk_size = chunk_size
        self.max_frames_per_file = max_frames_per_file
        self.stats = _PixelStats()              # of all episodes
        self.episode_stats = _PixelStats()      # of the last one

        self.chunk_index = 0
        self.file_index = 0
        self.frame_offset = 0
        self.container = None
        self.stream = None
        self.width = 0
        self.height = 0

    def _open_new(self, width: int, height: int) -> None:
        import av

        self.width, self.height = max(2, width - width % 2), max(2, height - height % 2)
        if not stays_below(self.video_key):         # before anything asks the disk for it
            raise ValueError(f"camera name {self.video_key!r} points outside the export folder")
        path = os.path.join(self.out_dir, "videos", self.video_key,
                            f"chunk-{self.chunk_index:03d}", f"file-{self.file_index:03d}.mp4")
        if not inside(os.path.realpath(path), os.path.realpath(self.out_dir)):
            raise ValueError(f"camera name {self.video_key!r} points outside the export folder")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if min(self.width, self.height) < 64:      # the AV1 encoder takes no smaller picture
            self.codec = "h264"
        encoder, options = _ENCODERS[self.codec]
        self.container = av.open(path, "w")
        self.stream = s = self.container.add_stream(
            encoder, rate=int(self.fps) if self.whole_fps else Fraction(self.fps).limit_denominator(10000))
        s.time_base = self.tick
        s.width, s.height, s.pix_fmt = self.width, self.height, "yuv420p"
        s.options = dict(options)
        self.frame_offset = 0

    def append_episode(self, frames: Iterator[np.ndarray], n: int) -> dict[str, Any]:
        """Write the episode's N pictures and say where they are."""
        import av
        import cv2

        if self.container is not None and self.frame_offset and self.frame_offset + n > self.max_frames_per_file:
            self.close()
            self.file_index += 1
            if self.file_index >= self.chunk_size:
                self.chunk_index += 1
                self.file_index = 0
        start = self.frame_offset if self.container is not None else 0
        written = 0
        self.episode_stats = _PixelStats()
        for fr in frames:
            if self.container is None:
                self._open_new(fr.shape[1], fr.shape[0])
            if written % max(1, n // 50) == 0:
                self.episode_stats.add(fr)
            if fr.shape[:2] != (self.height, self.width):
                fr = cv2.resize(fr, (self.width, self.height), interpolation=cv2.INTER_AREA)
            vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(fr), format="rgb24")
            k = start + written
            vf.pts = k if self.whole_fps else round(k / (self.fps * self.tick))
            vf.time_base = self.tick
            self.container.mux(self.stream.encode(vf))
            written += 1
        if not written:
            raise ValueError(f"no decodable frames for camera {self.video_key}")
        self.stats += self.episode_stats
        self.frame_offset = start + written
        return {
            "chunk_index": self.chunk_index,
            "file_index": self.file_index,
            "from_timestamp": start / self.fps,
            "to_timestamp": self.frame_offset / self.fps,
        }

    def close(self) -> None:
        if self.container is not None:
            self.container.mux(self.stream.encode())
            self.container.close()
        self.container = self.stream = None


# ------------------------------------------------------------------ tables and statistics

def _tasks_table(tasks_ordered: list[str]) -> pa.Table:
    """meta/tasks.parquet as LeRobot writes it: a task_index column with the task
    text as the pandas index, so pd.read_parquet gives tasks.loc[text]."""
    t = pa.table({
        "task_index": pa.array(range(len(tasks_ordered)), type=pa.int64()),
        "task": pa.array(tasks_ordered, type=pa.string()),
    })
    meta = {
        "index_columns": ["task"],
        "column_indexes": [{"name": None, "field_name": None, "pandas_type": "unicode",
                            "numpy_type": "object", "metadata": {"encoding": "UTF-8"}}],
        "columns": [
            {"name": "task_index", "field_name": "task_index", "pandas_type": "int64",
             "numpy_type": "int64", "metadata": None},
            {"name": "task", "field_name": "task", "pandas_type": "unicode",
             "numpy_type": "object", "metadata": None},
        ],
        "attributes": {},
        "creator": {"library": "pyarrow", "version": pa.__version__},
        "pandas_version": "2.2.0",
    }
    return t.replace_schema_metadata({b"pandas": json.dumps(meta).encode()})


def _signal_column(mat: np.ndarray) -> pa.Array:
    x = mat.astype(np.float32)
    if x.shape[1] == 1:  # LeRobot stores shape-[1] features as plain numbers
        return pa.array(x[:, 0])
    offsets = np.arange(len(x) + 1, dtype=np.int32) * x.shape[1]
    return pa.ListArray.from_arrays(pa.array(offsets), pa.array(x.reshape(-1)))


def _stats(rows: np.ndarray) -> dict[str, list]:
    """Statistics of every column of ROWS in LeRobot's layout, without the values that aren't numbers."""
    out: dict[str, list] = {k: [] for k in ("min", "max", "mean", "std", *_QUANTILES)}
    for col in rows.astype(np.float64).T:
        fin = col[np.isfinite(col)]
        if not fin.size:
            fin = np.zeros(1)
        for k, v in (("min", fin.min()), ("max", fin.max()), ("mean", fin.mean()), ("std", fin.std()),
                     *zip(_QUANTILES, np.quantile(fin, list(_QUANTILES.values())), strict=True)):
            out[k].append(float(v))
    return {**out, "count": [len(rows)]}


def _write_json(path: str, doc: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, ensure_ascii=False)


# ------------------------------------------------------------------ the output folder

def _is_link(path: str) -> bool:
    """The folder itself is a link or a Windows junction. A link higher up in the path (such as /tmp on a Mac) is fine."""
    path = os.path.abspath(path)      # without a slash at the end, which would follow the link
    junction = getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", None)
    return os.path.islink(path) or (junction is not None
                                    and getattr(os.lstat(path), "st_reparse_tag", 0) == junction)


def _is_dataset(folder: str) -> bool:
    return any(os.path.isfile(os.path.join(folder, "meta", f)) for f in ("info.json", MANIFEST))


def check_out_dir(out_dir: str, ds: Dataset, source: str, overwrite: bool) -> bool:
    """See _check_out_dir. A single file may be exported next to itself, a dataset folder not into itself."""
    return _check_out_dir(out_dir, [source] if os.path.isfile(source) else [ds.root, source], overwrite)


def _check_out_dir(out_dir: str, sources: list[str], overwrite: bool) -> bool:
    """Raise if exporting to `out_dir` could harm other data. True when it holds files that the export replaces.
    Nothing is deleted here."""
    for src in sources:
        if src and "://" not in src and os.path.exists(src) and same_or_nested(out_dir, src):
            raise ValueError(f"refusing to export into {out_dir}: it is the source dataset or overlaps it. "
                             "Pick an output folder outside the source.")
    if os.path.lexists(out_dir) and not os.path.isdir(out_dir):
        raise ValueError(f"{out_dir} is a file or a broken link. Pick a folder.")
    if not os.path.isdir(out_dir) or not os.listdir(out_dir):
        return False
    if not overwrite:
        raise ValueError(f"{out_dir} is not empty. Pick a new folder, or pass --overwrite to replace it.")
    if _is_link(out_dir):
        raise ValueError(f"refusing to replace {out_dir}: it is a link to {os.path.realpath(out_dir)}, and "
                         "--overwrite would delete what is there. Pass the real folder instead.")
    disk = next((d for d, _, _ in os.walk(out_dir) if os.path.ismount(d)), None)
    if disk:
        raise ValueError(f"refusing to replace {out_dir}: {disk} is a disk of its own, and --overwrite would "
                         "delete what is on it.")
    if not _is_dataset(out_dir):
        raise ValueError(f"refusing to replace {out_dir}: it holds files but no dataset (no meta/info.json), and "
                         "--overwrite would delete them all. Pick a new folder.")
    return True


def _free_sibling(path: str, label: str) -> str:
    """A name next to `path` that nothing uses yet, so that moving it into place stays on one disk."""
    parent, name = os.path.split(path)
    i = 0
    while os.path.lexists(p := os.path.join(parent, f".{name}.lampic-{label}-{os.getpid()}-{i}")):
        i += 1
    return p


def _left_behind(path: str) -> list[str]:
    """What exports to `path` that were killed left next to it, see _free_sibling."""
    parent, name = os.path.split(path)
    return sorted(os.path.join(parent, f) for f in os.listdir(parent) if f.startswith(f".{name}.lampic-")) \
        if os.path.isdir(parent) else []


def _delete(folder: str) -> bool:
    """Delete a folder with everything in it, read-only files too (Windows refuses those at first). False when
    something is left."""
    import shutil

    def retry(fn, path, _):
        with contextlib.suppress(OSError):
            for p in (os.path.dirname(path), path):
                os.chmod(p, os.stat(p).st_mode | stat.S_IWUSR | stat.S_IXUSR)
            fn(path)

    shutil.rmtree(folder, onerror=retry)
    if os.path.lexists(folder):     # a folder that was not empty at its turn, because of a read-only file
        shutil.rmtree(folder, ignore_errors=True)
    return not os.path.lexists(folder)


def _move(src: str, dst: str, patience_s: float = 2.0) -> None:
    """Rename a folder. Windows refuses while another program has a file in it open, and a virus scanner opens every
    new file for a moment, so try again for a while."""
    until = time.monotonic() + patience_s
    while True:
        try:
            return os.rename(src, dst)
        except PermissionError:
            if time.monotonic() >= until:
                raise
            time.sleep(0.05)


def _swap_in(new: str, out: str) -> None:
    """Put the finished export NEW in the place of OUT, then delete what OUT held."""
    old = _free_sibling(out, "old")
    held = "Another program may have a file in it open. Close it and export again. The old export is unchanged"
    try:
        _move(out, old)
    except PermissionError as e:
        raise PermissionError(f"could not replace {out} ({e.strerror}). {held}") from e
    try:
        _move(new, out)
    except BaseException as e:
        try:
            _move(old, out)
        except OSError as e2:
            raise OSError(f"could not move the new export into place ({e}), and could not move the old one back "
                          f"({e2}). Nothing is lost: the old export is in {old}") from e
        if isinstance(e, PermissionError):
            raise PermissionError(f"could not move the new export to {out} ({e.strerror}). {held}") from e
        raise
    if not _delete(old):
        _note(f"the new export is in place, but part of the old one could not be deleted. It is in {old}")


def export_lerobot_v3(
    ds: Dataset,
    out_dir: str,
    keep_episodes: list[int] | None = None,
    *,
    source: str = "",
    chunk_size: int = 1000,
    max_rows_per_file: int = 200_000,
    max_frames_per_video: int = 100_000,
    include_video: bool = True,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Write kept episodes of `ds` as a valid LeRobot v3.0 dataset under `out_dir`. With `overwrite`, what is
    there now stays until the new export is complete."""
    from .checks.integrity import with_filled_clocks

    replacing = check_out_dir(out_dir, ds, source, overwrite)
    ds = with_filled_clocks(ds)
    keep_set = set(keep_episodes) if keep_episodes is not None else None
    kept = [ep for ep in ds.episodes if keep_set is None or ep.index in keep_set]
    if not kept:
        raise ValueError("no episodes remain to export")
    out = os.path.realpath(out_dir)
    if left := _left_behind(out):
        _note(f"an earlier export was stopped before it was done and left {', '.join(left)}. Delete that when no other "
              "export is running")
    target = _free_sibling(out, "new") if replacing else out
    try:
        manifest = _write_v3(ds, kept, target, source=source, chunk_size=chunk_size,
                             max_rows_per_file=max_rows_per_file, max_frames_per_video=max_frames_per_video,
                             include_video=include_video)
        if replacing:
            _swap_in(target, out)
    except BaseException:
        if replacing:
            _delete(target)
        raise
    return {**manifest, "out_dir": out_dir, "dropped_episodes": manifest["dropped_original_episodes"]}


# ------------------------------------------------------------------ writing the dataset

def _shared(kept: list[Episode], per_ep: list[dict[str, Any]], what: str) -> tuple[list[str], dict[str, int]]:
    """Names that every kept episode has with the same width, and {name left out: episodes lacking it}."""
    good, dropped = [], {}
    for k in dict.fromkeys(k for d in per_ep for k in d):
        want = next(d[k] for d in per_ep if k in d)
        lacking = sum(d.get(k) != want for d in per_ep)
        if lacking:
            dropped[k] = lacking
            _note(f"dropped {what} {k!r} ({lacking} of {len(kept)} kept episodes lacked it"
                  f"{' or had a different width' if what == 'signal' else ''})")
        else:
            good.append(k)
    return good, dropped


def _export_fps(ds: Dataset) -> float:
    """LeRobot wants a whole number. A rate measured from a recorded clock (29.97, 30.02) is one, give or take."""
    fps = float(ds.fps) if ds.fps and ds.fps > 0 else 30.0
    whole = max(1.0, float(round(fps)))
    return whole if abs(fps - whole) <= (1e-3 if ds.fmt == "lerobot" else 0.01 * whole) else round(fps, 4)


def _number_tasks(kept: list[Episode]) -> tuple[list[str], list[np.ndarray]]:
    """All task texts in order of first use, and each episode's task number per row."""
    number: dict[str, int] = {}
    per_row = []
    for ep in kept:
        ids = np.array([number.setdefault(t, len(number)) for t in ep.tasks or ["default"]], dtype=np.int64)
        per_row.append(ids[ep.task_row] if ep.task_row is not None else np.full(ep.length, ids[0]))
    return list(number), per_row


def _write_v3(ds: Dataset, kept: list[Episode], out_dir: str, *, source: str, chunk_size: int,
              max_rows_per_file: int, max_frames_per_video: int, include_video: bool) -> dict[str, Any]:
    fps = _export_fps(ds)
    other_rate = [ep.index for ep in kept if ep.fps and abs(ep.fps - ds.fps) > 0.05 * ds.fps]
    if other_rate:
        _note(f"warning: episodes {other_rate[:20]} were recorded at another rate than the rest ({ds.fps:g} fps). A "
              "LeRobot dataset has one rate, so they play at the wrong speed in this copy. Export them on their own")
    retimed = [ep.index for ep in kept if ep.length
               and np.abs(ep.t - ep.t[0] - np.arange(ep.length) / (ep.fps or fps)).max() > 1.5 / fps]

    signals, dropped_signals = _shared(kept, [{k: x.shape[1] for k, x in ep.signals.items()} for ep in kept], "signal")
    names = camera_names((ref.key for ep in kept for ref in ep.videos), ds.fmt) if include_video else {}
    refs = [{names[ref.key]: ref for ref in ep.videos if ref.key in names} for ep in kept]
    cams, dropped_cameras = _shared(kept, [dict.fromkeys(r, True) for r in refs], "camera")
    renamed = {k: v for k, v in names.items() if v != normalize_video_key(k, ds.fmt)}
    for k, v in renamed.items():
        _note(f"camera {k!r} is called {v!r} in the export: another camera has the same name there")
    tasks, task_rows = _number_tasks(kept)
    if not any(ep.tasks for ep in kept):
        _note("the source names no task for these episodes, so their task text is 'default'")

    os.makedirs(os.path.join(out_dir, "meta", "episodes", "chunk-000"), exist_ok=True)
    _write_json(os.path.join(out_dir, "meta", MANIFEST), {"finished": False})    # should it stop now, it can be replaced
    packers = {vk: _VideoPacker(out_dir, vk, fps, chunk_size, max_frames_per_video, _keeps_av1(ds, vk)) for vk in cams}
    video_fixes: list[dict[str, Any]] = []
    ep_rows: list[dict[str, Any]] = []
    tables: list[pa.Table] = []
    counters: list[dict[str, np.ndarray]] = []        # LeRobot's own columns, per episode
    file_no = global_idx = 0

    def flush() -> None:
        nonlocal file_no
        path = os.path.join(out_dir, "data", f"chunk-{file_no // chunk_size:03d}", f"file-{file_no % chunk_size:03d}.parquet")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        pq.write_table(pa.concat_tables(tables), path)
        tables.clear()
        file_no += 1

    try:
        for new_idx, ep in enumerate(kept):
            n = ep.length
            if tables and sum(map(len, tables)) + n > max_rows_per_file:
                flush()
            frame = np.arange(n, dtype=np.int64)
            counters.append({
                "timestamp": (frame / fps).astype(np.float32),
                "frame_index": frame,
                "episode_index": np.full(n, new_idx, dtype=np.int64),
                "index": global_idx + frame,
                "task_index": np.asarray(task_rows[new_idx]),
            })
            tables.append(pa.table({
                **{feat: _signal_column(ep.signals[feat]) for feat in signals},
                **{k: pa.array(v) for k, v in counters[-1].items()},
            }))
            row = {
                "episode_index": new_idx, "tasks": ep.tasks or ["default"], "length": n,
                "data/chunk_index": file_no // chunk_size, "data/file_index": file_no % chunk_size,
                "dataset_from_index": global_idx, "dataset_to_index": global_idx + n,
            }
            global_idx += n
            stats = {**{feat: _stats(ep.signals[feat]) for feat in signals},
                     **{k: _stats(v[:, None]) for k, v in counters[-1].items()}}
            for vk in cams:
                ref = refs[new_idx][vk]
                row_t, count = _row_times(ref, ep, ep.fps or fps)
                if count != n:
                    video_fixes.append({"episode": ep.index, "camera": vk, "frames": count, "rows": n})
                with contextlib.closing(_pictures(ref, ep.fps or fps)) as pictures:
                    where = packers[vk].append_episode(_one_per_row(pictures, row_t), n)
                row.update({f"videos/{vk}/{k}": v for k, v in where.items()})
                stats[vk] = packers[vk].episode_stats.doc()
            # LeRobot's tools look an episode up by the metadata file it is in, and add up the statistics of
            # the episodes they keep. Without these columns they stop, or write a dataset without statistics.
            row.update({f"stats/{feat}/{k}": v for feat, st in stats.items() for k, v in st.items()})
            row.update({"meta/episodes/chunk_index": 0, "meta/episodes/file_index": 0})
            ep_rows.append(row)
        flush()
    finally:
        for pk in packers.values():
            pk.close()

    pq.write_table(pa.Table.from_pylist(ep_rows), os.path.join(out_dir, "meta", "episodes", "chunk-000", "file-000.parquet"))
    pq.write_table(_tasks_table(tasks), os.path.join(out_dir, "meta", "tasks.parquet"))
    _write_json(os.path.join(out_dir, "meta", "stats.json"), {
        **{feat: _stats(np.concatenate([ep.signals[feat] for ep in kept])) for feat in signals},
        **{k: _stats(np.concatenate([c[k] for c in counters])[:, None]) for k in counters[0]},
        **{vk: packers[vk].stats.doc() for vk in cams},
    })
    _write_json(os.path.join(out_dir, "meta", "info.json"), {
        "codebase_version": "v3.0",
        "robot_type": ds.robot_type or "unknown",
        "total_episodes": len(kept),
        "total_frames": global_idx,
        "total_tasks": len(tasks),
        "fps": int(fps) if fps.is_integer() else fps,
        "chunks_size": chunk_size,
        "data_files_size_in_mb": 100,
        "video_files_size_in_mb": 200,
        "splits": {"train": f"0:{len(kept)}"},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": _features(kept[0], signals, packers, fps),
    })
    kept_ids = [ep.index for ep in kept]
    unread = {f.episode for f in ds.load_findings if f.episode is not None}
    manifest = {
        "tool": "lampic",
        "tool_version": __version__,
        "source": source or ds.root,
        "source_format": ds.fmt,
        "source_version": ds.version,
        "total_episodes": len(kept),
        "dropped_signals": dropped_signals,
        "dropped_cameras": dropped_cameras,
        "renamed_cameras": renamed,
        "total_frames": global_idx,
        "kept_original_episodes": kept_ids,
        "dropped_original_episodes": sorted(({ep.index for ep in ds.episodes} | unread) - set(kept_ids)),
        "episode_index_map": {str(new_i): old_i for new_i, old_i in enumerate(kept_ids)},
        "video_keys": cams,
        "video_length_fixes": video_fixes,
        "retimed_episodes": retimed,
        "other_rate_episodes": other_rate,
    }
    _write_json(os.path.join(out_dir, "meta", MANIFEST), manifest)
    return manifest


def _features(ep: Episode, signals: list[str], packers: dict[str, _VideoPacker], fps: float) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for feat in signals:
        d = int(ep.signals[feat].shape[1])
        out[feat] = {"dtype": "float32", "shape": [d], "names": ep.names.get(feat, [f"{feat}[{i}]" for i in range(d)])}
    for vk, pk in packers.items():
        out[vk] = {
            "dtype": "video",
            "shape": [pk.height, pk.width, 3],
            "names": ["height", "width", "channels"],
            "info": {
                "video.fps": int(fps) if fps.is_integer() else fps,
                "video.height": pk.height,
                "video.width": pk.width,
                "video.channels": 3,
                "video.codec": pk.codec,
                "video.pix_fmt": "yuv420p",
                "has_audio": False,
            },
        }
    out["timestamp"] = {"dtype": "float32", "shape": [1], "names": None}
    for k in ("frame_index", "episode_index", "index", "task_index"):
        out[k] = {"dtype": "int64", "shape": [1], "names": None}
    return out
