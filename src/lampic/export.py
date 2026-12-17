"""Export clean (non-quarantined) episodes from any supported dataset to LeRobot v3.0.

Writes:
  meta/info.json
  meta/stats.json                          (recomputed over kept episodes only)
  meta/tasks.parquet
  meta/episodes/chunk-000/file-000.parquet (contiguous episode_index, row ranges, video timestamps)
  meta/lampic_export.json                  (provenance: old -> new episode mapping)
  data/chunk-{c:03d}/file-{f:03d}.parquet
  videos/{video_key}/chunk-{c:03d}/file-{f:03d}.mp4
"""

from __future__ import annotations

import glob
import json
import os
import re
from fractions import Fraction
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import __version__
from .schema import Dataset, Episode, VideoRef

_SAFE_CAM_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def normalize_video_key(key: str) -> str:
    if key.startswith("observation.images."):
        return key
    s = key.strip("/").replace("/", "_")
    s = _SAFE_CAM_RE.sub("_", s).strip("_")
    return f"observation.images.{s or 'camera'}"


def _read_source_tasks(ds: Dataset) -> dict[int, list[str]]:
    """Preserve per-episode task strings when exporting from an existing LeRobot dataset."""
    out: dict[int, list[str]] = {}
    if ds.fmt != "lerobot":
        return out
    p_jsonl = os.path.join(ds.root, "meta", "episodes.jsonl")
    if os.path.isfile(p_jsonl):
        try:
            with open(p_jsonl) as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    t = r.get("tasks")
                    if isinstance(t, list) and t:
                        out[int(r["episode_index"])] = [str(x) for x in t]
        except Exception:
            pass
        return out
    meta_files = sorted(glob.glob(os.path.join(ds.root, "meta", "episodes", "*", "*.parquet")))
    if meta_files:
        try:
            tbl = pa.concat_tables([pq.read_table(m) for m in meta_files], promote_options="default")
            if "episode_index" in tbl.column_names and "tasks" in tbl.column_names:
                for ei, t in zip(tbl.column("episode_index").to_pylist(), tbl.column("tasks").to_pylist()):
                    if isinstance(t, list) and t:
                        out[int(ei)] = [str(x) for x in t]
                    elif isinstance(t, str) and t:
                        out[int(ei)] = [t]
        except Exception:
            pass
    return out


def _read_full_frames_rgb(ref: VideoRef, fps: float) -> list[np.ndarray]:
    """Read full-resolution RGB uint8 frames for one episode from mp4, in-memory bytes, or hdf5."""
    import av  # video extra, only needed when there is video
    import cv2

    from . import video_decode as vd

    frames: list[np.ndarray] = []
    if ref.kind == "mp4":
        with av.open(ref.path) as c:
            s = c.streams.video[0]
            s.codec_context.thread_type = "AUTO"
            tb = float(s.time_base)
            half = 0.5 / fps
            start = ref.from_ts - half
            end = (ref.to_ts - half) if ref.to_ts is not None else float("inf")
            c.seek(max(0, int((ref.from_ts - 1.0) / tb)), stream=s, backward=True, any_frame=False)
            for frame in c.decode(s):
                if frame.pts is None:
                    continue
                ft = frame.pts * tb
                if ft < start:
                    continue
                if ft >= end:
                    break
                frames.append(frame.to_ndarray(format="rgb24"))
        return frames

    if ref.kind == "hdf5":
        import h5py

        with h5py.File(ref.path, "r") as f:
            ds = f[ref.dataset_path]
            n = int(ds.shape[0]) if ds.ndim >= 1 else 0
            ndim = ds.ndim
            for i in range(n):
                clen = int(ref.compress_len[i]) if ref.compress_len is not None and i < len(ref.compress_len) else None
                rgb = vd.decode_hdf5_frame_rgb(ds[i], ndim=ndim, compress_len=clen)
                if rgb is not None:
                    frames.append(rgb)
        return frames

    # kind == "frames"
    for _, b in ref.frames or []:
        img = cv2.imdecode(np.frombuffer(b, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    return frames


def _fit_frames(frames: list[np.ndarray], n: int) -> list[np.ndarray]:
    """Trim or pad (repeating the last picture) so a camera has exactly one picture
    per data row. Without this, rows past a short video would read the next
    episode's pictures once the videos are packed back to back."""
    if len(frames) >= n:
        return frames[:n]
    return frames + [frames[-1]] * (n - len(frames))


class _VideoPacker:
    """Packs multiple episodes' frames for one camera into chunked LeRobot v3 MP4 files."""

    def __init__(self, out_dir: str, video_key: str, fps: float, chunk_size: int, max_frames_per_file: int):
        self.out_dir = out_dir
        self.video_key = video_key
        self.fps = float(fps)
        self.is_int_fps = abs(self.fps - round(self.fps)) < 1e-3
        self.fps_int = max(1, int(round(self.fps)))
        self.chunk_size = chunk_size
        self.max_frames_per_file = max_frames_per_file

        self.chunk_index = 0
        self.file_index = 0
        self.frame_offset = 0
        self.container = None
        self.stream = None
        self.width: int | None = None
        self.height: int | None = None

    def _open_new(self, width: int, height: int) -> None:
        import av
        self.close()
        w = max(2, width - (width % 2))
        h = max(2, height - (height % 2))
        self.width, self.height = w, h
        path = os.path.join(
            self.out_dir, "videos", self.video_key,
            f"chunk-{self.chunk_index:03d}", f"file-{self.file_index:03d}.mp4",
        )
        os.makedirs(os.path.dirname(path), exist_ok=True)
        c = av.open(path, "w")
        if self.is_int_fps:
            s = c.add_stream("libx264", rate=self.fps_int)
            s.time_base = Fraction(1, self.fps_int)
        else:
            rate = Fraction(self.fps).limit_denominator(10000)
            s = c.add_stream("libx264", rate=rate)
            s.time_base = Fraction(1, 10000)
        s.width, s.height, s.pix_fmt = w, h, "yuv420p"
        s.options = {"crf": "23", "g": "2"}
        self.container = c
        self.stream = s
        self.frame_offset = 0

    def append_episode(self, frames: list[np.ndarray]) -> dict[str, Any]:
        import av
        import cv2
        if not frames:
            raise ValueError(f"no decodable frames for camera {self.video_key}")
        h0, w0 = frames[0].shape[:2]
        if self.container is None:
            self._open_new(w0, h0)
        elif self.frame_offset > 0 and self.frame_offset + len(frames) > self.max_frames_per_file:
            self.close()
            self.file_index += 1
            if self.file_index >= self.chunk_size:
                self.chunk_index += 1
                self.file_index = 0
            self._open_new(w0, h0)

        start_frame = self.frame_offset
        w, h = self.width, self.height
        for i, fr in enumerate(frames):
            if fr.shape[1] != w or fr.shape[0] != h:
                fr = cv2.resize(fr, (w, h), interpolation=cv2.INTER_AREA)
            vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(fr), format="rgb24")
            if self.is_int_fps:
                vf.pts = start_frame + i
                vf.time_base = Fraction(1, self.fps_int)
            else:
                vf.pts = round((start_frame + i) * 10000 / self.fps)
                vf.time_base = Fraction(1, 10000)
            for pkt in self.stream.encode(vf):
                self.container.mux(pkt)
        self.frame_offset += len(frames)
        denom = float(self.fps_int) if self.is_int_fps else self.fps
        return {
            "chunk_index": self.chunk_index,
            "file_index": self.file_index,
            "from_timestamp": start_frame / denom,
            "to_timestamp": self.frame_offset / denom,
        }

    def close(self) -> None:
        if self.container is not None and self.stream is not None:
            for pkt in self.stream.encode():
                self.container.mux(pkt)
            self.container.close()
        self.container = None
        self.stream = None


def _tasks_table(tasks_ordered: list[tuple[str, int]]) -> pa.Table:
    """meta/tasks.parquet as LeRobot writes it: a task_index column with the task
    text as the pandas index, so pd.read_parquet gives tasks.loc[text]."""
    t = pa.table({
        "task_index": pa.array([idx for _, idx in tasks_ordered], type=pa.int64()),
        "task": pa.array([name for name, _ in tasks_ordered], type=pa.string()),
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


def _compute_stats(episodes: list[Episode], signal_keys: list[str]) -> dict[str, dict[str, Any]]:
    stats: dict[str, dict[str, Any]] = {}
    for feat in signal_keys:
        mats = [ep.signals[feat] for ep in episodes if feat in ep.signals and ep.signals[feat].size > 0]
        if not mats:
            continue
        arr = np.concatenate(mats, axis=0).astype(np.float64)
        n, d = arr.shape
        out: dict[str, list[float]] = {k: [] for k in ("min", "max", "mean", "std", "q01", "q10", "q50", "q90", "q99")}
        for j in range(d):
            col = arr[:, j]
            fin = col[np.isfinite(col)]
            if fin.size == 0:
                for k in out:
                    out[k].append(0.0)
            else:
                out["min"].append(float(np.min(fin)))
                out["max"].append(float(np.max(fin)))
                out["mean"].append(float(np.mean(fin)))
                out["std"].append(float(np.std(fin)))
                qs = np.percentile(fin, [1, 10, 50, 90, 99])
                for k, qv in zip(("q01", "q10", "q50", "q90", "q99"), qs):
                    out[k].append(float(qv))
        stats[feat] = {**out, "count": [int(n)]}
    return stats


def _inside(child: str, parent: str) -> bool:
    try:
        return os.path.commonpath([child, parent]) == parent
    except ValueError:
        return False


def _check_out_dir(out_dir: str, sources: list[str], overwrite: bool, clear: bool = True) -> None:
    out = os.path.realpath(out_dir)
    for src in sources:
        if not src or "://" in src or not os.path.exists(src):
            continue
        src = os.path.realpath(src)
        if _inside(out, src) or _inside(src, out):
            raise ValueError(f"refusing to export into {out_dir}: it is the source dataset or overlaps it. "
                             "Pick an output folder outside the source.")
    if os.path.isdir(out) and os.listdir(out):
        if not overwrite:
            raise ValueError(f"{out_dir} is not empty. Pick a new folder, or pass --overwrite to replace it.")
        if not clear:
            return
        import shutil
        shutil.rmtree(out)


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
    """Write kept episodes of `ds` as a valid LeRobot v3.0 dataset under `out_dir`."""
    _check_out_dir(out_dir, [ds.root, source], overwrite)
    video_fixes: list[dict[str, Any]] = []
    keep_set = set(keep_episodes) if keep_episodes is not None else None
    kept = [ep for ep in ds.episodes if keep_set is None or ep.index in keep_set]
    if not kept:
        raise ValueError("no episodes remain to export")

    all_orig = [ep.index for ep in ds.episodes]
    kept_orig = [ep.index for ep in kept]
    dropped_orig = [i for i in all_orig if i not in set(kept_orig)]

    import sys

    # Signal features present across all kept episodes (consistent shape)
    all_sig_keys: list[str] = []
    for ep in kept:
        for k in ep.signals.keys():
            if k not in all_sig_keys:
                all_sig_keys.append(k)
    common_signals = [
        k for k in kept[0].signals.keys()
        if all(k in ep.signals and ep.signals[k].shape[1] == kept[0].signals[k].shape[1] for ep in kept)
    ]
    dropped_signals: dict[str, int] = {}
    for k in all_sig_keys:
        if k not in common_signals:
            lacking = sum(
                1 for ep in kept
                if k not in ep.signals or (k in kept[0].signals and ep.signals[k].shape[1] != kept[0].signals[k].shape[1])
            )
            dropped_signals[k] = lacking
            print(
                f"lampic export: dropped signal {k!r} ({lacking} of {len(kept)} kept episodes lacked it or had a different width)",
                file=sys.stderr,
            )

    # Map normalized video key -> list of matching VideoRef per episode (only keep cameras present in all kept eps)
    cam_order: list[str] = []
    cam_refs_by_ep: list[dict[str, VideoRef]] = []
    dropped_cameras: dict[str, int] = {}
    if include_video:
        for ep in kept:
            m: dict[str, VideoRef] = {}
            for ref in ep.videos:
                vk = normalize_video_key(ref.key)
                if vk not in m:
                    m[vk] = ref
                if vk not in cam_order:
                    cam_order.append(vk)
            cam_refs_by_ep.append(m)
        all_cams = list(cam_order)
        cam_order = [vk for vk in all_cams if all(vk in m for m in cam_refs_by_ep)]
        for vk in all_cams:
            if vk not in cam_order:
                lacking = sum(1 for m in cam_refs_by_ep if vk not in m)
                dropped_cameras[vk] = lacking
                print(
                    f"lampic export: dropped camera {vk!r} ({lacking} of {len(kept)} kept episodes lacked it)",
                    file=sys.stderr,
                )

    source_tasks = _read_source_tasks(ds)
    task_to_idx: dict[str, int] = {}
    ep_tasks: list[list[str]] = []
    ep_task_idx: list[int] = []
    for ep in kept:
        tlist = source_tasks.get(ep.index) or ["default"]
        ep_tasks.append(tlist)
        primary = tlist[0]
        if primary not in task_to_idx:
            task_to_idx[primary] = len(task_to_idx)
        ep_task_idx.append(task_to_idx[primary])

    os.makedirs(os.path.join(out_dir, "meta", "episodes", "chunk-000"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "data", "chunk-000"), exist_ok=True)

    fps = float(ds.fps) if ds.fps and ds.fps > 0 else 30.0
    fps_out: int | float = int(round(fps)) if abs(fps - round(fps)) < 1e-3 else round(fps, 4)

    # Pack tabular data and video streams
    packers = {
        vk: _VideoPacker(out_dir, vk, fps, chunk_size=chunk_size, max_frames_per_file=max_frames_per_video)
        for vk in cam_order
    }

    data_chunk = 0
    data_file = 0
    buffered_tables: list[pa.Table] = []
    buffered_rows = 0
    global_idx = 0
    ep_meta_rows: list[dict[str, Any]] = []

    def _flush_data() -> None:
        nonlocal buffered_tables, buffered_rows, data_chunk, data_file
        if not buffered_tables:
            return
        dp = os.path.join(out_dir, "data", f"chunk-{data_chunk:03d}", f"file-{data_file:03d}.parquet")
        os.makedirs(os.path.dirname(dp), exist_ok=True)
        pq.write_table(pa.concat_tables(buffered_tables), dp)
        buffered_tables = []
        buffered_rows = 0
        data_file += 1
        if data_file >= chunk_size:
            data_chunk += 1
            data_file = 0

    try:
        for new_idx, ep in enumerate(kept):
            n = ep.length
            if buffered_rows > 0 and buffered_rows + n > max_rows_per_file:
                _flush_data()

            cur_data_chunk = data_chunk
            cur_data_file = data_file
            t_rel = (ep.t - ep.t[0]).astype(np.float32) if n > 0 else np.zeros(0, dtype=np.float32)

            cols: dict[str, Any] = {}
            for feat in common_signals:
                mat = ep.signals[feat].astype(np.float32)
                if mat.shape[1] == 1:  # LeRobot stores shape-[1] features as plain numbers
                    cols[feat] = pa.array(mat[:, 0], type=pa.float32())
                else:
                    cols[feat] = pa.array(mat.tolist(), type=pa.list_(pa.float32()))
            cols["timestamp"] = pa.array(t_rel, type=pa.float32())
            cols["frame_index"] = pa.array(np.arange(n, dtype=np.int64), type=pa.int64())
            cols["episode_index"] = pa.array(np.full(n, new_idx, dtype=np.int64), type=pa.int64())
            cols["index"] = pa.array(np.arange(global_idx, global_idx + n, dtype=np.int64), type=pa.int64())
            cols["task_index"] = pa.array(np.full(n, ep_task_idx[new_idx], dtype=np.int64), type=pa.int64())

            buffered_tables.append(pa.table(cols))
            buffered_rows += n

            row: dict[str, Any] = {
                "episode_index": new_idx,
                "tasks": ep_tasks[new_idx],
                "length": n,
                "data/chunk_index": cur_data_chunk,
                "data/file_index": cur_data_file,
                "dataset_from_index": global_idx,
                "dataset_to_index": global_idx + n,
            }
            global_idx += n

            for vk in cam_order:
                ref = cam_refs_by_ep[new_idx][vk]
                frames = _read_full_frames_rgb(ref, ep.fps or fps)
                if frames and len(frames) != n:
                    video_fixes.append({"episode": ep.index, "camera": vk,
                                        "frames": len(frames), "rows": n})
                    frames = _fit_frames(frames, n)
                vinfo = packers[vk].append_episode(frames)
                row[f"videos/{vk}/chunk_index"] = vinfo["chunk_index"]
                row[f"videos/{vk}/file_index"] = vinfo["file_index"]
                row[f"videos/{vk}/from_timestamp"] = float(vinfo["from_timestamp"])
                row[f"videos/{vk}/to_timestamp"] = float(vinfo["to_timestamp"])

            ep_meta_rows.append(row)

        _flush_data()
    finally:
        for pk in packers.values():
            pk.close()

    # Write meta/episodes/chunk-000/file-000.parquet
    ep_meta_cols: dict[str, Any] = {
        "episode_index": pa.array([r["episode_index"] for r in ep_meta_rows], type=pa.int64()),
        "tasks": pa.array([r["tasks"] for r in ep_meta_rows], type=pa.list_(pa.string())),
        "length": pa.array([r["length"] for r in ep_meta_rows], type=pa.int64()),
        "data/chunk_index": pa.array([r["data/chunk_index"] for r in ep_meta_rows], type=pa.int64()),
        "data/file_index": pa.array([r["data/file_index"] for r in ep_meta_rows], type=pa.int64()),
        "dataset_from_index": pa.array([r["dataset_from_index"] for r in ep_meta_rows], type=pa.int64()),
        "dataset_to_index": pa.array([r["dataset_to_index"] for r in ep_meta_rows], type=pa.int64()),
    }
    for vk in cam_order:
        ep_meta_cols[f"videos/{vk}/chunk_index"] = pa.array(
            [r[f"videos/{vk}/chunk_index"] for r in ep_meta_rows], type=pa.int64())
        ep_meta_cols[f"videos/{vk}/file_index"] = pa.array(
            [r[f"videos/{vk}/file_index"] for r in ep_meta_rows], type=pa.int64())
        ep_meta_cols[f"videos/{vk}/from_timestamp"] = pa.array(
            [r[f"videos/{vk}/from_timestamp"] for r in ep_meta_rows], type=pa.float64())
        ep_meta_cols[f"videos/{vk}/to_timestamp"] = pa.array(
            [r[f"videos/{vk}/to_timestamp"] for r in ep_meta_rows], type=pa.float64())
    pq.write_table(pa.table(ep_meta_cols), os.path.join(out_dir, "meta", "episodes", "chunk-000", "file-000.parquet"))

    # Write meta/tasks.parquet
    tasks_ordered = sorted(task_to_idx.items(), key=lambda kv: kv[1])
    pq.write_table(_tasks_table(tasks_ordered), os.path.join(out_dir, "meta", "tasks.parquet"))

    # Write meta/stats.json (freshly computed on clean episodes only)
    stats_doc = _compute_stats(kept, common_signals)
    with open(os.path.join(out_dir, "meta", "stats.json"), "w") as f:
        json.dump(stats_doc, f, indent=2)

    # Write meta/info.json
    features: dict[str, Any] = {}
    for feat in common_signals:
        d = int(kept[0].signals[feat].shape[1])
        features[feat] = {
            "dtype": "float32",
            "shape": [d],
            "names": kept[0].names.get(feat, [f"{feat}[{i}]" for i in range(d)]),
        }
    for vk in cam_order:
        pk = packers[vk]
        features[vk] = {
            "dtype": "video",
            "shape": [int(pk.height or 0), int(pk.width or 0), 3],
            "names": ["height", "width", "channels"],
            "info": {
                "video.fps": fps_out,
                "video.height": int(pk.height or 0),
                "video.width": int(pk.width or 0),
                "video.channels": 3,
                "video.codec": "h264",
                "video.pix_fmt": "yuv420p",
                "has_audio": False,
            },
        }
    features["timestamp"] = {"dtype": "float32", "shape": [1], "names": None}
    features["frame_index"] = {"dtype": "int64", "shape": [1], "names": None}
    features["episode_index"] = {"dtype": "int64", "shape": [1], "names": None}
    features["index"] = {"dtype": "int64", "shape": [1], "names": None}
    features["task_index"] = {"dtype": "int64", "shape": [1], "names": None}

    info = {
        "codebase_version": "v3.0",
        "robot_type": ds.robot_type or "unknown",
        "total_episodes": len(kept),
        "total_frames": global_idx,
        "total_tasks": len(tasks_ordered),
        "fps": fps_out,
        "chunks_size": chunk_size,
        "data_files_size_in_mb": 100,
        "video_files_size_in_mb": 200,
        "splits": {"train": f"0:{len(kept)}"},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": features,
    }
    with open(os.path.join(out_dir, "meta", "info.json"), "w") as f:
        json.dump(info, f, indent=2)

    # Provenance manifest
    manifest = {
        "tool": "lampic",
        "tool_version": __version__,
        "source": source or ds.root,
        "source_format": ds.fmt,
        "source_version": ds.version,
        "total_episodes": len(kept),
        "dropped_signals": dropped_signals,
        "dropped_cameras": dropped_cameras,
        "total_frames": global_idx,
        "kept_original_episodes": kept_orig,
        "dropped_original_episodes": dropped_orig,
        "episode_index_map": {str(new_i): old_i for new_i, old_i in enumerate(kept_orig)},
        "video_keys": cam_order,
        "video_length_fixes": video_fixes,
        "dropped_signals": dropped_signals,
        "dropped_cameras": dropped_cameras,
    }
    with open(os.path.join(out_dir, "meta", "lampic_export.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    return {
        "out_dir": out_dir,
        "total_episodes": len(kept),
        "total_frames": global_idx,
        "dropped_episodes": dropped_orig,
        "kept_original_episodes": kept_orig,
        "video_keys": cam_order,
        "video_length_fixes": video_fixes,
        "dropped_signals": dropped_signals,
        "dropped_cameras": dropped_cameras,
    }
