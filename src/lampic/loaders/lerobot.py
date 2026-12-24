"""Loader for Hugging Face LeRobot datasets (codebase v2.0, v2.1 and v3.0).

v2.x: one parquet and one mp4 per episode, metadata in meta/episodes.jsonl.
v3.0: many episodes per parquet/mp4 file, metadata in meta/episodes/*.parquet
      with per-episode row ranges and per-camera video time ranges.
"""

from __future__ import annotations

import contextlib
import glob
import json
import os
import re
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from .._paths import fill, stays_below
from ..schema import ERROR, INFO, WARN, Dataset, Episode, Finding, VideoRef, declared_camera_fps, tasks_per_row

NON_SIGNAL = {"timestamp", "frame_index", "episode_index", "index", "task_index"}


def is_lerobot(root: str) -> bool:
    return os.path.isfile(os.path.join(root, "meta", "info.json"))


def _names(feature: str, spec: dict[str, Any], dim: int) -> list[str]:
    names = spec.get("names")
    if isinstance(names, dict):
        # e.g. {"motors": [...]} ; take the first list value
        for v in names.values():
            if isinstance(v, list):
                names = v
                break
    # [[...]]: the names wrapped in one more list (some converted ALOHA sets)
    if isinstance(names, list) and len(names) == 1 and isinstance(names[0], list) and dim != 1:
        names = names[0]
    if isinstance(names, list) and len(names) == dim and all(isinstance(n, str) for n in names):
        return list(names)
    return [f"{feature}[{i}]" for i in range(dim)]


def _read_json(path: str) -> Any:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except ValueError as e:      # cut off, or not UTF-8
        raise ValueError(f"{os.path.basename(path)} is damaged: {e}") from e


def _read_jsonl(path: str) -> tuple[list[dict], list[int]]:
    """The rows of a .jsonl file, and the numbers of the lines that are damaged (a download cut short ends in one)."""
    rows, bad = [], []
    with open(path, encoding="utf-8", errors="replace") as f:
        for no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                row = None
            if isinstance(row, dict):
                rows.append(row)
            else:
                bad.append(no)
    return rows, bad


def _damaged(name: str, detail: str, severity: str = ERROR) -> Finding:
    return Finding("schema", "schema.damaged_metadata", severity, f"meta/{name} is damaged: {detail}")


def _aggregate_episode_stats(path: str) -> dict:
    """LeRobot v2.1 keeps per-episode stats in meta/episodes_stats.jsonl and combines them when the
    dataset loads: count-weighted mean, pooled variance, overall min and max. Same here."""
    acc: dict[str, list[dict]] = {}
    for row in _read_jsonl(path)[0]:
        for feat, d in (row.get("stats") or {}).items():
            if isinstance(d, dict):
                acc.setdefault(feat, []).append(d)
    raw: dict[str, dict] = {}
    for feat, rows in acc.items():
        try:
            n = np.array([float(np.asarray(r.get("count", [1])).reshape(-1)[0]) for r in rows])
            out: dict = {}
            if all("mean" in r for r in rows):
                means = [np.asarray(r["mean"], float) for r in rows]
                w = n / n.sum()
                mu = sum(wi * m for wi, m in zip(w, means, strict=False))
                out["mean"] = mu
                if all("std" in r for r in rows):
                    var = sum(wi * (np.asarray(r["std"], float) ** 2 + (m - mu) ** 2)
                              for wi, r, m in zip(w, rows, means, strict=False))
                    out["std"] = np.sqrt(var)
            if all("min" in r for r in rows):
                out["min"] = np.min([np.asarray(r["min"], float) for r in rows], axis=0)
            if all("max" in r for r in rows):
                out["max"] = np.max([np.asarray(r["max"], float) for r in rows], axis=0)
            out["count"] = np.array([n.sum()])
            raw[feat] = out
        except (TypeError, ValueError):
            continue
    return raw


def _load_stats(root: str) -> dict[str, dict[str, np.ndarray]]:
    p = os.path.join(root, "meta", "stats.json")
    if not os.path.isfile(p):
        pe = os.path.join(root, "meta", "episodes_stats.jsonl")
        return _aggregate_episode_stats(pe) if os.path.isfile(pe) else {}
    raw = _read_json(p)
    out: dict[str, dict[str, np.ndarray]] = {}
    for feat, d in raw.items():
        if not isinstance(d, dict):
            continue
        out[feat] = {}
        for k, v in d.items():
            with contextlib.suppress(TypeError, ValueError):
                out[feat][k] = np.asarray(v, dtype=np.float64)
    return out


def _to_matrix(col) -> np.ndarray:
    """Turn a parquet column of numbers, lists or tables (lists of lists, shape [5, 3]) into a float (T, D) array."""
    import pyarrow as pa
    import pyarrow.compute as pc

    if isinstance(col, pa.ChunkedArray):
        col = col.combine_chunks()
    n = len(col)

    def is_list(t) -> bool:
        return pa.types.is_fixed_size_list(t) or pa.types.is_list(t) or pa.types.is_large_list(t)

    if n and is_list(col.type) and is_list(col.type.value_type):
        while is_list(col.type):
            sizes = pc.unique(pc.list_value_length(col))
            if col.null_count or len(sizes) != 1:
                raise ValueError("its rows are not all of one shape")
            col = col.flatten()
        return np.asarray(col.to_numpy(zero_copy_only=False), dtype=np.float64).reshape(n, -1)
    arr = col.to_numpy(zero_copy_only=False)
    if len(arr) == 0:
        return np.zeros((0, 0))
    first = arr[0]
    if isinstance(first, (list, tuple, np.ndarray)):
        return np.stack([np.asarray(x, dtype=np.float64) for x in arr]).reshape(len(arr), -1)
    return np.asarray(arr, dtype=np.float64).reshape(-1, 1)


def _combine_split_keys(signals: dict[str, np.ndarray], names: dict[str, list[str]]) -> None:
    """Some datasets (Unitree G1, other humanoids) split the robot into observation.state.<part> and
    action.<part> instead of one observation.state and one action vector. The motion, lag, gripper
    and swap checks look at observation.state and action, so build those from the parts that exist
    on both sides with the same width, in the same order, so channel i of one matches channel i of
    the other. The part columns are kept as they are too."""
    # older conversions (physical-intelligence/libero and other OpenPI-era datasets) call them
    # "state" and "actions"
    for alias, canon in (("state", "observation.state"), ("observation/state", "observation.state"),
                         ("actions", "action")):
        if canon not in signals and alias in signals:
            signals[canon] = signals.pop(alias)
            nm = names.pop(alias)
            names[canon] = [n if n != f"{alias}[{i}]" else f"{canon}[{i}]" for i, n in enumerate(nm)]
    if "observation.state" in signals or "action" in signals:
        return
    parts = []
    for k, a in signals.items():
        if not k.startswith("action."):
            continue
        part = k[len("action."):]
        st = signals.get("observation.state." + part)
        if st is not None and st.shape == a.shape:
            parts.append(part)
    if not parts:
        # no matching parts: still give the motion checks a measured state to look at
        st_keys = [k for k in signals if k.startswith("observation.state.")]
        if st_keys:
            signals["observation.state"] = np.concatenate([signals[k] for k in st_keys], axis=1)
            names["observation.state"] = [f"{k[len('observation.state.'):]}.{n}" for k in st_keys for n in names[k]]
        return
    signals["observation.state"] = np.concatenate([signals["observation.state." + p] for p in parts], axis=1)
    signals["action"] = np.concatenate([signals["action." + p] for p in parts], axis=1)
    for side, pre in (("observation.state", "observation.state."), ("action", "action.")):
        names[side] = [f"{p}.{n}" for p in parts for n in names[pre + p]]


def _episode_from_table(
    tbl, ep_index: int, fps: float, features: dict[str, Any], videos: list[VideoRef],
    expected_length: int | None,
) -> Episode:
    cols = set(tbl.column_names)
    findings: list[Finding] = []
    signals: dict[str, np.ndarray] = {}
    names: dict[str, list[str]] = {}
    for feat, spec in features.items():
        dtype = spec.get("dtype")
        if dtype == "image" and feat not in cols:
            findings.append(Finding(
                "schema", "schema.missing_column", ERROR,
                f"camera '{feat}' is declared in info.json but missing from the parquet data",
                episode=ep_index, camera=feat))
        if dtype in ("video", "image", "string", "language", "dict", "struct") or feat in NON_SIGNAL:
            continue
        if feat not in cols:
            findings.append(Finding(
                "schema", "schema.missing_column", ERROR,
                f"feature '{feat}' is declared in info.json but missing from the parquet data",
                episode=ep_index))
            continue
        try:
            m = _to_matrix(tbl.column(feat))
        except Exception as e:  # ragged lists etc.
            findings.append(Finding(
                "schema", "schema.bad_column", ERROR,
                f"feature '{feat}' could not be read as a fixed-size numeric array: {e}",
                episode=ep_index))
            continue
        shape = spec.get("shape") or [m.shape[1]]
        # variable-size feature (shape like [null] or [-1]): nothing to compare
        want = m.shape[1] if any(not isinstance(d, (int, float)) or d < 0 for d in shape) else int(np.prod(shape))
        if m.shape[1] != want:
            findings.append(Finding(
                "schema", "schema.shape_mismatch", ERROR,
                f"feature '{feat}' has {m.shape[1]} values per frame, info.json declares shape {shape}",
                episode=ep_index))
        signals[feat] = m
        names[feat] = _names(feat, spec, m.shape[1])

    _combine_split_keys(signals, names)

    if "timestamp" in cols:
        t = tbl.column("timestamp").to_numpy(zero_copy_only=False).astype(np.float64).reshape(-1)
    else:
        t = np.arange(tbl.num_rows, dtype=np.float64) / fps
        findings.append(Finding("schema", "schema.missing_column", ERROR,
                                "no 'timestamp' column", episode=ep_index))
    fi = None
    if "frame_index" in cols:
        fi = tbl.column("frame_index").to_numpy(zero_copy_only=False).astype(np.int64).reshape(-1)

    # image features stored inside parquet (dtype "image"): keep as an in-memory frame source
    for feat, spec in features.items():
        if spec.get("dtype") == "image" and feat in cols:
            cells = tbl.column(feat).to_pylist()
            pictures = [cell.get("bytes") if isinstance(cell, dict) else cell for cell in cells]
            without = [i for i, b in enumerate(pictures) if not (b and isinstance(b, bytes))]
            gone = set(without)
            if len(gone) < len(pictures):
                videos.append(VideoRef(key=feat, kind="frames", frames=[
                    (float(ts), b) for i, (ts, b) in enumerate(zip(t, pictures, strict=True)) if i not in gone]))
            if not without:
                continue
            if any(isinstance(cells[i], dict) and cells[i].get("path") for i in without):
                severity, frames = WARN, None
                what = "only names picture files outside the parquet data, so its pictures were not checked"
            elif len(without) == len(t):
                severity, frames = ERROR, None
                what = f"has no picture in any of its {len(t)} rows"
            else:
                severity, frames = ERROR if len(without) >= 3 else WARN, (without[0], without[-1])
                what = f"has no picture in {len(without)} of its {len(t)} rows (first at frame {without[0]})"
            findings.append(Finding("schema", "schema.no_pictures", severity, f"camera '{feat}' {what}",
                                    episode=ep_index, camera=feat, frames=frames))

    return Episode(
        index=ep_index, fps=fps, t=t, frame_index=fi, signals=signals, names=names,
        videos=videos, expected_length=expected_length, load_findings=findings,
    )


def _task_names(root: str) -> dict[int, str]:
    """{task_index: task text}, from meta/tasks.jsonl (v2) or meta/tasks.parquet (v3)."""
    jsonl, table = (os.path.join(root, "meta", f"tasks.{ext}") for ext in ("jsonl", "parquet"))
    try:
        if os.path.isfile(table):
            rows = pq.read_table(table).to_pylist()
        else:
            rows = _read_jsonl(jsonl)[0] if os.path.isfile(jsonl) else []
        # LeRobot v3 keeps the text as the table's pandas index, whose column can have any name
        return {int(r["task_index"]): next(v for k, v in sorted(r.items(), key=lambda kv: kv[0] != "task")
                                           if isinstance(v, str)) for r in rows}
    except Exception:      # odd or damaged: the task text is only copied by export, no check needs it
        return {}


def _set_tasks(ep: Episode, tbl, names: dict[int, str], listed: Any) -> None:
    """The task text of every row. Without a usable task_index column, the first of the episode's LISTED tasks."""
    if names and "task_index" in tbl.column_names:
        ids = tbl.column("task_index").to_pylist()
        if ids and all(i in names for i in set(ids)):
            ep.tasks, ep.task_row = tasks_per_row([names[i] for i in ids])
            return
    ep.tasks = [t for t in listed if isinstance(t, str)] if isinstance(listed, (list, tuple)) else []


def _measured_fps(root: str) -> float | None:
    """The frame rate the timestamps show, from the first data file that has usable ones."""
    for fp in sorted(glob.glob(os.path.join(root, "data", "*", "*.parquet")))[:10]:
        try:
            t = pq.read_table(fp, columns=["timestamp"]).column("timestamp").to_numpy(zero_copy_only=False)
            dt = np.diff(t.astype(np.float64).reshape(-1))
        except Exception:
            continue
        dt = dt[np.isfinite(dt) & (dt > 0)]
        if len(dt):
            return round(1.0 / float(np.median(dt)), 2)
    return None


def _read_fps(root: str, info: dict, ds_findings: list[Finding]) -> float:
    if "fps" not in info:
        return 30.0
    raw = info["fps"]
    try:
        fps = float("nan") if isinstance(raw, bool) else float(raw)
    except (TypeError, ValueError):
        fps = float("nan")
    if np.isfinite(fps) and fps > 0:
        return fps
    got = _measured_fps(root)
    fps = got or 30.0
    ds_findings.append(Finding(
        "schema", "schema.bad_fps", ERROR,
        f"info.json says fps = {raw!r}, which is not a frame rate. "
        + (f"The checks used {fps:g}, measured from the timestamps" if got else "The checks used 30")))
    return fps


def load_lerobot(root: str, episodes: list[int] | None = None, max_episodes: int | None = None,
                 video: bool = True) -> Dataset:
    info = _read_json(os.path.join(root, "meta", "info.json"))
    version = str(info.get("codebase_version", "unknown"))
    features: dict[str, Any] = info.get("features", {})
    # with video off, mp4 files are neither needed nor downloaded: don't look for them
    video_keys = [k for k, v in features.items() if v.get("dtype") == "video"] if video else []
    ds_findings: list[Finding] = []
    fps = _read_fps(root, info, ds_findings)
    try:
        stats = _load_stats(root)
    except (ValueError, AttributeError) as e:
        stats = {}
        ds_findings.append(_damaged("stats.json", f"{e}. Training code that normalizes with it stops or reads wrong "
                                                  "values; the stored statistics were not checked"))
    mark = os.path.join(root, "meta", ".lampic_skipped.json")
    if not stats and os.path.isfile(mark):
        mb = _read_json(mark).get("episodes_stats.jsonl", 0) / 1e6
        ds_findings.append(Finding("flat", "flat.stats_skipped", INFO,
                                   f"meta/episodes_stats.jsonl is {mb:.0f} MB, so it was not downloaded for a partial "
                                   f"audit and the stored statistics were not checked. Audit the full dataset to check them"))
    for alias, canon in (("state", "observation.state"), ("observation/state", "observation.state"),
                         ("actions", "action")):
        if alias in features and canon not in features and alias in stats:
            stats[canon] = stats[alias]

    if version.startswith("v3"):
        eps = _load_v3(root, info, fps, features, video_keys, episodes, max_episodes, ds_findings)
    elif version.startswith("v2"):
        eps = _load_v2(root, info, fps, features, video_keys, episodes, max_episodes, ds_findings)
    else:
        raise ValueError(f"unsupported LeRobot codebase_version {version!r} (supported: v2.x, v3.x)")

    total = info.get("total_episodes")
    if episodes is None and max_episodes is None and total is not None and total != len(eps):
        ds_findings.append(Finding(
            "schema", "schema.episode_count", WARN,
            f"info.json says total_episodes={total} but {len(eps)} episodes were found"))
    ds_findings += _video_sizes(eps, features)
    if str(version).startswith("v3"):
        ds_findings += _orphan_data_files(root, info)
    return Dataset(root=root, fmt="lerobot", version=version, fps=fps, episodes=eps,
                   stats=stats, features=features, load_findings=ds_findings,
                   robot_type=info.get("robot_type"),
                   total_episodes=total if isinstance(total, int) else None)


def _video_sizes(eps: list[Episode], features: dict) -> list[Finding]:
    """info.json's declared picture size against the first video file of each camera. Code that
    sizes buffers or crops from info.json breaks when the files are a different size."""
    out = []
    seen: set[str] = set()
    for e in eps:
        for v in e.videos:
            if v.key in seen or v.kind != "mp4" or not v.path or not os.path.isfile(v.path):
                continue
            seen.add(v.key)
            spec = features.get(v.key) or {}
            shape, names = spec.get("shape") or [], spec.get("names") or []
            if len(shape) != 3:
                continue
            if isinstance(names, list) and names and str(names[0]).lower().startswith("channel"):
                h, w = shape[1], shape[2]
            else:
                h, w = shape[0], shape[1]
            try:
                from .webdataset_loader import open_video

                with open_video(v.path) as c:
                    cc = c.streams.video[0].codec_context
                    fh, fw = int(cc.height), int(cc.width)
            except Exception:
                continue
            if (fh, fw) != (int(h), int(w)):
                out.append(Finding("schema", "schema.video_size", WARN,
                                   f"camera {v.key}: info.json declares {w}x{h} pixels but the video files are {fw}x{fh}: "
                                   f"code that sizes buffers or crops from info.json gets the wrong shape", camera=v.key))
    return out


def _orphan_data_files(root: str, info: dict) -> list[Finding]:
    """v3: data files on disk that no meta/episodes row points to (left behind after an edit).
    Tools that read every data file get rows from episodes that are not in the metadata."""
    listing = os.path.join(root, "meta", ".lampic_data_files.json")
    if os.path.isfile(listing):  # partial download: the repo's own list of data files
        remote = [(p, n) for p, n in (r for r in _read_json(listing).get("files", []) if isinstance(r, list) and len(r) == 2)
                  if isinstance(p, str) and isinstance(n, int) and stays_below(p)]     # a stranger can write this list too
        files = [os.path.join(root, p) for p, _ in remote]
        sizes = {os.path.normpath(os.path.join(root, p)): n for p, n in remote}
    else:
        files = sorted(glob.glob(os.path.join(root, "data", "*", "*.parquet")))
        sizes = {os.path.normpath(f): os.path.getsize(f) for f in files}
    if not files:
        return []
    tpl = info.get("data_path", "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet")
    used = set()
    for m in glob.glob(os.path.join(root, "meta", "episodes", "*", "*.parquet")):
        try:
            t = pq.read_table(m, columns=["data/chunk_index", "data/file_index"]).to_pylist()
        except Exception:
            return []
        used |= {os.path.normpath(os.path.join(root, fill(tpl, chunk_index=int(r["data/chunk_index"]),
                                                                  file_index=int(r["data/file_index"]))))
                 for r in t if r["data/chunk_index"] is not None and r["data/file_index"] is not None}
    orphan = [f for f in files if os.path.normpath(f) not in used]
    if not orphan or not used:
        return []
    mb = sum(sizes.get(os.path.normpath(f), 0) for f in orphan) / 1e6
    return [Finding("schema", "schema.orphan_data_files", WARN,
                    f"{len(orphan)} of {len(files)} data files ({mb:.0f} MB) are not referenced by meta/episodes, "
                    f"for example {os.path.relpath(orphan[0], root)}: stale files left after an edit. Tools that read "
                    f"every data file get rows from episodes that are not in the metadata", value=float(len(orphan)))]


def _select(all_ids: list[int], episodes: list[int] | None, max_episodes: int | None) -> list[int]:
    ids = sorted(all_ids)
    if episodes is not None:
        wanted = set(episodes)
        ids = [i for i in ids if i in wanted]
    if max_episodes is not None:
        ids = ids[:max_episodes]
    return ids


def _load_v2(root, info, fps, features, video_keys, episodes, max_episodes, ds_findings):
    meta_rows: list[dict] = []
    p = os.path.join(root, "meta", "episodes.jsonl")
    if os.path.isfile(p):
        meta_rows, bad = _read_jsonl(p)
        good = [r for r in meta_rows if isinstance(r.get("episode_index"), int)]
        if bad or len(good) < len(meta_rows):
            ds_findings.append(_damaged("episodes.jsonl", (
                f"line {bad[0]} can't be read" if bad else "a line names no episode")
                + ". LeRobot can't load the dataset, and an episode named there may be missing from this audit"))
        meta_rows = good
    lengths = {r["episode_index"]: int(-1 if r.get("length") is None else r["length"]) for r in meta_rows}
    listed = {r["episode_index"]: r.get("tasks") for r in meta_rows}
    task_names = _task_names(root)
    if len(meta_rows) > len(lengths):
        seen: dict[int, int] = {}
        for r in meta_rows:
            seen[r["episode_index"]] = seen.get(r["episode_index"], 0) + 1
        dup = sorted(i for i, c in seen.items() if c > 1)
        ds_findings.append(Finding(
            "schema", "schema.duplicate_episode_meta", WARN,
            f"meta/episodes.jsonl lists {len(dup)} episodes more than once (episodes {_ranges(dup)}). "
            f"Tools that count its lines see {len(meta_rows)} episodes instead of {len(lengths)}",
            value=float(len(dup))))
    data_tpl = info.get("data_path", "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet")
    video_tpl = info.get("video_path") or "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
    chunks_size = int(info.get("chunks_size", 1000))
    on_disk = {int(m[1]) for fp in glob.glob(os.path.join(root, "data", "*", "episode_*.parquet"))
               if (m := re.fullmatch(r"episode_(\d+)\.parquet", os.path.basename(fp)))}
    if not lengths:
        lengths = dict.fromkeys(on_disk, -1)
    elif episodes is None and max_episodes is None and (extra := sorted(on_disk - set(lengths))):
        ds_findings.append(Finding(
            "schema", "schema.orphan_data_files", WARN,
            f"{len(extra)} data files are not listed in meta/episodes.jsonl (episodes {_ranges(extra)}), so they were "
            "not checked and LeRobot skips them: a recording that was never finished, or files left after an edit",
            value=float(len(extra))))
    out = []
    for i in _select(list(lengths), episodes, max_episodes):
        chunk = i // chunks_size
        rel = fill(data_tpl, episode_chunk=chunk, episode_index=i)
        fp = _below(root, rel)
        if fp is None:
            ds_findings.append(_bad_path(rel, i))
            continue
        if not os.path.isfile(fp):
            ds_findings.append(Finding("schema", "schema.missing_file", ERROR,
                                       f"data file missing: {os.path.relpath(fp, root)}", episode=i))
            continue
        try:
            tbl = pq.read_table(fp)
        except Exception as e:  # truncated or corrupt parquet
            ds_findings.append(Finding("schema", "schema.unreadable_file", ERROR,
                                       f"cannot read {os.path.relpath(fp, root)}: {e}", episode=i))
            continue
        vids = []
        for k in video_keys:
            vrel = fill(video_tpl, episode_chunk=chunk, video_key=k, episode_index=i)
            vp = _below(root, vrel)
            if vp is None:
                ds_findings.append(_bad_path(vrel, i, k))
            elif os.path.isfile(vp):
                vids.append(VideoRef(key=k, kind="mp4", path=vp, from_ts=0.0, to_ts=None))
            else:
                ds_findings.append(Finding("schema", "schema.missing_file", ERROR,
                                           f"video file missing: {os.path.relpath(vp, root)}",
                                           episode=i, camera=k))
        L = lengths.get(i, -1)
        ep = _episode_from_table(tbl, i, fps, features, vids, L if L >= 0 else None)
        _set_tasks(ep, tbl, task_names, listed.get(i))
        out.append(ep)
    return out


def _below(root: str, rel: str) -> str | None:
    """root/rel, or None when REL (built from info.json, which a stranger wrote) points out of the dataset."""
    return os.path.normpath(os.path.join(root, rel)) if stays_below(rel) else None


def _bad_path(rel: str, episode: int, camera: str | None = None) -> Finding:
    return Finding("schema", "schema.bad_path", ERROR,
                   f"meta/info.json points outside the dataset folder ({rel!r}), so this file was not read",
                   episode=episode, camera=camera)


def _ranges(ids: list[int]) -> str:
    out, a = [], None
    for j, x in enumerate(ids):
        if a is None:
            a = x
        if j + 1 == len(ids) or ids[j + 1] != x + 1:
            out.append(str(a) if a == x else f"{a}-{x}")
            a = None
    return ", ".join(out)


class _DataFile:
    """One v3 data file, with the rows of each episode found once. Asking the whole file again for every episode
    takes minutes on files that hold thousands of episodes."""

    def __init__(self, table) -> None:
        self.table = table
        col = table.column("episode_index").to_numpy()
        order = np.argsort(col, kind="stable")
        ids, first = np.unique(col[order], return_index=True)
        self._where = dict(zip(ids.tolist(), np.split(order, first[1:]), strict=True)) if len(ids) else {}

    def rows(self, episode: int):
        where = self._where.get(episode)
        if where is None:
            return self.table.slice(0, 0)
        if where[-1] - where[0] + 1 == len(where):      # next to each other: no copy
            return self.table.slice(int(where[0]), len(where))
        return self.table.take(where)


def _open_data(path: str) -> _DataFile | Exception:
    try:
        return _DataFile(pq.read_table(path))
    except Exception as e:  # truncated or corrupt parquet
        return e


def _load_v3(root, info, fps, features, video_keys, episodes, max_episodes, ds_findings):
    meta_files = sorted(glob.glob(os.path.join(root, "meta", "episodes", "*", "*.parquet")))
    if not meta_files:
        raise ValueError("v3 dataset without meta/episodes/*/*.parquet")
    import pyarrow as pa

    # per-episode stats columns are skipped: files written by different LeRobot versions can store
    # the same stat as int64 in one file and double in another, which makes concatenation fail
    parts = []
    for m in meta_files:
        names = [c for c in pq.read_schema(m).names if not c.startswith("stats/")]
        parts.append(pq.read_table(m, columns=names))
    try:
        meta = pa.concat_tables(parts, promote_options="permissive")
    except (pa.ArrowInvalid, pa.ArrowTypeError, TypeError):
        meta = pa.Table.from_pylist([r for t in parts for r in t.to_pylist()])
    mcols = set(meta.column_names)
    rows = meta.to_pylist()
    cands: dict[int, list[dict]] = {}
    for r in rows:
        if r.get("episode_index") is not None:
            cands.setdefault(int(r["episode_index"]), []).append(r)
    nameless = sum(r.get("episode_index") is None for r in rows)
    if nameless:
        ds_findings.append(_damaged("episodes", f"{nameless} rows name no episode, so they were skipped"))
    by_ep = {i: c[0] for i, c in cands.items()}
    _span = ("length", "dataset_from_index", "dataset_to_index")
    clash = sorted(i for i, c in cands.items() if len({tuple(r.get(k) for k in _span) for r in c}) > 1)
    if clash:
        ds_findings.append(Finding(
            "schema", "schema.duplicate_episode_meta", ERROR,
            f"meta/episodes lists {len(clash)} episodes more than once with different lengths or row ranges "
            f"(episodes {_ranges(clash)}): stale metadata files were left behind after the dataset was edited. "
            f"A loader that reads every meta/episodes file gets two answers for where these episodes start and end",
            value=float(len(clash))))
    same = sorted(i for i, c in cands.items() if len(c) > 1 and i not in set(clash))
    if same:
        ds_findings.append(Finding(
            "schema", "schema.duplicate_episode_meta", WARN,
            f"meta/episodes lists {len(same)} episodes more than once with the same values "
            f"(episodes {_ranges(same)}). Tools that count metadata rows see {len(rows)} episodes "
            f"instead of {len(cands)}",
            value=float(len(same))))
    n_info = info.get("total_episodes")
    if n_info is not None and len(cands) != int(n_info):
        ds_findings.append(Finding(
            "schema", "schema.episode_count", ERROR,
            f"meta/episodes describes {len(cands)} episodes but info.json says total_episodes = {n_info}",
            value=float(len(cands))))
    data_tpl = info.get("data_path", "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet")
    video_tpl = info.get("video_path", "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4")

    task_names = _task_names(root)
    cached: tuple[str, _DataFile | Exception] | None = None      # one file in memory at a time
    ep_where: dict[int, str] | None = None
    stale: list[tuple[int, str, str]] = []
    unchecked: list[int] = []
    out = []
    for i in _select(list(by_ep), episodes, max_episodes):
        r = by_ep[i]
        if r.get("data/chunk_index") is None or r.get("data/file_index") is None:
            ds_findings.append(Finding("schema", "schema.missing_file", ERROR,
                                       "episode metadata names no data file", episode=i))
            continue
        rel = fill(data_tpl, chunk_index=int(r["data/chunk_index"]), file_index=int(r["data/file_index"]))
        fp = _below(root, rel)
        if fp is None:
            ds_findings.append(_bad_path(rel, i))
            continue
        if not os.path.isfile(fp):
            ds_findings.append(Finding("schema", "schema.missing_file", ERROR,
                                       f"data file missing: {os.path.relpath(fp, root)}", episode=i))
            continue
        if cached is None or cached[0] != fp:
            cached = fp, _open_data(fp)
        if isinstance(cached[1], Exception):
            ds_findings.append(Finding("schema", "schema.unreadable_file", ERROR,
                                       f"cannot read {os.path.relpath(fp, root)}: {cached[1]}", episode=i))
            continue
        sub = cached[1].rows(i)
        if not len(sub):
            # the episode may sit in another data file than meta/episodes says (stale data/file_index)
            if ep_where is None:
                ep_where = _episode_file_map(root)
            alt = ep_where.get(i)
            if alt and alt != fp:
                stale.append((i, os.path.relpath(fp, root), os.path.relpath(alt, root)))
                cached = alt, _open_data(alt)
                if isinstance(cached[1], Exception):
                    ds_findings.append(Finding("schema", "schema.unreadable_file", ERROR,
                                               f"cannot read {os.path.relpath(alt, root)}: {cached[1]}", episode=i))
                    continue
                sub = cached[1].rows(i)
        if not len(sub) and stale and i not in ep_where and len(ep_where) < len(cands):
            unchecked.append(i)  # stale index and only part of the data files are here: can't tell
            continue
        if not len(sub):
            ds_findings.append(Finding("schema", "schema.no_rows", ERROR,
                                       f"episode {i} is listed in meta/episodes but has no rows in "
                                       f"{os.path.relpath(fp, root)}", episode=i))
            continue
        if len(cands[i]) > 1 and "index" in sub.column_names:
            idx0 = int(sub.column("index").to_numpy().min())
            r = next((c for c in cands[i] if c.get("dataset_from_index") == idx0), r)
        vids = []
        for k in video_keys:
            ck, fk = f"videos/{k}/chunk_index", f"videos/{k}/file_index"
            if ck not in mcols:
                ds_findings.append(Finding("schema", "schema.missing_video_meta", ERROR,
                                           f"no video metadata for camera {k}", episode=i, camera=k))
                continue
            start, end = r.get(f"videos/{k}/from_timestamp"), r.get(f"videos/{k}/to_timestamp")
            if r.get(ck) is None or r.get(fk) is None or start is None:
                # Some v3 datasets leave a camera's columns empty for episodes
                # that camera did not record (BEHAVIOR-1K does this).
                ds_findings.append(Finding("schema", "schema.missing_video_meta", WARN,
                                           f"camera {k} has no video for this episode (empty metadata)",
                                           episode=i, camera=k))
                continue
            vrel = fill(video_tpl, video_key=k, chunk_index=int(r[ck]), file_index=int(r[fk]))
            vp = _below(root, vrel)
            if vp is None:
                ds_findings.append(_bad_path(vrel, i, k))
                continue
            if not os.path.isfile(vp):
                ds_findings.append(Finding("schema", "schema.missing_file", ERROR,
                                           f"video file missing: {os.path.relpath(vp, root)}",
                                           episode=i, camera=k))
                continue
            vids.append(VideoRef(key=k, kind="mp4", path=vp,
                                 from_ts=float(start),
                                 to_ts=float(end) if end is not None else float(start) + len(sub) / fps))
        L = int(r["length"]) if r.get("length") is not None else None
        ep = _episode_from_table(sub, i, fps, features, vids, L)
        _set_tasks(ep, sub, task_names, r.get("tasks"))
        lo, hi = r.get("dataset_from_index"), r.get("dataset_to_index")
        if lo is not None and hi is not None and "index" in sub.column_names:
            idx = sub.column("index").to_numpy()
            if int(idx.min()) != int(lo) or int(idx.max()) + 1 != int(hi):
                ep.load_findings.append(Finding(
                    "schema", "schema.index_range", ERROR,
                    f"rows have global index {int(idx.min())}..{int(idx.max())} but episode metadata says {lo}..{int(hi) - 1}",
                    episode=i))
        out.append(ep)
    if stale:
        eg = "; ".join(f"episode {i}: says {a}, rows are in {b}" for i, a, b in stale[:3])
        ds_findings.append(Finding(
            "schema", "schema.stale_file_index", WARN,
            f"meta/episodes points {len(stale)} episodes (episodes {_ranges([s[0] for s in stale])}) at the wrong "
            f"data file ({eg}). The rows exist, so a full load works, but loading a subset of episodes "
            f"(LeRobotDataset(episodes=[...])) reads the wrong file. Rewrite data/chunk_index and data/file_index "
            f"in meta/episodes", value=float(len(stale))))
    if unchecked:
        ds_findings.append(Finding(
            "schema", "schema.not_checked", INFO,
            f"{len(unchecked)} episodes not checked (episodes {_ranges(unchecked)}): because of the stale file "
            f"index their rows are in data files that were not downloaded. Audit the full dataset to include them",
            value=float(len(unchecked))))
    _check_video_segments(out, fps, ds_findings, features)
    return out


def _episode_file_map(root: str) -> dict[int, str]:
    """episode_index -> local data file holding its rows, reading only that one column of each file."""
    where: dict[int, str] = {}
    for fp in sorted(glob.glob(os.path.join(root, "data", "**", "*.parquet"), recursive=True)):
        try:
            col = pq.read_table(fp, columns=["episode_index"]).column("episode_index").to_numpy()
        except Exception:
            continue
        for e in np.unique(col):
            where.setdefault(int(e), fp)
    return where


def _check_video_segments(eps: list[Episode], fps: float, ds_findings: list[Finding], features: dict[str, Any]) -> None:
    """v3 packs many episodes into one mp4 and finds each by from/to timestamps. A segment whose
    length disagrees with the episode's rows, or that overlaps another episode's segment, makes
    LeRobot decode the wrong frames without any error (an edit that shifts both timestamps by a
    whole number of frames passes its timestamp tolerance check)."""
    by_file: dict[tuple[str, str], list[tuple[float, float, int]]] = {}
    for ep in eps:
        n = len(ep.t)
        for v in ep.videos:
            if v.kind != "mp4" or v.to_ts is None:
                continue
            tol = 1.5 / min(fps, declared_camera_fps(features, v.key) or fps)
            span = v.to_ts - v.from_ts
            early = v.from_ts < -1.5 / fps       # before the first picture, however few pictures the camera takes
            if early or abs(span - n / fps) > tol:
                short = n / fps - span
                if not early and short > 0:
                    # the segment is as long as the frames that were written: the recorder lost frames
                    # (the metadata is right, the video is short), so later frames play early
                    why = (f"about {short * fps:.0f} frames were lost while recording, so the picture runs ahead "
                           f"of the joints by up to {short:.1f} s (decode the video to see where)")
                else:
                    why = f"the metadata points at the wrong part of {os.path.basename(v.path)}"
                ds_findings.append(Finding(
                    "schema", "schema.video_span", ERROR,
                    f"camera {v.key}: episode {ep.index} has {n} rows ({n / fps:.2f} s) but its video segment is "
                    f"{v.from_ts:.3f}..{v.to_ts:.3f} s ({span:.2f} s): {why}", episode=ep.index, camera=v.key))
            by_file.setdefault((v.key, v.path), []).append((v.from_ts, v.to_ts, ep.index))
    for (key, path), segs in by_file.items():
        segs.sort()
        for (a0, a1, ea), (b0, b1, eb) in zip(segs, segs[1:], strict=False):
            if b0 < a1 - 0.5 / fps:
                for e, other in ((ea, eb), (eb, ea)):
                    ds_findings.append(Finding(
                        "schema", "schema.video_overlap", ERROR,
                        f"camera {key}: episode {e}'s video segment overlaps episode {other}'s in "
                        f"{os.path.basename(path)} ({a0:.2f}..{a1:.2f} s vs {b0:.2f}..{b1:.2f} s): one of them "
                        f"decodes the other's frames", episode=e, camera=key))
