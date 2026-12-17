"""Loader for HDF5 robot teleop datasets: ALOHA/ACT raw files and robomimic multi-demo files.

Supported layouts:
1. ALOHA / ACT / Mobile ALOHA (one .hdf5/.h5 file = one episode):
   - /observations/qpos (or /obs/qpos, /observations/state, /qpos) -> observation.state
   - /action (or /actions) -> action
   - /observations/qvel, /observations/effort -> auxiliary signals if present
   - /observations/images/<cam> (uncompressed 4D RGB/CHW, 1D vlen JPEG bytes, or
     2D padded uint8 JPEG with optional /compress_len)
2. robomimic / mimicgen (one .hdf5/.h5 file containing /data/demo_0, /data/demo_1, ...):
   - /data/demo_i/actions (or action) -> action
   - /data/demo_i/obs/qpos or /obs/state, OR concatenated low-dim robot obs
     (preferring joint_pos + gripper_qpos when present) -> observation.state
   - /data/demo_i/obs/*_image (or /obs/images/*) -> camera VideoRefs
"""

from __future__ import annotations

import glob
import json
import os
import re
from typing import Any

import numpy as np

from ..schema import ERROR, WARN, Dataset, Episode, Finding, VideoRef

_NAT_RE = re.compile(r"(\d+)")
_IMG_NAME_HINT = re.compile(r"(image|img|rgb|cam|camera)", re.I)
_DEPTH_HINT = re.compile(r"(depth|mask|seg|pointcloud|pcd)", re.I)
_STATE_CANDIDATES = (
    "observations/qpos",
    "obs/qpos",
    "observations/state",
    "obs/state",
    "observations/joint_pos",
    "obs/joint_pos",
    "qpos",
    "state",
)
_ACTION_CANDIDATES = ("action", "actions")
_TS_CANDIDATES = (
    "timestamps",
    "timestamp",
    "observations/timestamps",
    "observations/timestamp",
    "obs/timestamps",
    "obs/timestamp",
)
_AUX_SIGNALS = (
    ("observations/qvel", "observation.velocity"),
    ("obs/qvel", "observation.velocity"),
    ("observations/effort", "observation.effort"),
    ("obs/effort", "observation.effort"),
)


def _natkey(s: str) -> list[Any]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in _NAT_RE.split(s)]


def _find_hdf5_files(path: str) -> list[str]:
    if os.path.isfile(path):
        return [path] if path.lower().endswith((".hdf5", ".h5")) else []
    hits = set()
    for ext in ("*.hdf5", "*.h5"):
        hits.update(glob.glob(os.path.join(path, ext)))
        hits.update(glob.glob(os.path.join(path, "**", ext), recursive=True))
    return sorted(hits, key=_natkey)


def is_hdf5(path: str) -> bool:
    return bool(_find_hdf5_files(path))


def _decode_str_list(val: Any) -> list[str] | None:
    if val is None:
        return None
    if isinstance(val, (bytes, str)):
        s = val.decode("utf-8", errors="ignore") if isinstance(val, bytes) else val
        try:
            parsed = json.loads(s)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except Exception:
            pass
        return [p.strip() for p in s.split(",") if p.strip()]
    if isinstance(val, (list, tuple, np.ndarray)):
        out = []
        for x in val:
            if isinstance(x, (bytes, np.bytes_)):
                out.append(x.decode("utf-8", errors="ignore"))
            else:
                out.append(str(x))
        return out or None
    return None


def _attr_names(obj, root, dim: int, fallback_prefix: str) -> list[str]:
    for holder in (obj, root):
        if holder is None:
            continue
        for key in ("joint_names", "motor_names", "names"):
            if key in holder.attrs:
                cand = _decode_str_list(holder.attrs[key])
                if cand and len(cand) == dim:
                    return cand
    return [f"{fallback_prefix}[{i}]" for i in range(dim)]


def _attr_fps(group, root, default: float | None = None) -> float | None:
    for holder in (group, root):
        if holder is None:
            continue
        for key in ("fps", "freq", "frequency", "control_freq"):
            if key in holder.attrs:
                try:
                    v = float(holder.attrs[key])
                    if v > 0:
                        return v
                except (TypeError, ValueError):
                    pass
        if "env_args" in holder.attrs:
            try:
                raw = holder.attrs["env_args"]
                if isinstance(raw, (bytes, np.bytes_)):
                    raw = raw.decode("utf-8", errors="ignore")
                env_args = json.loads(raw)
                cf = env_args.get("env_kwargs", {}).get("control_freq")
                if cf is not None and float(cf) > 0:
                    return float(cf)
            except Exception:
                pass
    return default


def _attr_robot_type(root) -> str | None:
    if root is None:
        return None
    for key in ("robot_type", "robot", "env_name"):
        if key in root.attrs:
            v = root.attrs[key]
            if isinstance(v, (bytes, np.bytes_)):
                return v.decode("utf-8", errors="ignore")
            return str(v)
    if "data" in root and hasattr(root["data"], "attrs") and "env_args" in root["data"].attrs:
        try:
            raw = root["data"].attrs["env_args"]
            if isinstance(raw, (bytes, np.bytes_)):
                raw = raw.decode("utf-8", errors="ignore")
            env_args = json.loads(raw)
            name = env_args.get("env_name")
            if name:
                return str(name)
        except Exception:
            pass
    return None


_TEXT_NAME_HINT = re.compile(r"(language|instruction|text|task|prompt|caption|annotation)", re.I)
_IMG_MAGIC = (b"\xff\xd8\xff", b"\x89PNG", b"RIFF", b"GIF8", b"BM")


def _looks_like_encoded_image(ds) -> bool:
    try:
        if len(ds) == 0:
            return False
        first = ds[0]
        if isinstance(first, np.ndarray):
            first = first.tobytes()
        elif isinstance(first, str):
            return False
        else:
            first = bytes(first)
        return any(first.startswith(m) for m in _IMG_MAGIC)
    except Exception:
        return False


def _is_image_dataset(name: str, ds) -> bool:
    import h5py

    if _DEPTH_HINT.search(name):
        return False
    if ds.ndim == 4:
        # (T, H, W, C) or (T, C, H, W)
        return (ds.shape[-1] in (1, 3, 4) and ds.shape[1] > 4 and ds.shape[2] > 4) or (
            ds.shape[1] in (1, 3, 4) and ds.shape[2] > 4 and ds.shape[3] > 4
        )
    if ds.ndim == 3 and ds.shape[1] > 8 and ds.shape[2] > 8 and ds.dtype == np.uint8:
        return True
    if ds.ndim == 1 and (h5py.check_vlen_dtype(ds.dtype) is not None or ds.dtype.kind in ("O", "S", "V")):
        # Encoded frames (JPEG/PNG bytes per step). Per-step text such as a
        # language instruction has the same storage type, so look at the bytes.
        if _TEXT_NAME_HINT.search(name):
            return False
        return _looks_like_encoded_image(ds)
    if ds.ndim == 2 and ds.dtype == np.uint8 and (_IMG_NAME_HINT.search(name) or ds.shape[1] >= 256):
        return True
    return False


def _to_2d_float(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 1:
        return a.reshape(-1, 1)
    if a.ndim > 2:
        return a.reshape(a.shape[0], -1)
    return a


def _extract_timestamps(group, n_rows: int, fallback_fps: float) -> tuple[np.ndarray, float]:
    import h5py

    for key in _TS_CANDIDATES:
        if key in group and isinstance(group[key], h5py.Dataset):
            raw = np.asarray(group[key][()], dtype=np.float64).reshape(-1)
            if len(raw) == n_rows and n_rows >= 2 and np.all(np.isfinite(raw)):
                dt = np.diff(raw)
                med = float(np.median(dt))
                # Pick the unit (s, ms, us, ns) that gives a plausible robot
                # rate (0.5 to 2000 Hz), preferring the one nearest 30 Hz.
                scale = 1.0
                if med > 0:
                    ok = [sc for sc in (1.0, 1e3, 1e6, 1e9) if 0.5 <= sc / med <= 2000.0]
                    if ok:
                        scale = min(ok, key=lambda sc: abs(np.log(sc / med / 30.0)))
                t = (raw - raw[0]) / scale
                dt_s = np.diff(t)
                med_s = float(np.median(dt_s))
                fps = (1.0 / med_s) if med_s > 0 else fallback_fps
                return t, fps
    t = np.arange(n_rows, dtype=np.float64) / fallback_fps
    return t, fallback_fps


def _collect_cameras(group, fp: str, t: np.ndarray, root=None) -> list[VideoRef]:
    import h5py

    videos: list[VideoRef] = []
    seen: set[str] = set()
    compress_len_ds = None
    for holder in (group, root):
        if holder is not None and "compress_len" in holder and isinstance(holder["compress_len"], h5py.Dataset):
            compress_len_ds = np.asarray(holder["compress_len"][()])
            break

    # 1. Explicit images subgroups: observations/images/* or obs/images/*
    for img_group_path in ("observations/images", "obs/images", "images"):
        if img_group_path in group and isinstance(group[img_group_path], h5py.Group):
            ig = group[img_group_path]
            cam_names = list(ig.keys())
            for ci, cam in enumerate(cam_names):
                obj = ig[cam]
                if not isinstance(obj, h5py.Dataset) or not _is_image_dataset(cam, obj):
                    continue
                vkey = cam if cam.startswith("observation.images.") else f"observation.images.{cam}"
                if vkey in seen:
                    continue
                seen.add(vkey)
                clen = None
                if compress_len_ds is not None:
                    if compress_len_ds.ndim == 2 and ci < compress_len_ds.shape[0]:
                        clen = compress_len_ds[ci].astype(np.int64)
                    elif compress_len_ds.ndim == 1 and len(cam_names) == 1:
                        clen = compress_len_ds.astype(np.int64)
                videos.append(VideoRef(
                    key=vkey,
                    kind="hdf5",
                    path=fp,
                    dataset_path=obj.name,
                    compress_len=clen,
                    timestamps=t if len(t) == obj.shape[0] else None,
                ))

    # 2. Direct image datasets under obs/ or observations/ (robomimic style: obs/agentview_image)
    for obs_path in ("obs", "observations"):
        if obs_path in group and isinstance(group[obs_path], h5py.Group):
            og = group[obs_path]
            for k in sorted(og.keys()):
                obj = og[k]
                if not isinstance(obj, h5py.Dataset) or not _is_image_dataset(k, obj):
                    continue
                vkey = k if k.startswith("observation.images.") else f"observation.images.{k}"
                if vkey in seen:
                    continue
                seen.add(vkey)
                videos.append(VideoRef(
                    key=vkey,
                    kind="hdf5",
                    path=fp,
                    dataset_path=obj.name,
                    timestamps=t if len(t) == obj.shape[0] else None,
                ))
    return videos


def _load_episode_group(
    group,
    root,
    fp: str,
    ep_index: int,
    fps_override: float | None,
    default_fps: float,
) -> Episode:
    import h5py

    findings: list[Finding] = []
    signals: dict[str, np.ndarray] = {}
    names: dict[str, list[str]] = {}

    # Action
    action_ds = None
    for cand in _ACTION_CANDIDATES:
        if cand in group and isinstance(group[cand], h5py.Dataset):
            action_ds = group[cand]
            break
    if action_ds is not None:
        A = _to_2d_float(action_ds[()])
        signals["action"] = A
        names["action"] = _attr_names(action_ds, root, A.shape[1], "action")

    # State: direct qpos/state first
    state_ds = None
    for cand in _STATE_CANDIDATES:
        if cand in group and isinstance(group[cand], h5py.Dataset):
            state_ds = group[cand]
            break

    if state_ds is not None:
        S = _to_2d_float(state_ds[()])
        signals["observation.state"] = S
        names["observation.state"] = _attr_names(state_ds, root, S.shape[1], "qpos")
    else:
        # Robomimic style: assemble observation.state from low-dim robot obs datasets
        obs_group = None
        for p in ("obs", "observations"):
            if p in group and isinstance(group[p], h5py.Group):
                obs_group = group[p]
                break
        if obs_group is not None:
            lowdim: dict[str, np.ndarray] = {}
            for k in sorted(obs_group.keys()):
                obj = obs_group[k]
                if not isinstance(obj, h5py.Dataset):
                    continue
                if _is_image_dataset(k, obj) or _DEPTH_HINT.search(k):
                    continue
                if not (np.issubdtype(obj.dtype, np.floating) or np.issubdtype(obj.dtype, np.integer)):
                    continue
                if obj.ndim not in (1, 2):
                    continue
                lowdim[k] = _to_2d_float(obj[()])

            # Prefer joint_pos + gripper_qpos if present, then robot* keys, else all non-object keys
            joint_keys = [k for k in lowdim if ("joint_pos" in k or "gripper" in k) and "vel" not in k]
            joint_keys.sort(key=lambda k: (1 if "gripper" in k.lower() else 0, k))
            if not joint_keys:
                joint_keys = [k for k in lowdim if k.startswith("robot") and "vel" not in k]
            if not joint_keys:
                joint_keys = [k for k in lowdim if k not in ("object", "timestamps", "timestamp")]
            if joint_keys:
                lengths = {lowdim[k].shape[0] for k in joint_keys}
                if len(lengths) == 1:
                    S = np.concatenate([lowdim[k] for k in joint_keys], axis=1)
                    snames = []
                    for k in joint_keys:
                        d = lowdim[k].shape[1]
                        snames.extend(f"{k}[{j}]" for j in range(d))
                    signals["observation.state"] = S
                    names["observation.state"] = snames

    # Optional auxiliary signals (qvel, effort)
    for path_key, feat_name in _AUX_SIGNALS:
        if feat_name in signals:
            continue
        if path_key in group and isinstance(group[path_key], h5py.Dataset):
            M = _to_2d_float(group[path_key][()])
            if M.size > 0:
                signals[feat_name] = M
                names[feat_name] = _attr_names(group[path_key], root, M.shape[1], feat_name)

    if not signals:
        raise ValueError(f"no numeric state or action datasets found in {group.name}")

    # Align row count check across signals
    row_counts = {k: v.shape[0] for k, v in signals.items()}
    if len(set(row_counts.values())) > 1:
        findings.append(Finding(
            "schema", "schema.shape_mismatch", ERROR,
            f"signal lengths disagree: {row_counts}", episode=ep_index,
        ))
    n_rows = row_counts.get("observation.state", next(iter(row_counts.values())))

    if "action" not in signals:
        findings.append(Finding(
            "schema", "schema.no_action", WARN,
            "no action dataset found; action-vs-state checks skipped", episode=ep_index,
        ))

    ep_fps = fps_override or _attr_fps(group, root, default=default_fps) or default_fps
    t, ep_fps = _extract_timestamps(group, n_rows, ep_fps)
    videos = _collect_cameras(group, fp, t, root=root)

    return Episode(
        index=ep_index,
        fps=float(ep_fps),
        t=t,
        frame_index=np.arange(n_rows, dtype=np.int64),
        signals=signals,
        names=names,
        videos=videos,
        expected_length=n_rows,
        load_findings=findings,
    )


def _is_robomimic_file(f) -> bool:
    import h5py

    if "data" not in f or not isinstance(f["data"], h5py.Group):
        return False
    return any(isinstance(f["data"][k], h5py.Group) for k in f["data"].keys())


def load_hdf5(
    path: str,
    episodes: list[int] | None = None,
    max_episodes: int | None = None,
    fps: float | None = None,
) -> Dataset:
    import h5py

    files = _find_hdf5_files(path)
    if not files:
        raise ValueError(f"{path}: no .hdf5 or .h5 files found")
    root_dir = os.path.dirname(path) or "." if os.path.isfile(path) else path

    # Build flat index of (file_path, group_path_or_None, label, kind)
    entries: list[tuple[str, str | None, str, str]] = []
    robot_type: str | None = None
    kinds_seen: set[str] = set()
    ds_findings: list[Finding] = []

    for fp in files:
        rel = os.path.relpath(fp, root_dir)
        try:
            with h5py.File(fp, "r") as f:
                if robot_type is None:
                    robot_type = _attr_robot_type(f)
                if "data" in f and isinstance(f["data"], h5py.Group) and len(f["data"].keys()) == 0 \
                        and not any(isinstance(f[k], h5py.Dataset) for k in f.keys()):
                    raise ValueError("the /data group holds no demos (an empty file: every demo was filtered "
                                     "out or the conversion failed)")
                if _is_robomimic_file(f):
                    kinds_seen.add("robomimic")
                    demos = sorted(
                        [k for k in f["data"].keys() if isinstance(f["data"][k], h5py.Group)],
                        key=_natkey,
                    )
                    for d in demos:
                        lbl = d if len(files) == 1 else f"{rel}::{d}"
                        entries.append((fp, f"data/{d}", lbl, "robomimic"))
                else:
                    kinds_seen.add("aloha")
                    entries.append((fp, None, rel, "aloha"))
        except Exception as e:
            # Keep a placeholder so later files keep their numbers and the
            # error is reported under this file's own name.
            idx = len(entries)
            entries.append((fp, None, rel, "unreadable"))
            ds_findings.append(Finding("schema", "schema.unreadable_episode", ERROR,
                                       f"{rel}: {e}", episode=idx))

    ep_map_path = os.path.join(root_dir, ".lampic_episode_map.json")
    ep_map: dict[str, int] = {}
    if os.path.isfile(ep_map_path):
        try:
            import json as _json
            ep_map = _json.loads(open(ep_map_path, encoding="utf-8").read())
        except Exception:
            ep_map = {}

    indexed_entries = []
    for i, entry in enumerate(entries):
        fp, grp_path, lbl, kind = entry
        rel_key = os.path.relpath(fp, root_dir).replace(os.sep, "/")
        ep_i = int(ep_map[rel_key]) if (grp_path is None and rel_key in ep_map) else i
        indexed_entries.append((ep_i, entry))
    if episodes is not None:
        wanted = set(episodes)
        indexed_entries = [(ep_i, e) for ep_i, e in indexed_entries if ep_i in wanted]
    if max_episodes is not None:
        indexed_entries = indexed_entries[:max_episodes]

    eps: list[Episode] = []
    labels: dict[int, str] = {}
    for ep_i, (fp, grp_path, lbl, kind) in indexed_entries:
        labels[ep_i] = lbl
        if kind == "unreadable":
            continue
        try:
            with h5py.File(fp, "r") as f:
                grp = f[grp_path] if grp_path else f
                parent_meta = f["data"] if (grp_path and "data" in f) else f
                default_fps = 20.0 if kind == "robomimic" else 30.0
                ep_default = _attr_fps(parent_meta, f, default=default_fps) or default_fps
                eps.append(_load_episode_group(grp, f, fp, ep_i, fps_override=fps, default_fps=ep_default))
        except Exception as e:
            ds_findings.append(Finding("schema", "schema.unreadable_episode", ERROR,
                                       f"{lbl}: {e}", episode=ep_i))

    ds_fps = float(np.median([e.fps for e in eps])) if eps else float(fps or 30.0)
    version = next(iter(kinds_seen)) if len(kinds_seen) == 1 else ("mixed" if kinds_seen else "hdf5")
    return Dataset(
        root=root_dir,
        fmt="hdf5",
        version=version,
        fps=ds_fps,
        episodes=eps,
        load_findings=ds_findings,
        robot_type=robot_type,
        episode_labels=labels,
    )
