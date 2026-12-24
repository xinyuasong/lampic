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

import contextlib
import glob
import json
import os
import posixpath
import re
from typing import Any

import numpy as np

from .._paths import _id, below, episode_numbers
from ..schema import ERROR, WARN, Dataset, Episode, Finding, VideoRef, tasks_per_row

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


# rates a robot is recorded at; anything else in a file is a mistake or another unit
_MIN_HZ, _MAX_HZ = 0.5, 2000.0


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


def _attr_fps(*holders) -> float | None:
    """The frame rate that the first of HOLDERS (groups of the file) gives."""
    for holder in holders:
        if holder is None:
            continue
        for key in ("fps", "freq", "frequency", "control_freq"):
            if key in holder.attrs:
                try:
                    v = float(holder.attrs[key])
                    if _MIN_HZ <= v <= _MAX_HZ:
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
                if cf is not None and _MIN_HZ <= float(cf) <= _MAX_HZ:
                    return float(cf)
            except Exception:
                pass
    return None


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
    return bool(ds.ndim == 2 and ds.dtype == np.uint8 and (_IMG_NAME_HINT.search(name) or ds.shape[1] >= 256))


_FIXED = re.compile(r"limits?|ranges?|bounds?|calib|offsets?|scales?", re.I)        # numbers of the robot, not of a frame
_JOINTS = re.compile(r"qpos|joint|(?:^|_)arm(?:$|_)", re.I)


def _is_low_dim(name: str, obj) -> bool:
    """Numbers per row, such as joint positions, and not pictures."""
    import h5py

    return isinstance(obj, h5py.Dataset) and obj.dtype.kind in "iuf" and obj.ndim in (1, 2) \
        and not _DEPTH_HINT.search(name) and not _is_image_dataset(name, obj)


def _to_2d_float(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 1:
        return a.reshape(-1, 1)
    if a.ndim > 2:
        return a.reshape(a.shape[0], -1)
    return a


def _clock_unit(first: float, step: float, expected_fps: float) -> float:
    """How many of the clock's units make a second: 1, 1e3 (ms), 1e6 (us) or 1e9 (ns)."""
    fits = [u for u in (1.0, 1e3, 1e6, 1e9) if _MIN_HZ <= u / step <= _MAX_HZ]
    # seconds since 1970: a date between 2001 and 2096. A clock that counts from when the computer was switched on
    # can look like one in the wrong unit, but then its rate is no robot's
    dates = [u for u in (1.0, 1e3, 1e6, 1e9) if 1e9 <= first / u <= 4e9]
    if dates and (not fits or dates[0] == fits[0] == 1.0 or fits == dates):
        return dates[0]
    # a step of 1000 us is 1 kHz or 1 Hz: robots record at the first, not at the second, unless the file says so
    near = expected_fps if expected_fps < 5 else max(expected_fps, 40.0)
    return min(fits, key=lambda u: abs(np.log(u / step / near))) if fits else 1.0


def _extract_timestamps(group, n_rows: int, fallback_fps: float, ep_index: int,
                        findings: list[Finding]) -> tuple[np.ndarray, float | None]:
    """Seconds since the start and the frame rate, from the first clock that can be used. NaN and infinite
    timestamps in it are kept, for the clock check. No clock: the times follow FALLBACK_FPS and the rate is None."""
    import h5py

    wrong: tuple[str, int] | None = None
    empty = False
    for key in _TS_CANDIDATES if n_rows >= 2 else ():
        obj = group.get(key)
        if not isinstance(obj, h5py.Dataset) or obj.dtype.kind not in "iuf":
            continue
        raw = np.asarray(obj[()]).reshape(-1)
        if len(raw) != n_rows:
            if len(raw) > 1:   # a single value is a start time, not a clock
                wrong = wrong or (key, len(raw))
            continue
        if not np.isfinite(raw).any():
            empty = True
            continue
        first = raw[np.isfinite(raw)][0]
        if raw.dtype.kind == "u":
            raw, first = raw.astype(np.int64), np.int64(first)
        with np.errstate(invalid="ignore"):
            since = (raw - first).astype(np.float64)      # subtract first: nanoseconds since 1970 don't fit a float
            dt = np.diff(since)
        dt = dt[np.isfinite(dt)]
        if first in (0, 1) and len(dt) == n_rows - 1 and (dt == 1).all():
            continue           # 0, 1, 2, ...: a row number
        step = float(np.median(dt)) if len(dt) else 0.0
        unit = _clock_unit(float(first), step, fallback_fps) if step > 0 else 1.0
        return since / unit, unit / step if step > 0 else None
    if empty:
        return np.full(n_rows, np.nan), None
    if wrong:
        findings.append(Finding(
            "schema", "schema.timestamp_length", WARN,
            f"'{wrong[0]}' holds {wrong[1]} timestamps for {n_rows} rows, so the recorded clock can't be matched to the "
            f"readings: gaps and jumps in time were not checked", episode=ep_index, value=float(wrong[1] - n_rows)))
    return np.arange(n_rows, dtype=np.float64) / fallback_fps, None


def _collect_cameras(group, t: np.ndarray) -> list[VideoRef]:
    import h5py

    videos: dict[str, VideoRef] = {}
    # images/<camera> first, then pictures that sit directly in obs/ (robomimic: obs/agentview_image)
    for where in ("observations/images", "obs/images", "images", "obs", "observations"):
        holder = group.get(where)
        if not isinstance(holder, h5py.Group):
            continue
        for name in sorted(holder):
            obj = holder.get(name)
            key = name if name.startswith("observation.images.") else f"observation.images.{name}"
            if key in videos or not isinstance(obj, h5py.Dataset) or not _is_image_dataset(name, obj):
                continue
            # obj.file and not the file we opened: in a merged file each demo can be a link to its own file
            videos[key] = VideoRef(key=key, kind="hdf5", path=obj.file.filename, dataset_path=obj.name,
                                   timestamps=t if len(t) == obj.shape[0] else None)
    return list(videos.values())


_TASK_KEYS = ("language_instruction", "natural_language_instruction", "instruction", "language", "task_description", "task")


def _text(val: Any) -> str | None:
    if isinstance(val, np.ndarray) and val.size == 1:
        val = val.reshape(-1)[0]
    if isinstance(val, bytes):
        val = val.decode("utf-8", errors="replace")
    return val.strip() or None if isinstance(val, str) else None


def _task(group, root, n_rows: int) -> tuple[list[str], np.ndarray | None]:
    """What the robot was told to do, or [], and which of these texts each row has when there is one per row. LIBERO
    keeps the text in the problem_info attribute of /data."""
    import h5py

    for holder in (group, root.get("data"), root):
        if not isinstance(holder, (h5py.Group, h5py.File)):
            continue
        for key in _TASK_KEYS:
            obj = holder.get(key)
            found = _text(holder.attrs.get(key)) or (
                _text(obj[()]) if isinstance(obj, h5py.Dataset) and obj.size == 1 else None)
            if found:
                return [found], None
            if isinstance(obj, h5py.Dataset) and obj.size == n_rows and obj.dtype.kind in "SO":
                texts = [_text(v) for v in np.asarray(obj[()]).reshape(-1)]
                if any(texts):
                    return tasks_per_row([t or "default" for t in texts])
        try:
            info = json.loads(_text(holder.attrs.get("problem_info")) or "{}")
            if found := _text(info.get("language_instruction")):
                return [found], None
        except (ValueError, AttributeError):
            pass
    return [], None


def _load_episode_group(
    group,
    root,
    ep_index: int,
    fps_override: float | None,
    default_fps: float,
    assumed: list[float],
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
                if _is_low_dim(k, obj):
                    lowdim[k] = _to_2d_float(obj[()])

            # Prefer joint_pos + gripper_qpos if present, then robot* keys, else all non-object keys
            joint_keys = [k for k in lowdim if ("joint_pos" in k or "gripper" in k) and "vel" not in k]
            joint_keys.sort(key=lambda k: (1 if "gripper" in k.lower() else 0, k))
            if not joint_keys:
                joint_keys = [k for k in lowdim if k.startswith("robot") and "vel" not in k]
            readings = bool(joint_keys)     # by their names. Of the rest, some may not have a row for each frame
            if not joint_keys:
                joint_keys = [k for k in lowdim if k not in ("object", "timestamps", "timestamp")]
            if joint_keys:
                rows = {k: lowdim[k].shape[0] for k in joint_keys}
                if len(set(rows.values())) > 1:
                    joint_keys = [k for k in joint_keys if not _FIXED.search(k)] or joint_keys
                    rows = {k: rows[k] for k in joint_keys}
                if len(set(rows.values())) > 1:
                    # one row per command is the right length; without commands, the length most of them have
                    n = len(signals["action"]) if "action" in signals else None
                    if n not in rows.values():
                        n = max(rows.values(), key=lambda m: (list(rows.values()).count(m), m))
                    lost = [k for k in joint_keys if rows[k] != n]
                    joint_keys = [k for k in joint_keys if rows[k] == n]
                    if readings or any(_JOINTS.search(k) for k in lost):
                        findings.append(Finding(
                            "schema", "schema.shape_mismatch", ERROR,
                            f"signal lengths disagree: {rows}. Only those with {n} rows were checked", episode=ep_index))
                signals["observation.state"] = np.concatenate([lowdim[k] for k in joint_keys], axis=1)
                names["observation.state"] = [f"{k}[{j}]" for k in joint_keys for j in range(lowdim[k].shape[1])]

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

    tasks, task_row = _task(group, root, n_rows)
    said = fps_override or _attr_fps(group, root.get("data"), root)
    t, measured = _extract_timestamps(group, n_rows, said or default_fps, ep_index, findings)
    ep_fps = measured or said or default_fps
    if not (measured or said):
        assumed.append(default_fps)

    return Episode(
        index=ep_index,
        fps=float(ep_fps),
        t=t,
        frame_index=np.arange(n_rows, dtype=np.int64),
        signals=signals,
        names=names,
        videos=_collect_cameras(group, t),
        expected_length=n_rows,
        load_findings=findings,
        tasks=tasks,
        task_row=task_row,
    )


# What a link in an HDF5 file is good for, by where it sits
_SIDE, _READ, _ROWS = 0, 1, 2       # nothing Lampic reads; pictures, clock or text; joints, commands or a whole episode
_READ_NAMES = {c.split("/")[0] for c in (*_STATE_CANDIDATES, *_ACTION_CANDIDATES, *_TS_CANDIDATES)} | {"images", *_TASK_KEYS}


def _link_use(where: str, known: set[str]) -> int:
    """_SIDE, _READ or _ROWS for a link at the path WHERE ('/observations/qpos', '/data/demo_0/actions') in a file
    that holds something at the paths KNOWN."""
    parts, demo = where.strip("/").split("/"), "/"
    if parts[0] == "data":
        parts, demo = parts[2:], "/".join(["", *parts[:2], ""])
    path = "/".join(parts)
    if not path or any(f"{c}/".startswith(f"{path}/") for c in (*_STATE_CANDIDATES, *_ACTION_CANDIDATES)):
        return _ROWS
    if parts[0] in ("obs", "observations") and len(parts) == 2 and not _IMG_NAME_HINT.search(parts[1]) \
            and path not in _TS_CANDIDATES and not any(demo + c in known for c in _STATE_CANDIDATES):
        return _ROWS        # robomimic: the state is put together from what is in obs/
    return _READ if parts[0] in _READ_NAMES else _SIDE


def _other_names(where: str, aliases: list[tuple[str, str]]) -> set[str]:
    """Every path that leads to or through WHERE, given what has a second name in the file: (that name, the path it
    stands for)."""
    names, todo = {where}, [where]
    while todo and len(names) < 1000:
        n = todo.pop()
        for alias, target in aliases:
            new = alias if f"{target}/".startswith(f"{n}/") else alias + n[len(target):] if n.startswith(f"{target}/") else n
            if new not in names:
                names.add(new)
                todo.append(new)
    return names


def _linked_file(name: str, linker: str, root: str, needed: bool = True) -> str | None:
    """The file that HDF5 opens for a link to NAME in the file LINKER. Raises when it isn't in the dataset's own
    folder ROOT: a link can name any file on this computer, and `lampic export` would copy what it holds.
    None: the file is nowhere, and it isn't NEEDED."""
    if re.match(r"[\\/]([\\/]|\?\?)", name):      # Windows takes /\host for \\host, and asking for it signs in there
        raise ValueError(f"it links to {name!r}, on another computer")
    if re.match(r"[A-Za-z]:(?![\\/])", name):       # C:x.h5 is x.h5 in whatever folder Lampic was started from
        raise ValueError(f"it links to {name!r}, outside the dataset's folder, and Lampic does not follow such links")
    folder = os.path.dirname(os.path.abspath(linker))
    # like HDF5: as written, and for a full path that is not there a file of that name next to the linking file (a
    # folder that was moved). Not for `sub/x.h5`: HDF5 then goes on to other folders, and the check would be of another file
    last = os.path.basename(name)
    names = [name, last] if name.startswith(("/", os.sep)) or os.path.isabs(name) else [name]
    target = next((p for p in (os.path.normpath(os.path.join(folder, n)) for n in names) if os.path.isfile(p)), None)
    if target is None:
        # where HDF5 looks next: the folder that Lampic was started from, and the one that the linking file is really in
        real = os.path.dirname(os.path.realpath(linker))
        if needed or any(os.path.isfile(os.path.join(d, names[-1])) for d in (os.curdir, real)):
            raise ValueError(f"it links to {name!r}, which is not there")
        return None
    found = below(target, os.path.abspath(root))
    if found is None:
        raise ValueError(f"it links to {name!r}, outside the dataset's folder, and Lampic does not follow such links")
    return found


def _links(f) -> list[tuple[int, str, bool]]:
    """Every link from the open HDF5 file F to another file: (what it is good for, the file's name, is it a virtual
    dataset)."""
    import h5py

    found: list[tuple[str, str, bool]] = []
    aliases: list[tuple[str, str]] = []
    known: set[str] = set()
    groups, first_name = [("", f["/"])], {}
    while groups:
        at, grp = groups.pop()
        for name in grp:
            where = f"{at}/{name}"
            known.add(where)
            link = grp.get(name, getlink=True)
            if isinstance(link, h5py.ExternalLink):
                found.append((where, link.filename, False))
            elif isinstance(link, h5py.SoftLink):
                aliases.append((where, posixpath.normpath(posixpath.join(at or "/", link.path))))
            if not isinstance(link, h5py.HardLink):
                continue  # a soft link's target in this file is visited by its own hard link
            obj = grp[name]
            if isinstance(obj, (h5py.Group, h5py.Dataset)):
                same = first_name.setdefault(h5py.h5o.get_info(obj.id).addr, where)
                if same != where:
                    aliases.append((where, same))
                    continue
            if isinstance(obj, h5py.Group):
                groups.append((where, obj))
            elif isinstance(obj, h5py.Dataset) and obj.external:
                raise ValueError(f"{obj.name} keeps its data in a raw file, and Lampic does not read those")
            elif isinstance(obj, h5py.Dataset) and obj.is_virtual:
                for src in obj.virtual_sources():
                    if "%" in src.file_name:
                        raise ValueError(f"{obj.name} links to files by a pattern ({src.file_name!r}), and "
                                         "Lampic does not follow those")
                    if src.file_name != ".":
                        found.append((where, src.file_name, True))
    known.update(*(_other_names(k, aliases) for k in sorted(known) if aliases and k.endswith(_STATE_CANDIDATES)))
    return [(max(_link_use(w, known) for w in _other_names(where, aliases)), name, virtual) for where, name, virtual in found]


def _linked_files(path: str, root: str) -> dict[str, int]:
    """The other files that this HDF5 file takes data from, and what for. Raises if any of it is outside the folder ROOT."""
    import h5py

    first = os.path.abspath(path)
    todo, files = [(first, -1)], {}
    while todo:
        fp, use = todo.pop()
        if files.get(fp, -2) >= use:
            continue
        files[fp] = use
        with h5py.File(fp, "r") as f:
            for own, name, virtual in _links(f):
                here = own if fp == first else use
                target = _linked_file(name, fp, root, needed=virtual or fp != first or here != _SIDE)
                if target is not None:
                    todo.append((target, here))
    del files[first]
    return files


def _has_rows(f) -> bool:
    """Does the open file F have joints or commands at its top, as a file with one episode does?"""
    import h5py

    if any(isinstance(f.get(c), h5py.Dataset) for c in (*_STATE_CANDIDATES, *_ACTION_CANDIDATES)):
        return True
    obs = next((f[g] for g in ("obs", "observations") if isinstance(f.get(g), h5py.Group)), {})
    return any(_is_low_dim(k, obs.get(k)) for k in obs)


def _key(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))


def _which(obj) -> tuple:
    """The same for one group or dataset under all its names, also when it is reached by a link from another file."""
    import h5py

    path = obj.file.filename
    return _id(path) or _key(path), h5py.h5o.get_info(obj.id).addr


def _kept_in(ds, root: str, depth: int = 0) -> dict[tuple, float]:
    """Where the numbers of the dataset DS are: {dataset: how much of it DS uses, 1.0 for all}. A virtual dataset holds
    none itself. Only for files whose links have been checked by _linked_files()."""
    import h5py

    if not ds.is_virtual:
        return {_which(ds): 1.0}
    if depth > 8:
        raise ValueError(f"{ds.name} links in a circle")
    out: dict[tuple, float] = {}
    for src in ds.virtual_sources():
        with contextlib.ExitStack() as files:
            f = ds.file if src.file_name == "." else files.enter_context(
                h5py.File(_linked_file(src.file_name, ds.file.filename, root), "r"))
            held, picked = f[src.dset_name], src.src_space
            part = 1.0 if picked.get_select_type() == h5py.h5s.SEL_ALL else picked.get_select_npoints() / max(held.size, 1)
            for k, v in _kept_in(held, root, depth + 1).items():
                out[k] = out.get(k, 0.0) + part * v
    return out


def _rows_of(grp, root: str) -> dict[tuple, float]:
    """The same for the joints and commands of the episode in the group GRP."""
    import h5py

    def first(names):
        return [grp[n] for n in names if isinstance(grp.get(n), h5py.Dataset)][:1]

    state = first(_STATE_CANDIDATES)
    if not state:       # robomimic: the state is put together from what is in obs/
        obs = next((grp[g] for g in ("obs", "observations") if isinstance(grp.get(g), h5py.Group)), {})
        state = [obs[k] for k in obs if _is_low_dim(k, obs.get(k))]
    out: dict[tuple, float] = {}
    for ds in (*first(_ACTION_CANDIDATES), *state):
        for k, v in _kept_in(ds, root).items():
            out[k] = max(out.get(k, 0.0), v)
    return out


def _lists_episodes(f, rows: set[tuple]) -> bool:
    """Does the open file F, which has no episode of its own, link to other files' episodes, or to their joints or
    commands (ROWS)? Then it is a list of them. One that only shares a calibration is an episode without joints."""
    import h5py

    todo = [(f, 0)]
    while todo:
        grp, deep = todo.pop()
        for name in grp:
            link = grp.get(name, getlink=True)
            obj = None if isinstance(link, h5py.SoftLink) else grp.get(name)
            if isinstance(link, h5py.ExternalLink):
                if isinstance(obj, h5py.Dataset) and _which(obj) in rows:
                    return True
                if isinstance(obj, h5py.Group) and (_has_rows(obj) or _is_robomimic_file(obj) or any(
                        isinstance(obj.get(k), h5py.Group) and _has_rows(obj[k]) for k in obj)):
                    return True
            elif isinstance(obj, h5py.Group) and deep < 8:
                todo.append((obj, deep + 1))
    return False


def _seen_elsewhere(entries: list[tuple[str, str | None, str, str]], root: str) -> tuple[set[int], set[tuple]]:
    """Files of one folder can link to each other's episodes (a train and a test list, commands in a file of their own).
    The places in ENTRIES of the ones whose joints and commands all get checked in another file's episode, so that each
    is checked once and none is lost, and where all joints and commands are kept."""
    import h5py

    rows: dict[int, dict[tuple, float]] = {}
    at_home: set[int] = set()       # the ones that keep all of it in their own file
    for i, (fp, at, _, kind) in enumerate(entries):
        if kind != "unreadable":
            with contextlib.suppress(Exception), h5py.File(fp, "r") as f:       # can't tell: it stays, and gets its message
                rows[i] = _rows_of(f[at] if at else f, root)
                if all(k[0] == _which(f["/"])[0] for k in rows[i]):
                    at_home.add(i)
    users: dict[tuple, set[int]] = {}
    for i, r in rows.items():
        for k in r:
            users.setdefault(k, set()).add(i)
    out: set[int] = set()
    for i in sorted(rows, key=lambda i: (i in at_home, i)):     # of two that are the same, the original stays
        r = rows[i]
        others = set.intersection(*(users[k] for k in r)) - out if r else set()
        others = {j for j in others if entries[j][0] != entries[i][0]}
        # a piece of a longer recording is not that recording, and the long one is done when all of it is in pieces
        if others and min(r.values()) >= 1 and all(sum(rows[j][k] for j in others) >= 1 for k in r):
            out.add(i)
    return out, set(users)


def _is_robomimic_file(f) -> bool:
    import h5py

    if "data" not in f or not isinstance(f["data"], h5py.Group):
        return False
    return any(isinstance(f["data"][k], h5py.Group) for k in f["data"])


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
    unreadable: dict[str, str] = {}
    links: dict[str, dict[str, int]] = {}      # the other files each file takes data from
    full: set[str] = set()                     # files with an episode of their own
    ds_findings: list[Finding] = []

    for fp in files:
        rel = os.path.relpath(fp, root_dir)
        try:
            links[_key(fp)] = {_key(t): use for t, use in _linked_files(fp, root_dir).items()}
            with h5py.File(fp, "r") as f:
                if robot_type is None:
                    robot_type = _attr_robot_type(f)
                if "data" in f and isinstance(f["data"], h5py.Group) and len(f["data"].keys()) == 0 \
                        and not any(isinstance(f.get(k), h5py.Dataset) for k in f):
                    raise ValueError("the /data group holds no demos (an empty file: every demo was filtered "
                                     "out or the conversion failed)")
                if _is_robomimic_file(f) or _has_rows(f):
                    full.add(_key(fp))
                if _is_robomimic_file(f):
                    kinds_seen.add("robomimic")
                    demos = sorted(
                        [k for k in f["data"] if isinstance(f["data"][k], h5py.Group)],
                        key=_natkey,
                    )
                    for d in demos:
                        lbl = d if len(files) == 1 else f"{rel}::{d}"
                        entries.append((fp, f"data/{d}", lbl, "robomimic"))
                else:
                    kinds_seen.add("aloha")
                    entries.append((fp, None, rel, "aloha"))
        except Exception as e:
            # a placeholder, so that later files keep their numbers
            entries.append((fp, None, rel, "unreadable"))
            unreadable[fp] = str(e)

    if any(links.values()):
        # not episodes: one whose joints and commands are all in another file's episode, a file that others link to and
        # that has none, and a list, which has none and links to the files that do
        twice, rows = _seen_elsewhere(entries, root_dir)
        no_episode = {t for to in links.values() for t in to if t not in full}
        for fp in files:
            if fp not in unreadable and _key(fp) not in full and full & set(links[_key(fp)]):
                with h5py.File(fp, "r") as f:
                    if _lists_episodes(f, rows):
                        no_episode.add(_key(fp))
        entries = [e for i, e in enumerate(entries) if i not in twice and _key(e[0]) not in no_episode]
    numbers = episode_numbers(root_dir, [e[0] if e[1] is None else None for e in entries])
    indexed_entries = sorted(zip(numbers, entries, strict=True), key=lambda x: x[0])
    if episodes is not None:
        wanted = set(episodes)
        indexed_entries = [(ep_i, e) for ep_i, e in indexed_entries if ep_i in wanted]
    if max_episodes is not None:
        indexed_entries = indexed_entries[:max_episodes]

    eps: list[Episode] = []
    assumed: list[float] = []       # the rate of each episode whose file gives none
    labels: dict[int, str] = {}
    for ep_i, (fp, grp_path, lbl, kind) in indexed_entries:
        labels[ep_i] = lbl
        if kind == "unreadable":
            ds_findings.append(Finding("schema", "schema.unreadable_episode", ERROR, f"{lbl}: {unreadable[fp]}",
                                       episode=ep_i))
            continue
        try:
            with h5py.File(fp, "r") as f:
                grp = f[grp_path] if grp_path else f
                eps.append(_load_episode_group(grp, f, ep_i, fps_override=fps,
                                               default_fps=20.0 if kind == "robomimic" else 30.0, assumed=assumed))
        except Exception as e:
            ds_findings.append(Finding("schema", "schema.unreadable_episode", ERROR,
                                       f"{lbl}: {e}", episode=ep_i))

    if assumed:
        ds_findings.append(Finding(
            "schema", "schema.fps_unknown", WARN,
            f"{len(assumed)} of {len(eps)} episodes don't say their frame rate: assuming {assumed[0]:g} Hz (the original "
            f"ALOHA code records at 50). Pass --fps for correct durations, idle times and camera lag",
            value=assumed[0]))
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
