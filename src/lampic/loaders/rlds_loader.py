"""Loader for RLDS datasets (Open X-Embodiment, DROID, BridgeData V2) stored as TFDS TFRecord shards.

No TensorFlow needed: a TFRecord file is a sequence of length-prefixed records, and each RLDS
episode is one tf.train.Example whose step features are flattened lists ("steps/observation/state"
holds T x D floats, "steps/observation/image" holds T JPEG/PNG byte strings). We read features.json
(written by TFDS next to the shards) for the names and shapes, and decode the protobuf wire format
directly. Episodes are read in shard order and reading stops once enough episodes are loaded.

Layout written by TFDS: <dir>/features.json, <dir>/dataset_info.json, <dir>/<name>-<split>.tfrecord-NNNNN-of-MMMMM
"""

from __future__ import annotations

import glob
import json
import os
import re
import struct

import numpy as np

from ..schema import ERROR, INFO, WARN, Dataset, Episode, Finding, VideoRef, tasks_per_row

# Control rates from each dataset's paper / OXE spreadsheet; RLDS itself does not record them.
KNOWN_FPS = {"droid": 15.0, "bridge": 5.0, "fractal20220817_data": 3.0, "kuka": 10.0, "taco_play": 15.0,
             "jaco_play": 10.0, "berkeley_autolab_ur5": 5.0, "language_table": 10.0, "toto": 30.0,
             "libero": 20.0, "furniture_bench": 10.0, "viola": 20.0, "austin": 20.0}

SHARD = re.compile(r"\.tfrecord(-\d+-of-\d+)?$")


# ---------------------------------------------------------------- TFRecord + protobuf wire format

def iter_records(path: str):
    """Yield the raw bytes of each record in a TFRecord file (CRCs are not checked). ValueError where it is cut."""
    left = os.path.getsize(path)
    with open(path, "rb") as f:
        while left:
            head = f.read(12)
            n = struct.unpack("<Q", head[:8])[0] if len(head) == 12 else 0
            left -= 12 + n + 4
            if len(head) < 12 or left < 0:      # before reading: a damaged length can ask for any amount of memory
                raise ValueError(f"{os.path.basename(path)} is cut off or damaged")
            data = f.read(n)
            f.seek(4, 1)
            yield data


def _varint(b: bytes, i: int) -> tuple[int, int]:
    out = shift = 0
    while True:
        c = b[i]
        i += 1
        out |= (c & 0x7F) << shift
        if c < 0x80:
            return out, i
        shift += 7


def _fields(b: bytes):
    """Yield (field number, wire type, value) for a protobuf message. Length-delimited values are
    returned as memoryview slices."""
    i, n = 0, len(b)
    mv = memoryview(b)
    while i < n:
        key, i = _varint(b, i)
        fn, wt = key >> 3, key & 7
        if wt == 0:
            v, i = _varint(b, i)
        elif wt == 1:
            v = mv[i:i + 8]
            i += 8
        elif wt == 2:
            ln, i = _varint(b, i)
            v = mv[i:i + ln]
            i += ln
            if i > n:
                raise ValueError("a field runs past the end of its record")
        elif wt == 5:
            v = mv[i:i + 4]
            i += 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wt}")
        yield fn, wt, v


def _signed(v: int) -> int:
    return v - (1 << 64) if v >= 1 << 63 else v


def _feature(b) -> tuple[str, object]:
    """tf.train.Feature -> ("bytes", [bytes]) | ("float", ndarray) | ("int", ndarray)."""
    for fn, _, lst in _fields(bytes(b)):
        lst = bytes(lst)
        if fn == 1:
            return "bytes", [bytes(v) for f2, _, v in _fields(lst) if f2 == 1]
        if fn == 2:
            parts = []
            for f2, _wt, v in _fields(lst):
                if f2 == 1:
                    parts.append(np.frombuffer(bytes(v), dtype="<f4"))
            return "float", (np.concatenate(parts) if parts else np.zeros(0, np.float32))
        if fn == 3:
            vals: list[int] = []
            for f2, wt, v in _fields(lst):
                if f2 != 1:
                    continue
                if wt == 0:
                    vals.append(_signed(v))
                else:  # packed
                    vb, j = bytes(v), 0
                    while j < len(vb):
                        x, j = _varint(vb, j)
                        vals.append(_signed(x))
            return "int", np.asarray(vals, dtype=np.int64)
    return "float", np.zeros(0, np.float32)


def parse_example(b: bytes) -> dict[str, tuple[str, object]]:
    """tf.train.Example bytes -> {feature key: (kind, values)}."""
    out: dict[str, tuple[str, object]] = {}
    for fn, _, feats in _fields(b):
        if fn != 1:
            continue
        for f2, _, entry in _fields(bytes(feats)):
            if f2 != 1:
                continue
            key, val = None, None
            for f3, _, v in _fields(bytes(entry)):
                if f3 == 1:
                    key = bytes(v).decode()
                elif f3 == 2:
                    val = v
            if key is not None and val is not None:
                out[key] = _feature(val)
    return out


# ---------------------------------------------------------------- features.json

def _walk_features(d: dict, prefix: str, out: dict[str, dict]) -> None:
    """Flatten TFDS features.json into {"steps/observation/state": {"kind", "dtype", "shape"}}."""
    if not isinstance(d, dict):
        return
    if "featuresDict" in d:
        for k, v in d["featuresDict"].get("features", {}).items():
            _walk_features(v, f"{prefix}/{k}" if prefix else k, out)
        return
    if "sequence" in d:
        _walk_features(d["sequence"].get("feature", {}), prefix, out)
        return
    if "image" in d:
        dims = d["image"].get("shape", {}).get("dimensions", [])
        out[prefix] = {"kind": "image", "dtype": "uint8", "shape": [int(x) if str(x).lstrip("-").isdigit() else -1 for x in dims]}
        return
    if "tensor" in d:
        t = d["tensor"]
        dims = t.get("shape", {}).get("dimensions", [])
        out[prefix] = {"kind": "tensor", "dtype": t.get("dtype", "float32"),
                       "shape": [int(x) if str(x).lstrip("-").isdigit() else -1 for x in dims]}
        return
    for _k, v in d.items():
        if isinstance(v, dict):
            _walk_features(v, prefix, out)


def read_features(root: str) -> dict[str, dict]:
    with open(os.path.join(root, "features.json"), encoding="utf-8") as f:
        spec = json.load(f)
    out: dict[str, dict] = {}
    _walk_features(spec, "", out)
    return out


# ---------------------------------------------------------------- dataset

def _shards(root: str) -> list[str]:
    if os.path.isfile(root):
        return [root]
    files = [p for p in glob.glob(os.path.join(root, "*")) if SHARD.search(p)]
    # train before val/test, then shard number
    return sorted(files, key=lambda p: ("-train." not in os.path.basename(p), os.path.basename(p)))


def _shard_plan(root: str, here: list[str]) -> list[tuple[str, int]]:
    """Every shard that the names of the shards HERE promise (toy-train.tfrecord-00001-of-00003), in order, with the
    number of episodes that dataset_info.json gives for it (0 when it doesn't say)."""
    try:
        with open(os.path.join(root, "dataset_info.json"), encoding="utf-8") as f:
            lengths = {s["name"]: [int(n) for n in s.get("shardLengths", [])] for s in json.load(f)["splits"]}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        lengths = {}
    plan: dict[str, int] = {}
    for p in here:
        m = re.fullmatch(r"(.*-(\w+)\.tfrecord-)(\d{5})-of-(\d{5})", p)
        total = int(m[4]) if m else 0
        ns = lengths.get(m[2], []) if m else []
        if not m or len(here) == 1:      # one shard named on the command line stands alone
            plan.setdefault(p, ns[int(m[3])] if m and len(ns) == total > int(m[3]) else 0)
            continue
        for k in range(total):
            plan.setdefault(f"{m[1]}{k:05d}-of-{m[4]}", ns[k] if len(ns) == total else 0)
    return list(plan.items())


def is_rlds(path: str) -> bool:
    d = path if os.path.isdir(path) else os.path.dirname(path)
    return os.path.isfile(os.path.join(d, "features.json")) and bool(_shards(path))


_TFDS_VER = re.compile(r"^\d+\.\d+\.\d+$")


def _guess_fps(root: str) -> float | None:
    d = os.path.abspath(root)
    if os.path.isfile(d):
        d = os.path.dirname(d)
    base = os.path.basename(d)
    candidates = [base.lower()]
    if _TFDS_VER.match(base):
        parent = os.path.basename(os.path.dirname(d))
        if parent:
            candidates.append(parent.lower())
    for p in candidates:
        for k, v in KNOWN_FPS.items():
            if re.search(rf"(^|[^a-z0-9]){re.escape(k)}([^a-z]|$)", p):
                return v
    return None


def _matrix(kind_vals, T: int) -> np.ndarray | None:
    kind, vals = kind_vals
    if kind == "bytes" or T <= 0:
        return None
    a = np.asarray(vals, dtype=np.float64)
    if a.size == 0 or a.size % T:
        return None
    return a.reshape(T, -1)


_TASK_FEATURE = re.compile(r"^steps/(observation/)?(natural_)?language_(instruction|text)$")


def _tasks(ex: dict, T: int) -> tuple[list[str], np.ndarray | None]:
    """The instruction of every step (LeRobot calls it the task)."""
    for k in sorted(ex, key=len):
        kind, vals = ex[k]
        if _TASK_FEATURE.match(k) and kind == "bytes" and len(vals) == T and any(vals):
            return tasks_per_row([v.decode("utf-8", errors="replace") for v in vals])
    return [], None


def _episode(ex: dict, feats: dict[str, dict], index: int, fps: float, video: bool) -> Episode:
    findings: list[Finding] = []
    # number of steps: any scalar step feature
    T = 0
    for k in ("steps/is_first", "steps/is_last", "steps/reward", "steps/discount"):
        if k in ex:
            T = len(ex[k][1])
            break
    if not T:
        for k, spec in feats.items():
            if k.startswith("steps/") and spec["kind"] == "tensor" and k in ex and ex[k][0] != "bytes":
                d = int(np.prod([max(s, 1) for s in spec["shape"]])) if spec["shape"] else 1
                T = len(ex[k][1]) // max(d, 1)
                break
    signals: dict[str, np.ndarray] = {}
    names: dict[str, list[str]] = {}
    obs_parts: list[tuple[str, np.ndarray]] = []
    action_dict: dict[str, np.ndarray] = {}
    videos: list[VideoRef] = []
    t = np.arange(T, dtype=np.float64) / fps
    for k, spec in feats.items():
        if not k.startswith("steps/") or k not in ex:
            continue
        short = k[len("steps/"):]
        if spec["kind"] == "image":
            if video and ex[k][0] == "bytes":
                frames = [(float(t[i]), b) for i, b in enumerate(ex[k][1][:T]) if b]
                if frames:
                    videos.append(VideoRef(key=short.replace("/", "."), kind="frames", frames=frames))
            continue
        if spec["dtype"] in ("string", "bool") or short in ("is_first", "is_last", "is_terminal", "discount", "reward"):
            continue
        shp = [max(x, 1) for x in spec.get("shape") or []]
        if (len(shp) >= 2 and int(np.prod(shp)) > 64) or int(np.prod(shp or [1])) > 256:
            continue  # depth maps stored as float tensors, language embeddings: not joint signals
        m = _matrix(ex[k], T)
        if m is None:
            if ex[k][0] != "bytes" and len(ex[k][1]):
                width = int(np.prod(shp or [1]))
                findings.append(Finding("schema", "schema.length_mismatch", ERROR,
                                        f"{k} has {len(ex[k][1]) / width:g} rows for {T} steps, so its values can't be "
                                        "matched to the steps", episode=index))
            continue
        if short == "action":
            signals["action"] = m
        elif short.startswith("action_dict/") or short.startswith("action/"):
            action_dict[short.split("/", 1)[1]] = m
        elif short.startswith("observation/"):
            obs_parts.append((short.split("/", 1)[1], m))
        else:
            signals[short.replace("/", ".")] = m
    # measured state: "state" if the dataset has one, else every numeric observation in order
    st = [p for p in obs_parts if p[0] in ("state", "proprio", "robot_state")]
    use = st[:1] or obs_parts
    if use:
        signals["observation.state"] = np.concatenate([m for _, m in use], axis=1)
        names["observation.state"] = [n if m.shape[1] == 1 else f"{n}[{i}]" for n, m in use for i in range(m.shape[1])]
    for n, m in obs_parts:
        signals[f"observation.{n}"] = m
        names[f"observation.{n}"] = [n if m.shape[1] == 1 else f"{n}[{i}]" for i in range(m.shape[1])]
    if "action" not in signals and action_dict:
        parts = list(action_dict.items())
        signals["action"] = np.concatenate([m for _, m in parts], axis=1)
        names["action"] = [n if m.shape[1] == 1 else f"{n}[{i}]" for n, m in parts for i in range(m.shape[1])]
    elif "action" in signals:
        a = signals["action"]
        nm = [f"action[{i}]" for i in range(a.shape[1])]
        # name action columns that equal a 1-wide action_dict entry (DROID: the last column is
        # action_dict/gripper_position), so the gripper check can find the gripper command
        for n, m in action_dict.items():
            if m.shape[1] == 1:
                for i in range(a.shape[1]):
                    if np.allclose(a[:, i], m[:, 0], atol=1e-6, equal_nan=True):
                        nm[i] = n
                        break
        names["action"] = nm
    for k in signals:
        names.setdefault(k, [f"{k}[{i}]" for i in range(signals[k].shape[1])])
    tasks, task_row = _tasks(ex, T)
    return Episode(index=index, fps=fps, t=t, frame_index=np.arange(T), signals=signals, names=names,
                   videos=videos, expected_length=T, load_findings=findings, tasks=tasks, task_row=task_row)


def load_rlds(path: str, episodes=None, max_episodes=None, fps: float | None = None, video: bool = True) -> Dataset:
    root = path if os.path.isdir(path) else os.path.dirname(path)
    feats = read_features(root)
    ds_findings: list[Finding] = []
    rate = fps or _guess_fps(root)
    if not rate:
        rate = 10.0
        ds_findings.append(Finding("schema", "schema.fps_unknown", WARN,
                                   "RLDS does not store the control rate and this dataset is not in the known list: "
                                   "assuming 10 Hz. Pass --fps for correct durations, idle times and camera lag"))
    wanted = set(episodes) if episodes is not None else None
    last = max(wanted, default=-1) if wanted is not None else float("inf")
    eps: list[Episode] = []

    def lost(i: int, why) -> None:
        if wanted is None or i in wanted:
            ds_findings.append(Finding("schema", "schema.unreadable_episode", ERROR, f"{why}", episode=i))

    first = 0        # number of the shard's first episode
    missing: list[str] = []
    for shard, n in _shard_plan(root, _shards(path)):
        if first > last or (max_episodes is not None and len(eps) >= max_episodes):
            break
        i = first
        try:
            if not os.path.isfile(shard):
                missing.append(os.path.basename(shard))
                continue
            for rec in iter_records(shard):
                if i > last or (max_episodes is not None and len(eps) >= max_episodes):
                    break
                if wanted is None or i in wanted:
                    try:
                        eps.append(_episode(parse_example(rec), feats, i, rate, video))
                    except Exception as e:  # noqa: BLE001  one damaged record must not lose the rest
                        lost(i, f"a record of {os.path.basename(shard)} is damaged ({type(e).__name__}: {e})")
                i += 1
            else:
                for j in range(i, first + n):
                    lost(j, f"{os.path.basename(shard)} holds {i - first} of the {n} episodes that dataset_info.json "
                            "gives for it")
        except ValueError as e:
            for j in range(i, max(i + 1, first + n)):
                lost(j, e)
            i += 1
        finally:
            first = max(i, first + n)
    if missing and episodes is None and max_episodes is None:
        ds_findings.append(Finding("schema", "schema.missing_file", WARN,
                                   f"{len(missing)} shard files are not here, for example {missing[0]}: their episodes were "
                                   "not checked", value=float(len(missing))))
    ds_findings.append(Finding("schema", "schema.rlds", INFO,
                               f"RLDS / TFRecord: {len(_shards(path))} shard file(s) here, {len(eps)} episodes loaded at {rate:g} Hz"))
    return Dataset(root=root, fmt="rlds", version="tfds", fps=rate, episodes=eps, stats={}, features={},
                   load_findings=ds_findings, robot_type=os.path.basename(os.path.normpath(root)))
