"""Zarr replay buffers (Diffusion Policy / UMI layout), read without the zarr package.

Layout (diffusion_policy/common/replay_buffer.py):
  <root>/meta/episode_ends   int64, end row (exclusive) of each episode
  <root>/data/<key>          one array per signal, all with the same number of rows

The store can be a directory, a local .zip, or an https:// .zip (read with HTTP range requests,
so only the low-dimensional arrays of the chosen episodes are fetched, never the images).
Chunks are decoded with numcodecs (pip install numcodecs); zarr v2 format only.
"""

from __future__ import annotations

import io
import itertools
import json
import os
import re
import sys
import urllib.request
import zipfile

import numpy as np

from ..schema import ERROR, INFO, WARN, Dataset, Episode, Finding

# image-like arrays are skipped: UMI stores JPEG-XL frames, Push-T raw float images. A joint reading or a command has
# one row of numbers per frame, and a humanoid with hands has more of them than anything else that small.
_MAX_LOWDIM, _MAX_JOINTS = 64, 512
_READING = re.compile(r"(qpos|joint|eef|gripper|state|agent_pos|proprio)")
_RATE = re.compile(r"vel(?:ocity|$)|speed|accel|torque|effort|force", re.I)       # not where the robot is
_SKIP = re.compile(r"(demo_(start|end)_pose|timestamp)$")


class _HttpFile(io.RawIOBase):
    """Seekable read-only view of a remote file using HTTP Range requests."""

    def __init__(self, url: str):
        self.url, self.pos = url, 0
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.pos + n, self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
        self.pos += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


class _Store:
    """Key -> bytes over a directory, a zip file or a remote zip."""

    def __init__(self, path: str):
        self.zip = None
        self.prefix = ""
        if path.startswith(("http://", "https://")):
            self.zip = zipfile.ZipFile(io.BufferedReader(_HttpFile(path), buffer_size=1 << 20))
        elif os.path.isfile(path):
            self.zip = zipfile.ZipFile(path)
        else:
            self.root = path
        if self.zip is not None:
            self.names = set(self.zip.namelist())
            # zips made by zipping the .zarr folder carry it as a top-level directory
            groups = sorted((n for n in self.names if n.endswith("meta/episode_ends/.zarray")), key=len)
            if groups:
                self.prefix = groups[0][: -len("meta/episode_ends/.zarray")]

    def get(self, key: str) -> bytes | None:
        if self.zip is not None:
            k = self.prefix + key
            return self.zip.read(k) if k in self.names else None
        p = os.path.join(self.root, *key.split("/"))
        if not os.path.isfile(p):
            return None
        with open(p, "rb") as f:
            return f.read()

    def arrays(self, group: str) -> list[str]:
        if self.zip is not None:
            pre = self.prefix + group + "/"
            return sorted({n[len(pre):].split("/")[0] for n in self.names
                           if n.startswith(pre) and n.endswith("/.zarray") and n.count("/") == pre.count("/") + 1})
        d = os.path.join(self.root, group)
        return sorted(k for k in os.listdir(d) if os.path.isfile(os.path.join(d, k, ".zarray"))) if os.path.isdir(d) else []


def _stores(path: str) -> list[str]:
    """The .zarr folders directly inside PATH that hold a replay buffer."""
    return [p for d in sorted(os.listdir(path)) if d.endswith(".zarr")
            and os.path.isfile(os.path.join(p := os.path.join(path, d), "meta", "episode_ends", ".zarray"))]


def _find_root(path: str) -> str | None:
    if path.startswith(("http://", "https://")):
        return path if path.lower().endswith(".zip") else None
    if os.path.isfile(path) and path.lower().endswith(".zip"):
        try:
            with zipfile.ZipFile(path) as z:
                return path if any(n.endswith("meta/episode_ends/.zarray") for n in z.namelist()) else None
        except zipfile.BadZipFile:
            return None
    if os.path.isfile(os.path.join(path, "meta", "episode_ends", ".zarray")):
        return path
    return next(iter(_stores(path)), None) if os.path.isdir(path) else None


def is_zarr(path: str) -> bool:
    return _find_root(path) is not None


# Only plain compressors and numeric filters are decoded. Codecs such as
# "pickle" run code from the file, so a store that names one is refused.
_SAFE_CODECS = {"blosc", "zstd", "lz4", "zlib", "gzip", "bz2", "lzma", "delta", "fixedscaleoffset",
                "quantize", "packbits", "astype", "shuffle", "bitround", "crc32", "adler32"}
_MAX_READ_BYTES = 4 << 30  # one array read is capped at 4 GB


def _codec(cfg: dict, key: str):
    import numcodecs

    cid = str((cfg or {}).get("id", "")).lower()
    if cid not in _SAFE_CODECS:
        raise ValueError(f"{key}: codec {cid!r} is not allowed (lampic only decodes plain compressors; "
                         "codecs like pickle can run code from the file)")
    return numcodecs.get_codec(cfg)


def _read(store: _Store, key: str, rows: tuple[int, int] | None = None, missing: list[str] | None = None) -> np.ndarray:
    """Read array KEY (rows [a, b) along axis 0 if given) decoding only the chunks needed. The names of chunks that
    are not there go to MISSING; their rows hold the fill value."""
    meta = json.loads(store.get(f"{key}/.zarray"))
    if meta.get("zarr_format", 2) != 2:
        raise ValueError(f"{key}: only zarr format 2 is supported")
    shape, chunks = list(meta["shape"]), list(meta["chunks"])
    dtype = np.dtype(meta["dtype"])
    sep = meta.get("dimension_separator", ".")
    if sep not in (".", "/"):        # it goes into file names, so anything else could name a file somewhere else
        raise ValueError(f"{key}: dimension_separator {sep!r} is not one that Zarr has")
    comp = _codec(meta["compressor"], key) if meta.get("compressor") else None
    filters = [_codec(f, key) for f in (meta.get("filters") or [])]
    if dtype.kind == "O":
        raise ValueError(f"{key}: object arrays are not supported")
    a, b = rows if rows is not None else (0, shape[0])
    a, b = max(0, int(a)), min(int(shape[0]), int(b))
    out_shape = [max(0, b - a)] + shape[1:]
    if any(c <= 0 for c in chunks) or any(n < 0 for n in shape) or len(chunks) != len(shape):
        raise ValueError(f"{key}: impossible shape {shape} or chunks {chunks}")
    for size in (out_shape, chunks):
        nbytes = float(np.prod(size, dtype=np.float64)) * dtype.itemsize
        if nbytes > _MAX_READ_BYTES:
            raise ValueError(f"{key}: reading {nbytes / 1e9:.1f} GB at once is over lampic's limit")
    fill = meta.get("fill_value")
    out = np.full(out_shape, fill if fill is not None else 0, dtype=dtype)
    if b <= a:
        return out
    c0, c1 = a // chunks[0], (b - 1) // chunks[0]
    rest = [range((s + c - 1) // c) for s, c in zip(shape[1:], chunks[1:], strict=False)]
    for ci in range(c0, c1 + 1):
        for cj in itertools.product(*rest):
            idx = (ci,) + tuple(cj)
            raw = store.get(f"{key}/" + sep.join(str(i) for i in idx))
            if raw is None:
                if missing is not None:
                    missing.append(".".join(map(str, idx)))
                continue
            buf = comp.decode(raw) if comp else raw
            for f in reversed(filters):
                buf = f.decode(buf)
            chunk = np.frombuffer(buf, dtype=dtype).reshape(chunks, order=meta.get("order", "C"))
            # clip the chunk to the array edge and to the wanted rows
            sl_src, sl_dst = [], []
            for d, (i, c, s) in enumerate(zip(idx, chunks, shape, strict=False)):
                lo, hi = i * c, min((i + 1) * c, s)
                if d == 0:
                    lo2, hi2 = max(lo, a), min(hi, b)
                    sl_src.append(slice(lo2 - lo, hi2 - lo))
                    sl_dst.append(slice(lo2 - a, hi2 - a))
                else:
                    sl_src.append(slice(0, hi - lo))
                    sl_dst.append(slice(lo, hi))
            out[tuple(sl_dst)] = chunk[tuple(sl_src)]
    return out


def _guess_fps(keys: list[str], path: str) -> float | None:
    if any(k.startswith("robot0_") for k in keys) and any("camera0" in k for k in keys):
        return 59.94  # UMI: GoPro rate, kept through SLAM and the replay buffer
    if re.search(r"pusht", path, re.I):
        return 10.0
    return None


def load_zarr(path: str, episodes=None, max_episodes=None, fps: float | None = None) -> Dataset:
    try:
        import numcodecs  # noqa: F401
    except ImportError as e:
        if sys.version_info < (3, 11):      # numcodecs has no safe version there, so pip would install nothing
            raise ImportError("reading Zarr replay buffers needs Python 3.11 or newer") from e
        raise ImportError('reading Zarr replay buffers needs numcodecs: pip install "lampic[zarr]"') from e
    root = _find_root(path)
    store = _Store(root)
    findings: list[Finding] = []
    others = [os.path.basename(p) for p in _stores(path)[1:]] if os.path.isdir(path) and root != path else []
    if others:
        findings.append(Finding("schema", "schema.not_checked", WARN,
                                f"only {os.path.basename(root)} was checked. This folder also holds {', '.join(others[:5])}"
                                f"{f' and {len(others) - 5} more' if len(others) > 5 else ''}: audit each on its own"))
    gone: list[str] = []
    ends = _read(store, "meta/episode_ends", missing=gone).astype(np.int64)
    if gone:
        raise ValueError("meta/episode_ends is incomplete, so where each episode ends is not known")
    starts = np.concatenate([[0], ends[:-1]])
    keys = store.arrays("data")
    metas = {k: json.loads(store.get(f"data/{k}/.zarray")) for k in keys}

    def is_lowdim(k: str) -> bool:
        shape, moves = metas[k]["shape"], k == "action" or _READING.search(k)
        return (int(np.prod(shape[1:] or [1])) <= (_MAX_JOINTS if moves and len(shape) == 2 else _MAX_LOWDIM)
                and np.dtype(metas[k]["dtype"]).kind in "fiub" and not _SKIP.search(k))

    lowdim = [k for k in keys if is_lowdim(k)]
    images = [k for k in keys if k not in lowdim and len(metas[k]["shape"]) >= 3]
    guessed = _guess_fps(keys, root)
    rate = fps or guessed
    if rate is None:
        rate = 10.0
        findings.append(Finding("schema", "schema.fps_unknown", WARN,
                                "Zarr replay buffers do not store a rate; assumed 10 Hz (pass --fps)"))
    if images:
        findings.append(Finding("schema", "schema.zarr", INFO,
                                f"camera arrays not decoded for Zarr yet: {', '.join(images)} (video checks skipped)"))
    if unread := [f"{k} ({' x '.join(map(str, metas[k]['shape']))})" for k in keys
                  if k not in lowdim and k not in images and not _SKIP.search(k)]:
        findings.append(Finding("schema", "schema.not_checked", WARN if "action" in keys and "action" not in lowdim else INFO,
                                f"not read, so not checked: {', '.join(unread)}. Lampic reads one row of numbers per frame"))
    if "action" in keys:
        state_keys = ["state"] if "state" in lowdim else [k for k in lowdim if k != "action" and _READING.search(k)]
        state_keys = [k for k in state_keys if not _RATE.search(k)] or state_keys
        if not state_keys:
            others = [k for k in lowdim if k != "action"]
            findings.append(Finding("schema", "schema.no_state", WARN,
                                    "no array is named like a joint reading (state, qpos, agent_pos, eef, gripper), so the "
                                    "robot's state was not checked" + (f". The other arrays are {', '.join(others)}" if others else "")))
    else:
        state_keys = [k for k in lowdim if _READING.search(k)]
        state_keys = [k for k in state_keys if not _RATE.search(k)] or state_keys
        findings.append(Finding("schema", "schema.zarr", INFO,
                                "no 'action' array (UMI stores poses only; actions are derived at training time): "
                                "command-vs-state checks skipped"))
    ids = list(range(len(ends)))
    if episodes is not None:
        ids = [i for i in ids if i in set(episodes)]
    if max_episodes is not None:
        ids = ids[:max_episodes]

    whole: dict[str, tuple[np.ndarray, set[tuple[int, ...]]]] = {}
    zeros: dict[tuple, bool] = {}

    def look(k: str) -> tuple[np.ndarray, set[tuple[int, ...]]]:
        """Which values of array K are the fill value, and the chunks that aren't there."""
        if k not in whole:
            gone: list[str] = []
            x = _read(store, f"data/{k}", missing=gone)
            absent = {tuple(map(int, c.split("."))) for c in gone}
            blank = np.isclose(x.astype(np.float64), float(metas[k]["fill_value"]), rtol=0, atol=0, equal_nan=True)
            whole[k] = blank, absent
        return whole[k]

    def was_lost(k: str, name: str, i: int) -> bool:
        """Was the chunk NAME of array K lost, for episode I? A store may leave out a chunk that holds only the fill
        value. Such a stretch of zeros hardly ever starts and ends right at the edges of a chunk, so the rows next to
        it in the episode are zeros as well. Where the episode has no such rows, it depends on whether these columns
        have rows of zeros at all, as a reward has and joint positions don't."""
        if metas[k].get("fill_value") is None:           # nothing says what a chunk that isn't there would hold
            return True
        blank, absent = look(k)
        at, chunks = tuple(map(int, name.split("."))), [int(c) for c in metas[k]["chunks"]]
        columns = tuple(slice(c * w, (c + 1) * w) for c, w in zip(at[1:], chunks[1:], strict=True))
        beside = []
        for way in (-1, 1):
            c = at[0]
            while (c, *at[1:]) in absent and 0 <= c * chunks[0] < len(blank):
                c += way
            row = c * chunks[0] if way > 0 else (c + 1) * chunks[0] - 1
            if starts[i] <= row < ends[i]:
                beside.append(bool(blank[(row, *columns)].all()))
        if beside:
            return not any(beside)
        if (k, at[1:]) not in zeros:
            here = ~np.isin(np.arange(len(blank)) // chunks[0], [c[0] for c in absent if c[1:] == at[1:]])
            zeros[k, at[1:]] = bool(blank[(here, *columns)].all(axis=tuple(range(1, blank.ndim))).any())
        return not zeros[k, at[1:]]

    def never_written(k: str) -> bool:
        """An array beside the joints and commands without a single chunk: all zeros, or not recorded."""
        if k == "action" or k in state_keys or metas[k].get("fill_value") is None:
            return False
        return len(look(k)[1]) == int(np.prod([-(-n // c) for n, c in zip(metas[k]["shape"], metas[k]["chunks"], strict=True)]))

    empty: set[str] = set()

    def signal(k: str, i: int) -> np.ndarray:
        a, b = int(starts[i]), int(ends[i])
        gone: list[str] = []
        x = _read(store, f"data/{k}", (a, b), gone).reshape(b - a, -1).astype(np.float64)
        if gone and never_written(k):
            if k not in empty:
                findings.append(Finding("schema", "schema.zarr", INFO,
                                        f"data/{k} has no file with values, so it reads as {metas[k]['fill_value']} everywhere"))
            empty.add(k)
        elif gone:
            lost = [c for c in gone if was_lost(k, c, i)]
            if lost or k == "action" or k in state_keys:
                findings.append(Finding("schema", "schema.missing_file", ERROR if lost else WARN,
                                        f"data/{k}: {len(lost or gone)} of its files are missing (chunk {(lost or gone)[0]}), so "
                                        "part of this episode reads as zeros"
                                        f"{'' if lost else '. That is fine if they held only zeros'}", episode=i))
        return x

    def column_names(k: str, width: int) -> list[str]:
        return [k] if width == 1 else [f"{k}[{j}]" for j in range(width)]

    total = min((int(metas[k]["shape"][0]) for k in lowdim), default=0)
    if (last := int(ends.max(initial=0))) < total:
        findings.append(Finding("schema", "schema.not_checked", WARN,
                                f"the data has {total} rows, but the last episode in meta/episode_ends stops at row {last}: "
                                f"the {total - last} rows after it belong to no episode and were not checked"))
    eps: list[Episode] = []
    for i in ids:
        n = int(ends[i] - starts[i])
        if n <= 0:
            findings.append(Finding("schema", "schema.too_short", ERROR,
                                    f"meta/episode_ends gives this episode {n} rows (from {starts[i]} to {ends[i]})", episode=i))
            continue
        if ends[i] > total:
            findings.append(Finding("schema", "schema.length_mismatch", ERROR,
                                    f"meta/episode_ends says this episode ends at row {ends[i]}, but the data has {total} "
                                    "rows: the store was cut off", episode=i))
            continue
        try:
            parts = {k: signal(k, i) for k in lowdim}
        except Exception as e:  # noqa: BLE001  a damaged chunk raises what its codec likes
            findings.append(Finding("schema", "schema.unreadable_episode", ERROR, f"{e}", episode=i))
            continue
        signals = {f"observation.{k}": x for k, x in parts.items() if k != "action" and k not in state_keys}
        names = {f"observation.{k}": column_names(k, parts[k].shape[1]) for k in parts if f"observation.{k}" in signals}
        if state_keys:
            signals["observation.state"] = np.concatenate([parts[k] for k in state_keys], axis=1)
            names["observation.state"] = [c for k in state_keys for c in column_names(k, parts[k].shape[1])]
        if "action" in parts:
            signals["action"] = parts["action"]
            names["action"] = [f"action[{j}]" for j in range(parts["action"].shape[1])]
        eps.append(Episode(index=i, fps=rate, t=np.arange(n) / rate, frame_index=np.arange(n),
                           signals=signals, names=names, videos=[]))
    return Dataset(root=root, fmt="zarr", version="replay_buffer", fps=rate, episodes=eps,
                   load_findings=findings, robot_type="umi" if guessed == 59.94 else None)
