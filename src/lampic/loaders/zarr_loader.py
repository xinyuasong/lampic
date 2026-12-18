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
import urllib.request
import zipfile

import numpy as np

from ..schema import INFO, WARN, Dataset, Episode, Finding

# image-like arrays are skipped: UMI stores JPEG-XL frames, Push-T raw float images
_MAX_LOWDIM = 64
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
    if os.path.isdir(path):
        for d in sorted(os.listdir(path)):
            p = os.path.join(path, d)
            if d.endswith(".zarr") and os.path.isfile(os.path.join(p, "meta", "episode_ends", ".zarray")):
                return p
    return None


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


def _read(store: _Store, key: str, rows: tuple[int, int] | None = None) -> np.ndarray:
    """Read array KEY (rows [a, b) along axis 0 if given) decoding only the chunks needed."""
    meta = json.loads(store.get(f"{key}/.zarray"))
    if meta.get("zarr_format", 2) != 2:
        raise ValueError(f"{key}: only zarr format 2 is supported")
    shape, chunks = list(meta["shape"]), list(meta["chunks"])
    dtype = np.dtype(meta["dtype"])
    sep = meta.get("dimension_separator", ".")
    comp = _codec(meta["compressor"], key) if meta.get("compressor") else None
    filters = [_codec(f, key) for f in (meta.get("filters") or [])]
    if dtype.kind == "O":
        raise ValueError(f"{key}: object arrays are not supported")
    a, b = rows if rows is not None else (0, shape[0])
    a, b = max(0, int(a)), min(int(shape[0]), int(b))
    out_shape = [max(0, b - a)] + shape[1:]
    nbytes = int(np.prod(out_shape, dtype=np.float64)) * dtype.itemsize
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
        raise ImportError('reading Zarr replay buffers needs numcodecs: pip install "lampic[zarr]"') from e
    root = _find_root(path)
    store = _Store(root)
    findings: list[Finding] = []
    ends = _read(store, "meta/episode_ends").astype(np.int64)
    starts = np.concatenate([[0], ends[:-1]])
    keys = store.arrays("data")
    metas = {k: json.loads(store.get(f"data/{k}/.zarray")) for k in keys}
    lowdim = [k for k in keys if int(np.prod(metas[k]["shape"][1:] or [1])) <= _MAX_LOWDIM
              and np.dtype(metas[k]["dtype"]).kind in "fiub" and not _SKIP.search(k)]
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
    if "action" in keys:
        state_keys = ["state"] if "state" in lowdim else [k for k in lowdim if k not in ("action",) and
                                                          re.search(r"(qpos|joint|eef|gripper|state)", k)]
    else:
        state_keys = [k for k in lowdim if re.search(r"(qpos|joint|eef|gripper|state)", k)]
        findings.append(Finding("schema", "schema.zarr", INFO,
                                "no 'action' array (UMI stores poses only; actions are derived at training time): "
                                "command-vs-state checks skipped"))
    ids = list(range(len(ends)))
    if episodes is not None:
        ids = [i for i in ids if i in set(episodes)]
    if max_episodes is not None:
        ids = ids[:max_episodes]
    eps: list[Episode] = []
    for i in ids:
        a, b = int(starts[i]), int(ends[i])
        signals, names = {}, {}
        cols, cnames = [], []
        for k in state_keys:
            x = _read(store, f"data/{k}", (a, b)).reshape(b - a, -1).astype(np.float64)
            cols.append(x)
            cnames += [k] if x.shape[1] == 1 else [f"{k}[{j}]" for j in range(x.shape[1])]
        if cols:
            signals["observation.state"] = np.concatenate(cols, axis=1)
            names["observation.state"] = cnames
        if "action" in lowdim:
            A = _read(store, "data/action", (a, b)).reshape(b - a, -1).astype(np.float64)
            signals["action"] = A
            names["action"] = [f"action[{j}]" for j in range(A.shape[1])]
        for k in lowdim:
            if k in state_keys or k == "action":
                continue
            x = _read(store, f"data/{k}", (a, b)).reshape(b - a, -1).astype(np.float64)
            signals[f"observation.{k}"] = x
            names[f"observation.{k}"] = [k] if x.shape[1] == 1 else [f"{k}[{j}]" for j in range(x.shape[1])]
        eps.append(Episode(index=i, fps=rate, t=np.arange(b - a) / rate, frame_index=np.arange(b - a),
                           signals=signals, names=names, videos=[]))
    return Dataset(root=root, fmt="zarr", version="replay_buffer", fps=rate, episodes=eps,
                   load_findings=findings, robot_type="umi" if guessed == 59.94 else None)
