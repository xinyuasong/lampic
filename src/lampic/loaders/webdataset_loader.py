"""WebDataset shards of video recordings: tar files where files that share a name are one sample.

  shard-00000.tar
    <name>.mp4 (or .mov, .mkv, ...)   the recording
    <name>.json                       its description (fps, num_frames, duration_s, labels, ...)
    <name>.<anything>.csv             sensor readings with a time column (IMU, frame times)

This is how large video collections (people wearing cameras, for example) are shipped. There are no
robot joints or commands in it, so only the file, sensor, video and camera-timing checks apply.
Videos are read straight out of the tar, nothing is unpacked. On Hugging Face, only the samples asked
for are fetched, with byte ranges.

Naming rule (webdataset/tariterators.py): the sample name is everything up to the first dot of the
file name, the rest is the extension.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import re
import tarfile
import time
from dataclasses import dataclass, field

import numpy as np

from .._paths import repo_name
from ..schema import ERROR, WARN, Dataset, Episode, Finding, VideoRef

VIDEO_EXT = ("mp4", "mov", "mkv", "webm", "avi", "m4v")
SUBSET_MARK = ".lampic-webdataset.json"
_NAME = re.compile(r"^((?:.*/)?[^./][^./]*)\.([^/]+)$")
_TIME = re.compile(r"(^|_)(t|ts|time|timestamp)(_|$)", re.I)
_MAX_SIDE = 512 << 20      # a sidecar bigger than this is not a description or a sensor log
_MAX_FRAMES = 24 * 3600 * 240   # a day at 240 fps
BIG_REPO = 20 << 30        # never download more than this without being asked for a number of episodes


@dataclass
class Sample:
    key: str
    shard: str                      # shard path relative to the dataset root
    files: dict[str, tuple[int, int]] = field(default_factory=dict)   # extension -> (offset, size) in the tar
    split: bool = False             # its files are not next to each other in the shard


# ------------------------------------------------------------------ reading shards


def _is_video(ext: str) -> bool:
    return ext.rpartition(".")[2] in VIDEO_EXT


def iter_samples(fileobj, shard: str):
    """Yield the samples of one open tar in order. Raises tarfile.ReadError where the tar is cut off
    or damaged, after yielding the complete samples before that point."""
    cur, seen = None, set()
    broken = None
    with tarfile.open(fileobj=fileobj, mode="r:") as tar:
        while True:
            try:
                m = tar.next()
            except tarfile.TarError as e:
                broken = e
                break
            if m is None:
                break
            tar.members = []        # tarfile keeps every header it has read
            hit = _NAME.match(m.name) if m.isfile() else None
            if hit is None:
                continue
            key, ext = hit.group(1), hit.group(2).lower()
            if cur is None or key != cur.key or ext in cur.files:
                if cur is not None:
                    yield cur
                cur = Sample(key, shard, split=key in seen)
                seen.add(key)
            cur.files[ext] = (m.offset_data, m.size)
    if broken is not None:
        # the last file starts inside the shard but does not finish: its sample is not usable
        if cur is not None:
            end = fileobj.seek(0, 2)
            if all(o + n <= end for o, n in cur.files.values()):
                yield cur
        raise tarfile.ReadError(str(broken))
    if cur is not None:
        yield cur


def shards(path: str) -> list[str]:
    """Paths of the .tar files of a dataset (one file, or a folder searched at any depth)."""
    if os.path.isfile(path):
        return [path] if path.lower().endswith(".tar") else []
    out = []
    for d, dirs, names in os.walk(path):
        dirs[:] = sorted(x for x in dirs if not x.startswith("."))
        out += [os.path.join(d, n) for n in names if n.lower().endswith(".tar") and not n.startswith(".")]
    return sorted(out)


def is_webdataset(path: str) -> bool:
    return bool(shards(path))


def media_path(shard: str, offset: int, size: int) -> str:
    """One string that names a file inside a tar, understood by open_media()."""
    return f"{shard}!/{offset}:{size}"


class _Slice(io.RawIOBase):
    """A file inside a tar, as a seekable file."""

    def __init__(self, path: str, offset: int, size: int):
        self.f, self.off, self.size, self.pos = open(path, "rb"), offset, size, 0  # noqa: SIM115

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = max(0, off if whence == 0 else self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def readinto(self, b):
        n = min(len(b), max(0, self.size - self.pos))
        if n == 0:
            return 0
        self.f.seek(self.off + self.pos)
        data = self.f.read(n)
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)

    def close(self):
        self.f.close()
        super().close()


def open_media(path: str):
    """What to hand to av.open(): the path itself, or an open slice for a file inside a tar."""
    m = re.match(r"^(.*)!/(\d+):(\d+)$", path)
    return _Slice(m.group(1), int(m.group(2)), int(m.group(3))) if m else path


# The containers that hold pictures themselves. The rest of what FFmpeg reads includes lists of other files and streams
# (HLS, DASH, SDP, concat): opening one of those makes it look at an address that the dataset picked, such as a network
# share, which on Windows also tells that computer who is signed in here.
_CONTAINERS = ("mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,mpegts,mpeg,mpegvideo,h264,hevc,ivf,obu,flv,ogg,mjpeg,gif,asf,"
               "mxf")


def open_video(path: str):
    """av.open() for a video file of a dataset."""
    import av

    return av.open(open_media(path), options={"format_whitelist": _CONTAINERS})


def _bytes(shard: str, span: tuple[int, int]) -> bytes:
    with open(shard, "rb") as f:
        f.seek(span[0])
        return f.read(span[1])


def _fingerprint(shard: str, span: tuple[int, int], block: int = 1 << 16) -> str:
    """Size plus three blocks of a file: equal only for a byte-for-byte copy, without reading it all."""
    off, size = span
    h = hashlib.sha1(str(size).encode())
    with open(shard, "rb") as f:
        for at in (0, max(0, size // 2), max(0, size - block)):
            f.seek(off + at)
            h.update(f.read(min(block, size - at)))
    return h.hexdigest()


def probe_video(path: str) -> dict:
    """Frame count, length, rate and size from the file's own header, without decoding."""
    with open_video(path) as c:
        s = c.streams.video[0]
        tb = float(s.time_base) if s.time_base else 0.0
        dur = s.duration * tb if s.duration else (c.duration / 1e6 if c.duration else 0.0)
        fps = float(s.average_rate or s.guessed_rate or 0) or None
        return {"frames": int(s.frames or 0), "duration": float(dur), "fps": fps,
                "width": s.codec_context.width, "height": s.codec_context.height}


# ------------------------------------------------------------------ sensor tables


def _read_csv(data: bytes) -> dict[str, np.ndarray]:
    """Numeric columns of a CSV; blank cells become NaN, text columns are left out."""
    import pyarrow as pa
    import pyarrow.csv as pc

    t = pc.read_csv(io.BytesIO(data))
    out = {}
    for name, col in zip(t.column_names, t.columns, strict=True):
        if pa.types.is_integer(col.type) or pa.types.is_floating(col.type):
            out[name] = col.cast(pa.float64()).to_numpy(zero_copy_only=False)
    return out


def _find_number(doc, names: re.Pattern):
    """First number stored under a key matching NAMES, at any depth."""
    if isinstance(doc, dict):
        for k, v in doc.items():
            if names.match(str(k)) and isinstance(v, (int, float)) and not isinstance(v, bool):
                return float(v)
        for v in doc.values():
            hit = _find_number(v, names)
            if hit is not None:
                return hit
    return None


_VIDEO_START = re.compile(r"^video_(t_)?start(_time)?(_s)?$", re.I)


def _is_frame_table(cols: dict[str, np.ndarray]) -> bool:
    return any(re.fullmatch(r"frame(_?(index|idx|id|number))?", c, re.I) for c in cols) and len(cols) <= 4


def _sensors(sample: Sample, shard: str, side: dict, seconds: float, idx: int):
    """Findings of one recording's sensor tables, and how fast the camera turned (for the lag check)."""
    from ..checks.capture import sensor_findings

    out: list[Finding] = []
    tables, start = [], _find_number(side, _VIDEO_START)
    for ext in sorted(e for e in sample.files if e.rpartition(".")[2] == "csv"):
        try:
            if sample.files[ext][1] > _MAX_SIDE:
                raise ValueError("too large to be a sensor log")
            data = _bytes(shard, sample.files[ext])
            cols = _read_csv(data)
        except Exception as e:  # noqa: BLE001  one unreadable table must not lose the recording
            out.append(Finding("integrity", "integrity.sensor_unreadable", ERROR, f"{ext} cannot be read: {e}",
                               episode=idx))
            continue
        if b"\n" not in data.strip():
            out.append(Finding("integrity", "integrity.sensor_empty", ERROR,
                               f"{ext} has no readings in it, only column names", episode=idx))
            continue
        clock = [c for c in cols if _TIME.search(c)]
        if not clock or not len(cols[clock[0]]):
            continue
        if _is_frame_table(cols):
            if start is None:
                start = float(cols[clock[0]][0])
        else:
            tables.append((ext, cols, clock))
    turn = None
    for ext, cols, clock in tables:
        fs, speed = sensor_findings(ext, cols, clock, start, seconds, idx)
        out += fs
        turn = turn if speed is None else speed
    return out, turn


# ------------------------------------------------------------------ dataset


def _first_number(side: dict, *names: str) -> float | None:
    for n in names:
        v = side.get(n)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
            return float(v)
    return None


def _load_sample(s: Sample, root: str, idx: int, usual: set[str], skipped: set[str], can_probe: bool
                 ) -> tuple[Episode | None, list[Finding]]:
    shard = os.path.join(root, s.shard) if s.shard else root
    fs: list[Finding] = []

    def add(check: str, code: str, sev: str, msg: str) -> None:
        fs.append(Finding(check, code, sev, msg, episode=idx))

    side: dict = {}
    if "json" in s.files:
        try:
            side = json.loads(_bytes(shard, s.files["json"]))
            if not isinstance(side, dict):
                raise ValueError("not a JSON object")
        except ValueError as e:
            side = {}
            add("schema", "schema.bad_json", ERROR, f"{s.key}.json cannot be read: {e}")
    if s.split:
        add("schema", "schema.split_sample", WARN,
            "its files are not next to each other in the shard: WebDataset readers hand them out as two half samples")
    vids = sorted(e for e in s.files if _is_video(e))
    lost = sorted(e for e in usual - set(s.files) if not _is_video(e))
    if lost:
        add("schema", "schema.missing_file", WARN, f"no .{', .'.join(lost)} file, which almost every other recording has")
    if not vids and s.key not in skipped:
        add("schema", "schema.missing_video", ERROR,
            f"no video file, only {', '.join('.' + e for e in sorted(s.files))}")
        return None, fs

    head: dict = {}
    refs = []
    for e in vids:
        cam = e.rpartition(".")[0] or "video"
        path = media_path(shard, *s.files[e])
        if can_probe:
            try:
                h = probe_video(path)
                head = head or h
            except Exception as err:  # noqa: BLE001  PyAV raises many types for a broken file
                add("video", "video.unreadable", ERROR, f"{s.key}.{e} cannot be opened: {type(err).__name__}: {err}")
                continue
        refs.append(VideoRef(key=cam, kind="mp4", path=path))
    said_n = _first_number(side, "num_frames", "frame_count", "n_frames")
    said_s = _first_number(side, "duration_s", "duration", "duration_sec")
    fps = head.get("fps") or _first_number(side, "fps", "avg_fps", "frame_rate") or 30.0
    # Matroska headers (.mkv, .webm) give a length but no count. The JSON is only believed when there is no video
    seen_n = head.get("frames") or round((head.get("duration") or 0) * fps)
    n = seen_n or min(said_n or (said_s or 0) * fps, _MAX_FRAMES)
    seconds = head.get("duration") or said_s or n / fps
    if seen_n and said_n and abs(said_n - n) > max(5, 0.01 * n):
        add("video", "video.frame_count", ERROR,
            f"the JSON says {said_n:.0f} frames, the video has {n:.0f}: the file was cut or swapped, or the JSON "
            f"describes another video")
    elif head.get("duration") and said_s and abs(said_s - seconds) > max(1.0, 0.02 * seconds):
        add("video", "video.duration", ERROR if said_s > seconds else WARN,
            f"the JSON says {said_s:.1f} s, the video lasts {seconds:.1f} s")
    if vids and can_probe and not refs:
        return None, fs
    sensed, turn = _sensors(s, shard, side, seconds, idx)
    fs += sensed
    ep = Episode(index=idx, fps=fps, t=np.arange(int(n)) / fps, frame_index=None, signals={}, names={},
                 videos=refs, load_findings=fs, sidecar=side, seconds=float(seconds), turn=turn,
                 fingerprint=_fingerprint(shard, s.files[vids[0]]) if vids else None)
    return ep, []


def load_webdataset(path: str, episodes=None, max_episodes=None, video: bool = True) -> Dataset:
    root = path if os.path.isdir(path) else ""
    mark: dict = {}
    if root and os.path.isfile(os.path.join(root, SUBSET_MARK)):
        with open(os.path.join(root, SUBSET_MARK), encoding="utf-8") as f:
            mark = json.load(f)
    findings: list[Finding] = []
    samples: list[Sample] = []
    for p in shards(path):
        rel = os.path.relpath(p, root) if root else ""
        where = rel or os.path.basename(p)
        try:
            with open(p, "rb") as f:
                for s in iter_samples(f, rel or p):
                    samples.append(s)
        except (tarfile.TarError, OSError) as e:
            findings.append(Finding("schema", "schema.shard_cut_off", ERROR,
                                    f"{where} is cut off or damaged ({e}): recordings after that point are lost. "
                                    f"Download or export it again"))
    if not any(_is_video(e) for s in samples for e in s.files) and not mark.get("skipped_video"):
        if findings:
            raise ValueError(findings[0].message)
        raise ValueError(f"{path}: the .tar shards hold no video files ({', '.join(VIDEO_EXT)}). Lampic reads "
                         f"WebDataset shards of video recordings, not image or text collections")
    index = mark.get("index") or {}
    numbered = [(index.get(f"{s.shard}\t{s.key}", i), s) for i, s in enumerate(samples)]
    want = set(episodes) if episodes is not None else None
    chosen = [(i, s) for i, s in numbered if want is None or i in want]
    if max_episodes is not None:
        chosen = chosen[:max_episodes]

    # what a normal sample holds: extensions present in nearly all of them, judged within each folder
    # (one repository often ships several collections, some with sensors and some without)
    groups: dict[str, list[Sample]] = {}
    for s in samples:
        groups.setdefault(os.path.dirname(s.shard), []).append(s)
    usual = {}
    for g, ss in groups.items():
        exts = {e for s in ss for e in s.files}
        usual[g] = {e for e in exts if sum(e in s.files for s in ss) >= max(2, 0.7 * len(ss))}

    try:
        import av  # noqa: F401
        can_probe = video or not mark.get("skipped_video")
    except ImportError:
        can_probe = False
    skipped = set(mark.get("skipped_video") or [])
    eps, labels = [], {}
    names: dict[str, int] = {}
    for i, s in chosen:
        labels[i] = s.key
        ep, fs = _load_sample(s, root, i, usual[os.path.dirname(s.shard)], skipped, can_probe)
        if s.key in names and not s.split:
            fs = fs + [Finding("schema", "schema.duplicate_name", WARN,
                               f"the name {s.key} is also used by episode {names[s.key]}: tools that index samples "
                               f"by name keep only one of them", episode=i)]
        names.setdefault(s.key, i)
        if ep is None:
            findings += fs
        else:
            ep.load_findings = ep.load_findings + fs
            eps.append(ep)
    rates = [e.fps for e in eps]
    cams = sorted({v.key for e in eps for v in e.videos}) or (["video"] if skipped else [])
    return Dataset(root=path, fmt="webdataset", version="tar", fps=float(np.median(rates)) if rates else 30.0,
                   episodes=eps, features={c: {"dtype": "video"} for c in cams}, load_findings=findings,
                   episode_labels=labels, total_episodes=None if mark else len(samples), partial_source=bool(mark))


# ------------------------------------------------------------------ fetching a few samples


class _Remote(io.RawIOBase):
    """A remote shard as a seekable file. READ(name, start, n) returns bytes; small reads are served
    from one block, so a tar header, the JSON next to it and the following header cost one request."""

    BLOCK = 1 << 16

    def __init__(self, read, name: str, size: int):
        self.get, self.name, self.size, self.pos = read, name, size, 0
        self.at, self.block = 0, b""

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def read(self, n=-1):
        n = self.size - self.pos if n is None or n < 0 else min(n, max(0, self.size - self.pos))
        if n <= 0:
            return b""
        if not (self.at <= self.pos and self.pos + n <= self.at + len(self.block)):
            self.at = self.pos
            self.block = self.get(self.name, self.pos, min(max(n, self.BLOCK), self.size - self.pos))
        a = self.pos - self.at
        self.pos += n
        return self.block[a:a + n]


def fetch_samples(remote_shards: list[tuple[str, int]], local: str, read, episodes=None, max_episodes=None,
                  video: bool = True, chunk: int = 32 << 20) -> str:
    """Copy the wanted samples of remote shards ([(name, size), ...]) into small local shards with the
    same names. Samples are numbered in shard order. Without VIDEO, the video bytes are left out."""
    total = sum(n for _, n in remote_shards)
    if episodes is None and max_episodes is None and total > BIG_REPO:
        raise ValueError(f"this dataset is {total / 1e9:,.0f} GB in {len(remote_shards)} shards. Pass --max-episodes N "
                         f"(or --episodes) to check only some recordings; only those are downloaded")
    want = set(episodes) if episodes is not None else None
    limit = max_episodes if max_episodes is not None else float("inf")
    last = max(want) if want else float("inf")
    i = taken = 0
    index: dict[str, int] = {}
    skipped: list[str] = []
    for name, size in remote_shards:
        if taken >= limit or i > last:
            break
        src = _Remote(read, name, size)
        dst = os.path.join(local, *repo_name(name).split("/"))
        picked: list[Sample] = []
        with contextlib.suppress(tarfile.TarError):     # a cut-off shard still gives its complete samples
            for s in iter_samples(src, name):
                if want is None or i in want:
                    picked.append(s)
                    index[f"{name}\t{s.key}"] = i
                    taken += 1
                i += 1
                if taken >= limit or i > last:
                    break
        if not picked:
            continue
        os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
        with tarfile.open(dst + ".part", "w") as out:
            for k, s in enumerate(picked):
                _say(f"  {name}: recording {k + 1} of {len(picked)}")
                for ext, (off, n) in s.files.items():
                    if _is_video(ext) and not video:
                        skipped.append(s.key)
                        continue
                    ti = tarfile.TarInfo(f"{s.key}.{ext}")
                    ti.size = n
                    if src.at <= off and off + n <= src.at + len(src.block):
                        out.addfile(ti, io.BytesIO(src.block[off - src.at: off - src.at + n]))
                    else:
                        out.addfile(ti, _Chunks(read, name, off, n, chunk))
        os.replace(dst + ".part", dst)
    os.makedirs(local, exist_ok=True)
    with open(os.path.join(local, SUBSET_MARK), "w", encoding="utf-8") as f:
        json.dump({"index": index, "skipped_video": skipped}, f)
    return local


class _Chunks:
    """Sequential reader of one remote file, fetched in large pieces."""

    def __init__(self, read, name: str, off: int, n: int, chunk: int):
        self.read_range, self.name, self.off, self.end, self.chunk, self.buf = read, name, off, off + n, chunk, b""

    def read(self, n: int) -> bytes:
        while len(self.buf) < n and self.off < self.end:
            piece = self.read_range(self.name, self.off, min(self.chunk, self.end - self.off))
            self.off += len(piece)
            self.buf += piece
        out, self.buf = self.buf[:n], self.buf[n:]
        return out


def hf_reader(repo_id: str, revision: str | None):
    """READ function for fetch_samples over a Hugging Face dataset, one request at a time."""
    from huggingface_hub import hf_hub_url

    from ..net import fetch_range

    def read(name: str, start: int, n: int) -> bytes:
        return fetch_range(hf_hub_url(repo_id, name, repo_type="dataset", revision=revision), start, n)

    return read


def _say(msg: str) -> None:
    from . import _say as say

    say(msg)


def hf_shards(repo_id: str, revision: str | None, sub: str = "") -> list[tuple[str, int]]:
    """(path, size) of the .tar files of a Hugging Face dataset when it is a WebDataset, else []."""
    from huggingface_hub import HfApi

    for wait in (1, 5, None):
        try:
            if sub.lower().endswith(".tar"):       # one shard named on the command line
                info = HfApi().get_paths_info(repo_id, sub, repo_type="dataset", revision=revision)
                return [(e.path, int(e.size)) for e in info]
            tree = HfApi().list_repo_tree(repo_id, path_in_repo=sub or None, recursive=True, repo_type="dataset",
                                          revision=revision)
            return sorted((e.path, int(e.size)) for e in tree
                          if getattr(e, "size", None) and e.path.lower().endswith(".tar"))
        except Exception as e:  # noqa: BLE001
            if wait is None or "429" not in str(e):
                raise
            time.sleep(wait)
    return []
