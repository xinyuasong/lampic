"""Decode one camera's frames for one episode and turn them into cheap per-frame signals.

Frames are decoded once, shrunk to a thumbnail (128x96 RGB) and a tiny gray image
(80x60) that all video checks run on. Optical flow is Farneback on the tiny gray image:
enough to measure *when* the scene moves, which is all the lag check needs.
"""

from __future__ import annotations

import contextlib
import re
from dataclasses import dataclass

import cv2
import numpy as np

from ._memory import out_of_memory

THUMB_W, THUMB_H = 128, 96
SMALL_W, SMALL_H = 80, 60

_containers: dict[str, object] = {}


class Thumbs:
    """The small pictures of one video. After the first PLAIN of them (about 5 minutes) the rest are
    kept as JPEG: a 15-minute recording would otherwise need 1 GB per video being checked."""

    PLAIN = 10_000

    def __init__(self):
        self._items: list = []

    def append(self, rgb: np.ndarray) -> None:
        self._items.append(rgb if len(self._items) < self.PLAIN else jpeg(rgb, 90))

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, i: int) -> np.ndarray:
        x = self._items[i]
        if isinstance(x, bytes):
            return cv2.cvtColor(cv2.imdecode(np.frombuffer(x, dtype=np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        return x


@dataclass
class Decoded:
    t: np.ndarray              # seconds on the episode clock
    thumbs: list[np.ndarray] | Thumbs   # RGB uint8 THUMB_H x THUMB_W
    gray: list[np.ndarray]     # uint8 SMALL_H x SMALL_W
    errors: list[str]


def close_videos() -> None:
    """Let go of the files that are kept open. Windows can't move or delete them until then."""
    for c in _containers.values():
        with contextlib.suppress(Exception):
            c.close()
    _containers.clear()


def _open(path: str):
    from .loaders.webdataset_loader import open_video

    c = _containers.get(path)
    if c is None:
        if len(_containers) > 8:
            close_videos()
        c = open_video(path)
        c.streams.video[0].codec_context.thread_type = "AUTO"
        _containers[path] = c
    return c


def _length(c, s) -> float:
    """How long the header says the pictures of stream S last, in seconds (0: it doesn't say). Matroska gives a length
    per stream only as a tag, or one for the whole file, which another stream may stretch."""
    if s.duration:
        return float(s.duration * s.time_base)
    tag = re.fullmatch(r"(\d+):(\d+):(\d+(?:\.\d+)?)", {k.upper(): v for k, v in s.metadata.items()}.get("DURATION", ""))
    if tag:
        return int(tag[1]) * 3600 + int(tag[2]) * 60 + float(tag[3])
    return c.duration / 1e6 if c.duration and len(c.streams) == 1 else 0.0


def decode_mp4(path: str, from_ts: float, to_ts: float | None, fps: float) -> Decoded:
    ts, thumbs, gray, errors = [], Thumbs(), [], []
    try:
        c = _open(path)
        s = c.streams.video[0]
        tb = float(s.time_base)
        c.seek(max(0, int((from_ts - 1.0) / tb)), stream=s, backward=True, any_frame=False)
    except Exception as e:  # missing, truncated or not a video file
        _containers.pop(path, None)
        if out_of_memory(e):
            raise
        errors.append(f"cannot open video: {type(e).__name__}: {e}")
        return Decoded(np.zeros(0), [], [], errors)
    half = 0.5 / fps
    start = from_ts - half
    end = (to_ts - half) if to_ts is not None else float("inf")
    try:
        for frame in c.decode(s):
            if frame.pts is None:
                continue
            ft = frame.pts * tb
            if ft < start:
                continue
            if ft >= end:
                break
            rgb = frame.to_ndarray(format="rgb24", width=THUMB_W, height=THUMB_H)
            ts.append(ft - from_ts)
            thumbs.append(rgb)
            gray.append(cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (SMALL_W, SMALL_H),
                                   interpolation=cv2.INTER_AREA))
        # a file that was cut off plays without an error up to the cut, and its header still gives the full length
        said = _length(c, s) if to_ts is None else 0.0
        if ts and said - ts[-1] > max(1.0, 3 / fps):
            errors.append(f"the file says it lasts {said:.1f} s, but its pictures end at {ts[-1]:.1f} s: it was cut off")
    except Exception as e:  # corrupt packets
        if out_of_memory(e):
            _containers.pop(path, None)
            raise
        errors.append(f"decode error after {len(ts)} frames: {e}")
    return Decoded(np.asarray(ts, dtype=np.float64), thumbs, gray, errors)


def mean_image_mp4(path: str, from_ts: float, to_ts: float | None, n: int = 12) -> np.ndarray | None:
    """Average 16x12 colour picture of an episode from N frames found by seeking (not decoding the
    whole clip). Used to compare episodes with each other when the full video is not decoded."""
    try:
        c = _open(path)
        s = c.streams.video[0]
        tb = float(s.time_base)
        end = to_ts
        if end is None:
            dur = s.duration * tb if s.duration else (c.duration / 1e6 if c.duration else None)
            end = dur
        if end is None or end <= from_ts:
            return None
        acc = np.zeros((12, 16, 3), dtype=np.float64)
        k = 0
        for t in np.linspace(from_ts, end, n + 2)[1:-1]:
            c.seek(int(t / tb), stream=s, backward=True, any_frame=False)
            for frame in c.decode(s):
                if frame.pts is not None and frame.pts * tb >= t - 0.5:
                    rgb = frame.to_ndarray(format="rgb24", width=THUMB_W, height=THUMB_H)
                    acc += cv2.resize(rgb, (16, 12), interpolation=cv2.INTER_AREA)
                    k += 1
                    break
        return (acc / k).astype(np.float32) if k else None
    except Exception as e:
        _containers.pop(path, None)
        if out_of_memory(e):
            raise
        return None


def looks_mp4(path: str, from_ts: float, to_ts: float | None, step_s: float = 0.5):
    """Yield (seconds on the episode clock, 80x60 gray frame) for one frame every STEP_S seconds of
    an episode. Seeks to each look when key frames are close together (LeRobot encodes with one
    every 2 frames), and decodes straight through when they are far apart, where every seek would
    decode most of the gap anyway. Yields nothing for a file that cannot be read."""
    try:
        c = _open(path)
        s = c.streams.video[0]
        tb = float(s.time_base)
        end = to_ts
        if end is None:
            end = s.duration * tb if s.duration else (c.duration / 1e6 if c.duration else None)
        if end is None or end <= from_ts:
            return
        rate = float(s.average_rate or s.guessed_rate or 30)
        times = list(np.arange(from_ts + step_s / 2, end, step_s))
        seek = True
        k = 0
        while k < len(times):
            t = times[k]
            if seek:
                c.seek(int(t / tb), stream=s, backward=True, any_frame=False)
            n = 0
            for frame in c.decode(s):
                if frame.pts is None:
                    continue
                n += 1
                ft = frame.pts * tb
                if ft >= end:
                    return
                if ft < t - 0.5 / rate:
                    continue
                rgb = frame.to_ndarray(format="rgb24", width=SMALL_W, height=SMALL_H)
                yield ft - from_ts, cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                k += 1
                while k < len(times) and times[k] <= ft:
                    k += 1
                if k >= len(times):
                    return
                t = times[k]
                if seek and n > max(3, step_s * rate / 2):
                    seek = False          # key frames far apart: keep decoding forward from here
                if seek:
                    break
            else:
                return
    except Exception as e:
        _containers.pop(path, None)
        if out_of_memory(e):
            raise
        return


def looks_images(ref, fps: float, step_s: float = 0.5):
    """Read only the selected images. MCAP timestamps can be irregular or slower than joints."""
    def indices(times):
        target = step_s / 2
        for i, t in enumerate(times):
            if t >= target:
                yield i, float(t)
                target = (int((t - step_s / 2) / step_s) + 1.5) * step_s

    def gray(rgb):
        return cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (SMALL_W, SMALL_H),
                          interpolation=cv2.INTER_AREA)

    if ref.kind == "hdf5":
        import h5py

        with h5py.File(ref.path, "r") as f:
            ds = f[ref.dataset_path]
            ts = ref.timestamps
            times = (ts[i] if ts is not None and i < len(ts) else i / fps for i in range(len(ds)))
            for i, t in indices(times):
                rgb = decode_hdf5_frame_rgb(ds[i], ds.ndim)
                if rgb is None:
                    raise ValueError("unreadable sampled HDF5 image")
                yield t, gray(rgb)
    else:
        frames = ref.frames or []
        for i, t in indices(t for t, _ in frames):
            img = cv2.imdecode(np.frombuffer(frames[i][1], dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise ValueError("unreadable sampled image")
            yield t, cv2.resize(img, (SMALL_W, SMALL_H), interpolation=cv2.INTER_AREA)


def decode_frames(frames: list[tuple[float, bytes]]) -> Decoded:
    ts, thumbs, gray, errors = [], [], [], []
    bad = 0
    for t, b in frames:
        img = cv2.imdecode(np.frombuffer(b, dtype=np.uint8), cv2.IMREAD_COLOR) if b else None
        if img is None:
            bad += 1
            continue
        rgb = cv2.cvtColor(cv2.resize(img, (THUMB_W, THUMB_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        ts.append(t)
        thumbs.append(rgb)
        gray.append(cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (SMALL_W, SMALL_H),
                               interpolation=cv2.INTER_AREA))
    if bad:
        errors.append(f"{bad} images could not be decoded")
    return Decoded(np.asarray(ts, dtype=np.float64), thumbs, gray, errors)


def decode_hdf5_frame_rgb(raw, ndim: int) -> np.ndarray | None:
    """Decode one HDF5 frame entry (compressed bytes or uncompressed HWC/CHW/gray) into RGB uint8. The zeros
    that ALOHA files pad their JPEGs with do no harm: a picture says itself where it ends."""
    if ndim == 1 or isinstance(raw, (bytes, bytearray, memoryview)):
        if isinstance(raw, np.ndarray):
            buf = raw.astype(np.uint8, copy=False).tobytes() if raw.dtype != np.uint8 else raw.tobytes()
        else:
            buf = bytes(raw)
        if not buf:
            return None
        img = cv2.imdecode(np.frombuffer(buf, dtype=np.uint8), cv2.IMREAD_COLOR)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img is not None else None

    arr = np.asarray(raw)
    if ndim == 2 and arr.ndim == 1 and arr.dtype == np.uint8:
        if arr.size == 0:
            return None
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img is not None else None

    if arr.ndim == 3:
        # Either HWC or CHW
        if arr.shape[0] in (1, 3, 4) and arr.shape[2] not in (1, 3, 4):
            arr = np.transpose(arr, (1, 2, 0))
        if np.issubdtype(arr.dtype, np.floating):
            arr = np.clip(arr * (255.0 if float(np.nanmax(arr)) <= 1.5 else 1.0), 0, 255).astype(np.uint8)
        elif arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.shape[2] == 1:
            return cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2RGB)
        if arr.shape[2] == 4:
            return arr[:, :, :3].copy()
        return arr.copy()

    if arr.ndim == 2:
        if np.issubdtype(arr.dtype, np.floating):
            arr = np.clip(arr * (255.0 if float(np.nanmax(arr)) <= 1.5 else 1.0), 0, 255).astype(np.uint8)
        elif arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)

    return None


def decode_hdf5(
    path: str,
    dataset_path: str,
    fps: float,
    timestamps: np.ndarray | None = None,
) -> Decoded:
    import h5py

    ts, thumbs, gray, errors = [], [], [], []
    bad = 0
    try:
        with h5py.File(path, "r") as f:
            ds = f[dataset_path]
            n = int(ds.shape[0]) if ds.ndim >= 1 else 0
            ndim = ds.ndim
            for i in range(n):
                rgb = decode_hdf5_frame_rgb(ds[i], ndim=ndim)
                if rgb is None:
                    bad += 1
                    continue
                th = cv2.resize(rgb, (THUMB_W, THUMB_H), interpolation=cv2.INTER_AREA)
                t_val = float(timestamps[i]) if timestamps is not None and i < len(timestamps) else (i / fps)
                ts.append(t_val)
                thumbs.append(th)
                gray.append(cv2.resize(cv2.cvtColor(th, cv2.COLOR_RGB2GRAY), (SMALL_W, SMALL_H),
                                       interpolation=cv2.INTER_AREA))
    except Exception as e:
        if out_of_memory(e):
            raise
        errors.append(f"hdf5 decode error after {len(ts)} frames: {e}")
    if bad:
        errors.append(f"{bad} images could not be decoded")
    return Decoded(np.asarray(ts, dtype=np.float64), thumbs, gray, errors)


def decode(ref, fps: float) -> Decoded:
    """The frames of one camera of one episode, wherever they are kept."""
    if ref.kind == "mp4":
        return decode_mp4(ref.path, ref.from_ts, ref.to_ts, fps)
    if ref.kind == "hdf5":
        return decode_hdf5(ref.path, ref.dataset_path, fps, timestamps=ref.timestamps)
    return decode_frames(ref.frames or [])


def picture_size(ref) -> tuple[int, int] | None:
    """Width and height of a camera's pictures. None: not known without reading more."""
    try:
        if ref.kind == "mp4":
            c = _open(ref.path).streams.video[0].codec_context
            return (c.width, c.height) if c.width and c.height else None
        if ref.frames:
            h, w = cv2.imdecode(np.frombuffer(ref.frames[0][1], dtype=np.uint8), cv2.IMREAD_GRAYSCALE).shape
            return w, h
    except Exception:
        pass
    return None


GRID = 4   # flow is also kept per cell of a GRID x GRID grid, so lag can ignore cells the arm is not in


def _norm_light(g: np.ndarray) -> np.ndarray:
    """Remove frame-to-frame brightness and contrast changes (flicker, auto-exposure) before flow."""
    f = g.astype(np.float32)
    f = (f - f.mean()) / (f.std() + 1.0) * 48.0 + 128.0
    return np.clip(f, 0, 255).astype(np.uint8)


def frame_signals(dec: Decoded):
    """Per frame: mean luma, luma std, mean abs diff to previous frame, mean optical-flow magnitude,
    flow magnitude per grid cell (n, GRID*GRID), and coherent flow (|mean flow vector| / mean magnitude,
    near 1 when the whole picture slides, as from a camera riding on the arm)."""
    n = len(dec.gray)
    luma = np.zeros(n)
    lstd = np.zeros(n)
    diff = np.zeros(n)
    flow = np.zeros(n)
    cells = np.zeros((n, GRID * GRID), dtype=np.float32)
    coh = np.zeros(n, dtype=np.float32)
    prev = None
    for i, g in enumerate(dec.gray):
        luma[i] = g.mean()
        lstd[i] = g.std()
        gn = _norm_light(g)
        if prev is not None:
            diff[i] = cv2.absdiff(g, prev[0]).mean()
            f = cv2.calcOpticalFlowFarneback(prev[1], gn, None, 0.5, 2, 9, 2, 5, 1.1, 0)
            mag = np.sqrt((f * f).sum(axis=2))
            flow[i] = float(mag.mean())
            h, w = mag.shape
            cells[i] = cv2.resize(mag, (GRID, GRID), interpolation=cv2.INTER_AREA).reshape(-1)
            mv = f.reshape(-1, 2).mean(axis=0)
            coh[i] = float(np.hypot(mv[0], mv[1]) / (flow[i] + 1e-6))
        prev = (g, gn)
    return luma, lstd, diff, flow, cells, coh


def same_since(gray, level: int = 10, few: int = 3, block: int = 10, drift: float = 4.0,
               patch: float = 1 / 240) -> np.ndarray:
    """Per frame: the first frame of the stretch it belongs to, in which the picture stays what it was at the start. A
    video with a key frame every second frame compresses one and the same picture again and again, and each time it comes
    out a little different (5 gray levels here is common, 10 in a small file), so a camera that hangs isn't always an exact
    repeat. An arm that moves changes some pixels by far more, however slowly, because each picture is compared with the
    first. A small or pale arm may not, but what it changes stays: the mean of BLOCK pictures doesn't come back as after a
    shimmer. The encoder also settles over the first seconds, which moves that mean by 4 to 6 levels, on a few pixels here
    and there (up to 12 of 4,800 in films of real robot cells, crf 30). The smallest arm we drew took 33: hence PATCH."""
    out = np.zeros(len(gray), dtype=np.int64)
    first = start = None                        # the picture at the beginning of this stretch, and its first block's mean
    total, n = None, 0
    for i, g in enumerate(gray):
        g = cv2.blur(g, (3, 3))
        if first is None or int((cv2.absdiff(g, first) > level).sum()) > few:
            first, a, start, total, n = g, i, None, np.zeros(g.shape, np.float32), 0
        total += g
        n += 1
        if n == block:
            mean = total / block
            if start is None:
                start = mean
            elif float((np.abs(mean - start) > drift).mean()) > patch:
                a = i - block + 1
                first, start = g, mean
                out[a:i] = a
            total, n = np.zeros(g.shape, np.float32), 0
        out[i] = a
    return out


def frame_extras(dec: Decoded, px_level: int = 12, jump: float = 15.0, max_run: int = 5,
                 ratio: float = 0.3):
    """Per frame: share of pixels whose gray level changed by more than px_level since the previous
    frame (a cleaner 'did something move' signal than the mean difference: lighting noise stays under
    the level). Also the torn-frame bursts: 1 to max_run frames where the whole picture jumps away
    (mean difference over `jump`) and then comes straight back to the frame before the jump. Motion
    does not snap back; a torn, shifted or corrupted frame (repeated by the recorder) does.
    Returns (px, [(first_frame, n_frames), ...])."""
    n = len(dec.gray)
    px = np.zeros(n, dtype=np.float32)
    diff = np.zeros(n, dtype=np.float32)
    for i in range(1, n):
        d = cv2.absdiff(dec.gray[i], dec.gray[i - 1])
        px[i] = float((d > px_level).mean())
        diff[i] = float(d.mean())
    # judge jumps on brightness-normalised pictures, so flicker and exposure steps are not "torn"
    norm = [_norm_light(g) for g in dec.gray]
    ndiff = np.zeros(n, dtype=np.float32)
    for i in range(1, n):
        ndiff[i] = float(cv2.absdiff(norm[i], norm[i - 1]).mean())
    torn: list[tuple[int, int]] = []
    k = 1
    while k < n:
        if diff[k] > jump and ndiff[k] > jump:
            back = next((j for j in range(k + 1, min(k + max_run + 1, n))
                         if cv2.absdiff(norm[j], norm[k - 1]).mean() < ratio * ndiff[k]), None)
            if back is not None:
                torn.append((k, back - k))
                k = back + 1
                continue
        k += 1
    return px, torn


def jpeg(rgb: np.ndarray, quality: int = 80) -> bytes:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else b""
