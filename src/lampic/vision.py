"""Object detection on camera frames (optional, `--detect`): name what moved while the arm stood still.

Uses YOLOX-Tiny (Megvii, Apache-2.0), trained on COCO's 80 everyday classes (person, car,
bicycle, cup, bottle, laptop, chair, dog, ...), run through OpenCV's DNN module, so it needs
no extra Python package. The 20 MB model is downloaded once to ~/.cache/lampic/models and
checked against its SHA-256.

COCO has no "hand" class: a hand or arm reaching into the picture is reported as "person".
A robot arm can also be called "person" by COCO models, so a detection only counts when the
pixels inside its box actually change while the robot's joints are still.
"""

from __future__ import annotations

import hashlib
import os

import cv2
import numpy as np

from .net import download

MODEL_URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.onnx"
MODEL_SHA256 = "427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7"
MODEL_SIZE = 20219662
_MANUAL = (f"Download {MODEL_URL} yourself (20.2 MB) and set LAMPIC_DETECT_MODEL=/path/to/yolox_tiny.onnx")
INPUT = 416

COCO = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
        "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
        "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
        "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
        "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
        "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
        "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
        "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
        "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
        "teddy bear", "hair drier", "toothbrush"]


def model_path(cache_dir: str | None = None) -> str:
    """The detector weights: LAMPIC_DETECT_MODEL if set, else downloaded once and checked."""
    own = os.environ.get("LAMPIC_DETECT_MODEL")
    if own:
        return own
    d = os.path.join(cache_dir or os.path.expanduser("~/.cache/lampic"), "models")
    p = os.path.join(d, "yolox_tiny.onnx")
    if os.path.isfile(p) and os.path.getsize(p) == MODEL_SIZE:
        return p
    os.makedirs(d, exist_ok=True)
    tmp = p + ".download"
    try:
        download(MODEL_URL, tmp, expect_size=MODEL_SIZE)
    except Exception as e:
        raise RuntimeError(f"could not download the detector model ({e}). {_MANUAL}") from None
    with open(tmp, "rb") as f:
        got = hashlib.sha256(f.read()).hexdigest()
    if got != MODEL_SHA256:
        os.remove(tmp)
        raise RuntimeError(f"downloaded detector model has SHA-256 {got}, expected {MODEL_SHA256} "
                           f"(the download was changed on the way). {_MANUAL}")
    os.replace(tmp, p)
    return p


class Detector:
    def __init__(self, path: str | None = None, conf: float = 0.4, nms: float = 0.45):
        self.net = cv2.dnn.readNetFromONNX(path or model_path())
        self.conf, self.nms = conf, nms
        grids, strides = [], []
        for s in (8, 16, 32):
            n = INPUT // s
            yv, xv = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
            grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
            strides.append(np.full((n * n, 1), s))
        self.grid, self.stride = np.concatenate(grids), np.concatenate(strides)

    def __call__(self, rgb: np.ndarray) -> list[tuple[str, float, tuple[float, float, float, float]]]:
        """[(label, score, (x, y, w, h) in pixels)] for one RGB frame."""
        H, W = rgb.shape[:2]
        r = min(INPUT / H, INPUT / W)
        pad = np.full((INPUT, INPUT, 3), 114, np.uint8)
        pad[:int(H * r), :int(W * r)] = cv2.resize(rgb[:, :, ::-1], (int(W * r), int(H * r)))
        self.net.setInput(pad.transpose(2, 0, 1)[None].astype(np.float32))
        out = self.net.forward()[0]
        xy = (out[:, :2] + self.grid) * self.stride
        wh = np.exp(out[:, 2:4]) * self.stride
        scores = out[:, 4:5] * out[:, 5:]
        cls, sc = scores.argmax(1), scores.max(1)
        keep = sc > self.conf
        if not keep.any():
            return []
        boxes = (np.concatenate([xy - wh / 2, wh], 1)[keep] / r)
        cls, sc = cls[keep], sc[keep]
        idx = np.array(cv2.dnn.NMSBoxes(boxes.tolist(), sc.tolist(), self.conf, self.nms)).reshape(-1)
        res = []
        for i in idx:
            x, y, w, h = boxes[i]
            x0, y0 = max(0.0, x), max(0.0, y)
            x1, y1 = min(float(W), x + w), min(float(H), y + h)
            if x1 > x0 and y1 > y0:
                res.append((COCO[int(cls[i])], float(sc[i]), (x0, y0, x1 - x0, y1 - y0)))
        return res


def _iou(a, b) -> float:
    ax1, ay1, bx1, by1 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax1, bx1) - max(a[0], b[0]))
    ih = max(0.0, min(ay1, by1) - max(a[1], b[1]))
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


def track(dets: list[tuple[int, list]], max_miss: int = 4, min_iou: float = 0.2) -> list[dict]:
    """Greedy IoU tracker over sampled frames. DETS: [(frame, [(label, score, box), ...])].
    Returns tracks: {"id", "label", "frames": [f...], "boxes": [box...], "scores": [s...]}."""
    tracks: list[dict] = []
    live: list[dict] = []
    for f, ds in dets:
        used = set()
        for tr in sorted(live, key=lambda t: -t["scores"][-1]):
            best, bi = min_iou, None
            for i, (lab, _sc, box) in enumerate(ds):
                if i in used or lab != tr["label"]:
                    continue
                v = _iou(tr["boxes"][-1], box)
                if v > best:
                    best, bi = v, i
            if bi is not None:
                used.add(bi)
                lab, sc, box = ds[bi]
                tr["frames"].append(f)
                tr["boxes"].append(box)
                tr["scores"].append(sc)
                tr["miss"] = 0
            else:
                tr["miss"] += 1
        live = [t for t in live if t["miss"] <= max_miss]
        for i, (lab, sc, box) in enumerate(ds):
            if i not in used:
                t = {"id": len(tracks), "label": lab, "frames": [f], "boxes": [box], "scores": [sc], "miss": 0}
                tracks.append(t)
                live.append(t)
    for t in tracks:
        t.pop("miss", None)
    return tracks


def interpolate(t: dict) -> tuple[list[int], list[list[float]]]:
    """Box for every frame between a track's first and last sighting (linear between samples)."""
    fr, bx = np.asarray(t["frames"]), np.asarray(t["boxes"], dtype=float)
    allf = np.arange(fr[0], fr[-1] + 1)
    out = np.stack([np.interp(allf, fr, bx[:, k]) for k in range(4)], 1)
    return allf.tolist(), np.round(out, 1).tolist()


def read_frames(path: str, from_ts: float, to_ts: float | None, fps: float):
    """(t on the episode clock, RGB frame) for one episode segment of an mp4."""
    from .loaders.webdataset_loader import open_video

    c = open_video(path)
    try:
        s = c.streams.video[0]
        tb = float(s.time_base)
        c.seek(max(0, int((from_ts - 1.0) / tb)), stream=s, backward=True, any_frame=False)
        half = 0.5 / fps
        for fr in c.decode(s):
            if fr.pts is None:
                continue
            t = fr.pts * tb
            if t < from_ts - half:
                continue
            if to_ts is not None and t >= to_ts - half:
                break
            yield t - from_ts, fr.to_ndarray(format="rgb24")
    finally:
        c.close()


def scan_episode(det: Detector, ref, fps: float, still: np.ndarray | None = None, every: int = 3) -> dict:
    """Detect and track objects in one camera of one episode.

    Each track gets `moved_while_still`: the share of its sightings, taken while the arm is still,
    in which the pixels inside its box changed. That is what separates a hand moving cubes from a
    robot arm that a COCO model also calls "person"."""
    dets, motion, W, H, n = [], {}, 0, 0, 0
    prev = []
    for i, (_t, rgb) in enumerate(read_frames(ref.path, ref.from_ts, ref.to_ts, fps)):
        n = i + 1
        H, W = rgb.shape[:2]
        g = cv2.cvtColor(cv2.resize(rgb, (W // 4, H // 4), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
        prev.append(g)
        prev = prev[-4:]
        if i % every:
            continue
        ds = det(rgb)
        dets.append((i, ds))
        if len(prev) >= 4:
            motion[i] = cv2.absdiff(prev[-1], prev[0]) > 25   # changed over the last 3 frames
    tracks = track(dets)
    out = []
    for tr in tracks:
        moved, looked = 0, 0
        for f, (x, y, w, h) in zip(tr["frames"], tr["boxes"], strict=False):
            if f not in motion or (still is not None and (f >= len(still) or not still[f])):
                continue
            m = motion[f][int(y / 4): int((y + h) / 4) + 1, int(x / 4): int((x + w) / 4) + 1]
            looked += 1
            moved += int(m.size > 0 and m.mean() > 0.03)
        frames, boxes = interpolate(tr)
        out.append({"id": tr["id"], "label": tr["label"], "score": round(float(np.max(tr["scores"])), 3),
                    "first_frame": frames[0], "last_frame": frames[-1],
                    "moved_while_still": round(moved / looked, 3) if looked else None,
                    "frames": frames, "boxes_xywh": boxes})
    return {"camera": ref.key, "width": W, "height": H, "fps": fps, "frames_read": n,
            "sampled_every": every, "model": "YOLOX-Tiny (COCO, Apache-2.0)", "tracks": out}


def name_what_moved(res, workers_note: bool = False, every: int = 3, min_share: float = 0.3) -> dict:
    """For every video.scene_change finding of an AuditResult, run the detector on that episode's
    camera, add what moved to the finding's message, and return the tracks (for detections.json)."""
    from .checks.video import _hold

    th = res.thresholds
    eps = {e.index: e for e in res.dataset.episodes}
    hits = [f for f in res.findings if f.code == "video.scene_change"]
    doc = {"model": "YOLOX-Tiny (COCO 80 classes, Apache-2.0)", "episodes": []}
    if not hits:
        return doc
    det = Detector()
    for f in hits:
        ep = eps[f.episode]
        ref = next((r for r in ep.videos if r.key == f.camera), None)
        if ref is None or ref.kind != "mp4":
            continue
        m = res.ctx.motion.get(ep.index, np.zeros(ep.length))
        busy = getattr(res.ctx, "busy", {}).get(ep.index)
        st = m <= th.moving
        if busy is not None and len(busy) == len(st):
            st &= ~busy
        still = _hold(st, int(round(0.5 * ep.fps)))
        scan = scan_episode(det, ref, ep.fps, still, every=every)
        area = float(scan["width"] * scan["height"]) or 1.0

        def big(t, _area=area):  # a box over most of the picture is the model guessing at the whole scene
            return float(np.median([b[2] * b[3] for b in t["boxes_xywh"]])) > 0.5 * _area

        named = [t for t in scan["tracks"] if (t["moved_while_still"] or 0) >= min_share
                 and t["last_frame"] - t["first_frame"] >= every and t["score"] >= 0.5 and not big(t)]
        for t in scan["tracks"]:
            t["flagged"] = t in named
        f.message = f.message.replace(" (run with --detect to name what moved)", "")
        if named:
            parts = []
            for lab in sorted({t["label"] for t in named}):
                ts = [t for t in named if t["label"] == lab]
                a = min(t["first_frame"] for t in ts) / ep.fps
                b = max(t["last_frame"] for t in ts) / ep.fps
                what = "a person (or a hand/arm)" if lab == "person" else f"a {lab}"
                parts.append(f"{what}, score {max(t['score'] for t in ts):.2f}, {a:.1f}-{b:.1f} s")
            f.message += ". Detector sees: " + "; ".join(parts)
        else:
            f.message += ". Detector: nothing it knows (COCO classes) moved there"
        scan["episode"] = ep.index
        doc["episodes"].append(scan)
    return doc
