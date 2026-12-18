"""Loader for MCAP teleop recordings: one .mcap file = one episode.

Joint data: sensor_msgs/msg/JointState (ros2msg/CDR or JSON) or any JSON message
with a numeric "position" or "data" array. Camera data: sensor_msgs/msg/CompressedImage,
sensor_msgs/msg/Image (rgb8/bgr8/mono8) or foxglove.CompressedImage (JSON).

By default the state topic is the first JointState-like topic whose name does not
look like a command, and the action topic is one whose name contains "action",
"command", "leader", "target" or "cmd". Both can be set explicitly.
"""

from __future__ import annotations

import base64
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

from ..schema import ERROR, WARN, Dataset, Episode, Finding, VideoRef

ACTION_HINT = re.compile(r"(action|command|leader|target|cmd)", re.I)
IMAGE_SCHEMAS = ("sensor_msgs/msg/CompressedImage", "sensor_msgs/CompressedImage",
                 "sensor_msgs/msg/Image", "sensor_msgs/Image", "foxglove.CompressedImage",
                 "foxglove.RawImage")


def is_mcap(path: str) -> bool:
    if os.path.isfile(path):
        return path.endswith(".mcap")
    return bool(glob.glob(os.path.join(path, "*.mcap")) or glob.glob(os.path.join(path, "**", "*.mcap"), recursive=True))


def _get(msg, key, default=None):
    if isinstance(msg, dict):
        return msg.get(key, default)
    return getattr(msg, key, default)


def _stamp_ns(msg) -> int | None:
    h = _get(msg, "header")
    if h is None:
        return None
    s = _get(h, "stamp")
    if s is None:
        return None
    sec = _get(s, "sec", _get(s, "secs", 0)) or 0
    nsec = _get(s, "nanosec", _get(s, "nsec", 0)) or 0
    v = int(sec) * 1_000_000_000 + int(nsec)
    return v if v > 0 else None


class _Decoder:
    def __init__(self):
        self._ros2 = None
        self._cache = {}

    def decode(self, schema, channel, message):
        enc = channel.message_encoding
        if enc == "json":
            return json.loads(message.data)
        if enc in ("ros2msg", "cdr"):
            if self._ros2 is None:
                from mcap_ros2.decoder import DecoderFactory
                self._ros2 = DecoderFactory()
            key = schema.id if schema else None
            dec = self._cache.get(key)
            if dec is None:
                dec = self._ros2.decoder_for(enc, schema)
                self._cache[key] = dec
            return dec(message.data)
        raise ValueError(f"unsupported message encoding {enc!r}")


def _image_bytes(msg) -> bytes | None:
    """Return an encoded (jpeg/png) image, encoding raw images to PNG if needed."""
    fmt = _get(msg, "format")
    data = _get(msg, "data")
    if data is None:
        return None
    if isinstance(data, str):  # JSON transport base64
        data = base64.b64decode(data)
    data = bytes(data)
    if fmt is not None and _get(msg, "encoding") is None:
        return data  # CompressedImage: already jpeg/png
    enc = (_get(msg, "encoding") or "").lower()
    h, w = int(_get(msg, "height", 0) or 0), int(_get(msg, "width", 0) or 0)
    if not h or not w:
        return data
    import cv2

    arr = np.frombuffer(data, dtype=np.uint8)
    if enc in ("rgb8", "bgr8") and arr.size >= h * w * 3:
        img = arr[: h * w * 3].reshape(h, w, 3)
        if enc == "rgb8":
            img = img[:, :, ::-1]
    elif enc in ("mono8", "8uc1") and arr.size >= h * w:
        img = arr[: h * w].reshape(h, w)
    else:
        return None
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes() if ok else None


def _joint_vector(msg):
    names = _get(msg, "name")
    pos = _get(msg, "position")
    if pos is None:
        pos = _get(msg, "data")
    if pos is None:
        return None, None, []
    raw_list = list(pos)
    raw_names = list(names) if names else None
    kept_vals: list[float] = []
    kept_names: list[str] = []
    skipped: list[str] = []
    for k, v in enumerate(raw_list):
        if isinstance(v, bool) or not isinstance(v, (int, float, np.number)):
            try:
                fv = float(v)
            except (TypeError, ValueError):
                skipped.append(str(raw_names[k]) if raw_names and k < len(raw_names) else f"[{k}]")
                continue
        else:
            fv = float(v)
        kept_vals.append(fv)
        if raw_names and k < len(raw_names):
            kept_names.append(str(raw_names[k]))
    if not kept_vals:
        return None, None, skipped
    vals = np.asarray(kept_vals, dtype=np.float64).reshape(-1)
    return vals, (kept_names if raw_names else None), skipped


def load_mcap_file(path: str, index: int, state_topic=None, action_topic=None,
                   time_source: str = "log") -> Episode:
    from mcap.reader import make_reader

    dec = _Decoder()
    joints: dict[str, list] = defaultdict(list)     # topic -> [(t_ns, vals, names)]
    images: dict[str, list] = defaultdict(list)     # topic -> [(t_ns, bytes)]
    findings: list[Finding] = []
    undecodable: set[str] = set()
    non_numeric_warned: set[str] = set()
    seen: set[tuple[str, str, str]] = set()
    with open(path, "rb") as f:
        reader = make_reader(f)
        for schema, channel, message in reader.iter_messages():
            sname = schema.name if schema else ""
            if len(seen) < 50:
                seen.add((channel.topic, channel.message_encoding, sname))
            is_img = sname in IMAGE_SCHEMAS
            is_joint = ("JointState" in sname) or ("Float64MultiArray" in sname) or (
                channel.message_encoding == "json" and not is_img)
            if not (is_img or is_joint) or channel.topic in undecodable:
                continue
            try:
                msg = dec.decode(schema, channel, message)
            except Exception as e:
                undecodable.add(channel.topic)
                findings.append(Finding("schema", "schema.undecodable_topic", WARN,
                                        f"topic {channel.topic} ({channel.message_encoding}, {sname}) could not be decoded ({e}); skipped",
                                        episode=index))
                continue
            t = message.log_time
            if time_source == "header":
                t = _stamp_ns(msg) or t
            if is_img:
                b = _image_bytes(msg)
                if b is not None:
                    images[channel.topic].append((t, b))
            else:
                vals, names, skipped = _joint_vector(msg)
                if skipped and channel.topic not in non_numeric_warned:
                    non_numeric_warned.add(channel.topic)
                    findings.append(Finding(
                        "schema", "schema.non_numeric_field", WARN,
                        f"topic {channel.topic}: skipped non-numeric fields ({', '.join(skipped[:8])})",
                        episode=index,
                    ))
                if vals is not None:
                    joints[channel.topic].append((t, vals, names))

    if state_topic is None:
        cands = [k for k in joints if not ACTION_HINT.search(k)]
        state_topic = cands[0] if cands else None
    if action_topic is None:
        cands = [k for k in joints if ACTION_HINT.search(k) and k != state_topic]
        action_topic = cands[0] if cands else None
    if state_topic is None or state_topic not in joints:
        encs = sorted({e for _, e, _ in seen})
        listing = ", ".join(f"{t} ({e}, {n or 'no schema'})" for t, e, n in sorted(seen)[:8])
        hint = ""
        if encs and not set(encs) & {"cdr", "ros2msg", "json"}:
            hint = (f" This file uses {', '.join(encs)} messages; lampic reads ROS 2 (cdr) and JSON joint "
                    f"topics only so far.")
        raise ValueError(f"{path}: no joint state topic found (sensor_msgs/JointState, Float64MultiArray "
                         f"or JSON).{hint} Topics in the file: {listing or 'none'}. If the joints are there "
                         f"under another type, pass --state-topic")

    st = joints[state_topic]
    st.sort(key=lambda x: x[0])
    dims = {len(v) for _, v, _ in st}
    if len(dims) > 1:
        findings.append(Finding("schema", "schema.shape_mismatch", ERROR,
                                f"{state_topic} messages have varying lengths {sorted(dims)}", episode=index))
    D = max(dims)
    state_names = next((n for _, _, n in st if n), None) or [f"{state_topic}[{i}]" for i in range(D)]
    S = np.full((len(st), D), np.nan)
    for r, (_, v, n) in enumerate(st):
        if n and state_names and list(n) != list(state_names) and set(n) == set(state_names):
            order = [list(n).index(x) for x in state_names]
            v = v[order]
        S[r, : len(v)] = v
    t_ns = np.array([x[0] for x in st], dtype=np.int64)
    t0 = int(t_ns[0])
    t = (t_ns - t0) / 1e9
    dt = np.diff(t)
    fps = float(1.0 / np.median(dt)) if len(dt) and np.median(dt) > 0 else 30.0

    signals = {"observation.state": S}
    names = {"observation.state": list(state_names)}
    if action_topic and action_topic in joints:
        at = sorted(joints[action_topic], key=lambda x: x[0])
        a_names = next((n for _, _, n in at if n), None)
        Da = max(len(v) for _, v, _ in at)
        A_raw = np.full((len(at), Da), np.nan)
        for r, (_, v, _) in enumerate(at):
            A_raw[r, : len(v)] = v
        if a_names and set(a_names) == set(state_names) and list(a_names) != list(state_names):
            A_raw = A_raw[:, [list(a_names).index(x) for x in state_names]]
            a_names = list(state_names)
        a_t = np.array([x[0] for x in at], dtype=np.int64)
        # zero-order hold: the latest command at or before each state sample
        idx = np.searchsorted(a_t, t_ns, side="right") - 1
        A = np.where((idx >= 0)[:, None], A_raw[np.clip(idx, 0, None)], np.nan)
        signals["action"] = A
        names["action"] = list(a_names) if a_names else [f"{action_topic}[{i}]" for i in range(Da)]
    else:
        findings.append(Finding("schema", "schema.no_action_topic", WARN,
                                "no action/command topic found; action-vs-state checks skipped", episode=index))

    videos = []
    for topic, frames in images.items():
        frames.sort(key=lambda x: x[0])
        videos.append(VideoRef(key=topic, kind="frames",
                               frames=[((tn - t0) / 1e9, b) for tn, b in frames]))
    ep = Episode(index=index, fps=fps, t=t, frame_index=np.arange(len(t)), signals=signals,
                 names=names, videos=videos, expected_length=None, load_findings=findings)
    return ep


def load_mcap(path: str, episodes=None, max_episodes=None, state_topic=None, action_topic=None,
              time_source: str = "log") -> Dataset:
    if os.path.isfile(path):
        files = [path]
        root = os.path.dirname(path) or "."
    else:
        files = sorted(glob.glob(os.path.join(path, "**", "*.mcap"), recursive=True))
        root = path
    ep_map_path = os.path.join(root, ".lampic_episode_map.json") if os.path.isdir(root) else ""
    ep_map: dict[str, int] = {}
    if ep_map_path and os.path.isfile(ep_map_path):
        try:
            with open(ep_map_path, encoding="utf-8") as _ef:
                ep_map = json.loads(_ef.read())
        except Exception:
            ep_map = {}
    indexed_files = [
        (int(ep_map.get(os.path.relpath(f, root).replace(os.sep, "/"), i)), f)
        for i, f in enumerate(files)
    ]
    if episodes is not None:
        wanted = set(episodes)
        indexed_files = [(ep_i, f) for ep_i, f in indexed_files if ep_i in wanted]
    if max_episodes is not None:
        indexed_files = indexed_files[:max_episodes]
    eps, ds_findings = [], []
    for ep_i, fp in indexed_files:
        try:
            eps.append(load_mcap_file(fp, ep_i, state_topic, action_topic, time_source))
        except Exception as e:
            ds_findings.append(Finding("schema", "schema.unreadable_episode", ERROR,
                                       f"{os.path.basename(fp)}: {e}", episode=ep_i))
    fps = float(np.median([e.fps for e in eps])) if eps else 30.0
    return Dataset(root=root, fmt="mcap", version="mcap", fps=fps, episodes=eps,
                   load_findings=ds_findings,
                   episode_labels={ep_i: os.path.relpath(fp, root) for ep_i, fp in indexed_files})
