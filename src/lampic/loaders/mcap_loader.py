"""Loader for MCAP teleop recordings: one .mcap file = one episode.

Joint data: sensor_msgs/msg/JointState (ros2msg/CDR or JSON) or any JSON message
with a numeric "position" or "data" array. Camera data: sensor_msgs/msg/CompressedImage,
sensor_msgs/msg/Image (rgb8/bgr8/mono8) or foxglove.CompressedImage (JSON).

By default the state topic is the first JointState-like topic whose name does not
look like a command, and the action topic is one whose name contains "action",
"command", "leader", "target" or "cmd". Both can be set explicitly. When the topic has
sisters that differ only in the arm (/left/joint_states and /right/joint_states), all
arms are read, side by side. Topics that were not read are named in the report.
"""

from __future__ import annotations

import base64
import dataclasses
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

from .._paths import episode_numbers
from ..schema import ERROR, INFO, WARN, Dataset, Episode, Finding, VideoRef

ACTION_HINT = re.compile(r"(action|command|leader|target|cmd)", re.I)
# the part of a topic name that says which arm it is
_SIDE = re.compile(r"(?<![a-z0-9])(left|right|l|r)(?![a-z0-9])|(?<=arm)_?\d+|(?<=robot)_?\d+", re.I)
_CAMERA_SCHEMA = re.compile(r"(Image|Video)$")
IMAGE_SCHEMAS = ("sensor_msgs/msg/CompressedImage", "sensor_msgs/CompressedImage",
                 "sensor_msgs/msg/Image", "sensor_msgs/Image", "foxglove.CompressedImage",
                 "foxglove.RawImage", "foxglove_msgs/msg/CompressedImage", "foxglove_msgs/msg/RawImage")
# raw picture encodings: channels, and the OpenCV conversion to BGR
_RAW = {"bgr8": (3, None), "8uc3": (3, None), "rgb8": (3, "COLOR_RGB2BGR"), "bgra8": (4, "COLOR_BGRA2BGR"),
        "8uc4": (4, "COLOR_BGRA2BGR"), "rgba8": (4, "COLOR_RGBA2BGR"), "mono8": (1, None), "8uc1": (1, None),
        "yuv422": (2, "COLOR_YUV2BGR_UYVY"), "uyvy": (2, "COLOR_YUV2BGR_UYVY"),
        "yuv422_yuy2": (2, "COLOR_YUV2BGR_YUY2"), "yuyv": (2, "COLOR_YUV2BGR_YUY2")}
_DEPTH = re.compile(r"(16uc1|32fc1|mono16|compresseddepth)", re.I)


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


def _image_bytes(msg) -> bytes | str:
    """An encoded picture (raw ones become PNG), or the name of the encoding when it can't be read."""
    data = _get(msg, "data")
    if data is None:
        return "no data"
    if isinstance(data, str):  # JSON transport base64
        data = base64.b64decode(data)
    data = bytes(data)
    enc = (_get(msg, "encoding") or "").lower()
    if not enc:                # CompressedImage: already jpeg/png
        fmt = str(_get(msg, "format") or "")
        return fmt if _DEPTH.search(fmt) else data
    h, w = int(_get(msg, "height", 0) or 0), int(_get(msg, "width", 0) or 0)
    channels, convert = _RAW.get(enc, (0, None))
    step = int(_get(msg, "step", 0) or 0) or w * channels      # bytes per row: cameras pad rows to a round number
    if not channels or not h or not w or step < w * channels or len(data) < step * h:
        return enc
    import cv2

    rows = np.frombuffer(data, dtype=np.uint8, count=step * h).reshape(h, step)[:, :w * channels]
    img = np.ascontiguousarray(rows).reshape((h, w, channels) if channels > 1 else (h, w))
    if convert:
        img = cv2.cvtColor(img, getattr(cv2, convert))
    ok, buf = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    return buf.tobytes() if ok else enc


def _joint_vector(msg):
    names = _get(msg, "name")
    pos = _get(msg, "position")
    if pos is None:
        pos = _get(msg, "data")
    if isinstance(pos, (int, float)) and not isinstance(pos, bool):      # std_msgs/Float64
        pos = [pos]
    if pos is None or isinstance(pos, (str, bytes, bool, dict)):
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
        if raw_names:
            kept_names.append(str(raw_names[k]) if k < len(raw_names) else f"[{k}]")
    if not kept_vals:
        return None, None, skipped
    vals = np.asarray(kept_vals, dtype=np.float64).reshape(-1)
    return vals, (kept_names if raw_names else None), skipped


def _arms(topic: str, topics: list[str]) -> list[str]:
    """TOPIC and the ones that differ from it only in the arm they name, in order of the names."""
    pattern = _SIDE.sub("*", topic)
    return sorted(t for t in topics if t == topic or ("*" in pattern and _SIDE.sub("*", t) == pattern))


def _table(topic: str, msgs: list, index: int, findings: list[Finding]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """The messages of one joint topic as (log times in ns, one row per message, column names)."""
    msgs = sorted(msgs, key=lambda x: x[0])
    widths = {len(v) for _, v, _ in msgs}
    if len(widths) > 1:
        findings.append(Finding("schema", "schema.shape_mismatch", ERROR,
                                f"{topic} messages have varying lengths {sorted(widths)}", episode=index))
    width = max(widths)
    names = next((n for _, v, n in msgs if n and len(v) == width), None) or [f"{topic}[{i}]" for i in range(width)]
    x = np.full((len(msgs), width), np.nan)
    order: dict[tuple, list[int] | None] = {}      # messages may list their joints in changing order
    for r, (_, v, n) in enumerate(msgs):
        key = tuple(n or ())
        if key not in order:
            same = n and list(n) != names and set(n) == set(names) and len(n) == len(names)
            order[key] = [n.index(c) for c in names] if same else None
        x[r, :len(v)] = v if order[key] is None else v[order[key]]
    return np.array([m[0] for m in msgs], dtype=np.int64), x, list(names)


def _to_the_end(t: np.ndarray, end: int) -> np.ndarray:
    """The times T, continued at their own pace to END when they stop over a second before it."""
    step = int(np.median(np.diff(t))) if len(t) > 1 else 0
    return np.r_[t, np.arange(t[-1] + step, end + 1, step)] if step > 0 and end - t[-1] > 1e9 else t


def _side_by_side(topics: list[str], joints: dict[str, list], at: np.ndarray | None, index: int,
                  findings: list[Finding]) -> tuple[np.ndarray, np.ndarray, list[str], int]:
    """The columns of TOPICS next to each other, at the times AT (None: those of the first topic, to the end of the
    last one). A row holds the latest message of each topic at that time. Returns (times, rows, names, time from
    which every topic has one)."""
    tables = [_table(t, joints[t], index, findings) for t in topics]
    at = _to_the_end(tables[0][0], max(int(t[-1]) for t, _, _ in tables)) if at is None else at
    plain = [c for _, _, n in tables for c in n]
    repeated = len(set(plain)) < len(plain)
    cols, names = [], []
    for topic, (t, x, n) in zip(topics, tables, strict=True):
        i = np.searchsorted(t, at, side="right") - 1
        cols.append(np.where((i >= 0)[:, None], x[np.maximum(i, 0)], np.nan))
        side = "_".join(m[0].strip("_") for m in _SIDE.finditer(topic))
        names += [f"{side}_{c}" for c in n] if repeated or (len(topics) > 1 and side.lower() not in str(n[0]).lower()) else n
    return at, np.concatenate(cols, axis=1), names, max(int(t[0]) for t, _, _ in tables)


def _stops_early(topic: str, times: np.ndarray, t_ns: np.ndarray, state: np.ndarray, what: str, index: int) -> Finding | None:
    """A joint or command topic (message times TIMES) that falls silent while the robot moves on. A topic that also
    paused in the middle may only send changes, so its last message still holds."""
    gaps = np.diff(times)
    quiet = int(t_ns[-1] - times[-1])
    if len(gaps) < 3 or quiet <= max(1e9, 5 * np.median(gaps), 2 * gaps.max()):
        return None
    if len(gaps) < 10 and not (5e6 <= np.median(gaps) <= 2e8 and gaps.max() < 2 * np.median(gaps)):
        return None          # a few messages: a stream that died at once, or goals sent one by one?
    after = state[t_ns > times[-1] + 0.5e9]        # an arm needs a moment to reach its last command
    if not len(after) or not (np.ptp(after, axis=0) > 0.1 * np.ptp(state, axis=0)).any():
        return None
    late, span = max(0, int(times[0] - t_ns[0])), max(1, int(t_ns[-1] - t_ns[0]))
    most = late + quiet > span / 2
    return Finding("schema", "schema.topic_stops_early", ERROR if most else WARN,
                   f"{topic}: the {what} stop {quiet / 1e9:.1f} s before the end while the robot moves on, so those rows "
                   "repeat the last one" + (f". They also start {late / 1e9:.1f} s late" if late > 1e9 else "")
                   + (f", so more than half of the recording has no {what}" if most else ""), episode=index, value=quiet / 1e9)


def _coverage(topic: str, times: np.ndarray, span: float, index: int) -> Finding | None:
    """A camera that began after the joints or stopped before them. TIMES in seconds since the first joint row."""
    period = float(np.median(np.diff(times))) if len(times) > 2 else 0.0
    late, early = float(times[0]), span - float(times[-1])
    if max(late, early) <= max(0.5, 5 * period):
        return None
    what = " and ".join(s for s, on in ((f"starts {late:.1f} s after the joints", late > max(0.5, 5 * period)),
                                       (f"stops {early:.1f} s before they end", early > max(0.5, 5 * period))) if on)
    return Finding("video", "video.missing_frames", ERROR if max(late, early) >= 1.0 else WARN,
                   f"{topic}: the camera {what}, so part of the recording has no picture", episode=index, camera=topic,
                   value=float(max(late, early)))


def load_mcap_file(path: str, index: int, state_topic=None, action_topic=None,
                   time_source: str = "log", video: bool = True) -> Episode:
    from mcap.reader import make_reader

    dec = _Decoder()
    joints: dict[str, list] = defaultdict(list)     # topic -> [(t_ns, vals, names)]
    images: dict[str, list] = defaultdict(list)     # topic -> [(t_ns, bytes)]
    unread: dict[str, str] = {}                     # camera topic -> why it was not read
    findings: list[Finding] = []
    undecodable: set[str] = set()
    non_numeric_warned: set[str] = set()
    schemas: dict[tuple[str, str], str] = {}        # (topic, message encoding) -> schema name

    def note(code: str, severity: str, message: str, **where) -> None:
        findings.append(Finding(code.split(".")[0], code, severity, message, episode=index, **where))

    with open(path, "rb") as f:
        for schema, channel, message in make_reader(f).iter_messages():
            topic, enc = channel.topic, channel.message_encoding
            sname = schemas.setdefault((topic, enc), schema.name if schema else "")
            is_img = sname in IMAGE_SCHEMAS
            if not is_img and _CAMERA_SCHEMA.search(sname):
                unread.setdefault(topic, sname)
                continue
            is_joint = "JointState" in sname or "Float64MultiArray" in sname or (enc == "json" and not is_img)
            if not (is_img or is_joint) or topic in undecodable or (is_img and not video):
                continue
            try:
                msg = dec.decode(schema, channel, message)
                if is_img:
                    picture = _image_bytes(msg)
                else:
                    vals, names, skipped = _joint_vector(msg)
            except Exception as e:  # noqa: BLE001  one odd topic must not lose the recording
                undecodable.add(topic)
                note("schema.undecodable_topic", WARN, f"topic {topic} ({enc}, {sname}) could not be decoded ({e}); skipped")
                continue
            t = (_stamp_ns(msg) if time_source == "header" else None) or message.log_time
            if is_img:
                if isinstance(picture, bytes):
                    images[topic].append((t, picture))
                else:
                    unread.setdefault(topic, picture)
                continue
            if skipped and topic not in non_numeric_warned:
                non_numeric_warned.add(topic)
                note("schema.non_numeric_field", WARN,
                     f"topic {topic}: skipped non-numeric fields ({', '.join(skipped[:8])})")
            if vals is not None:
                joints[topic].append((t, vals, names))

    is_state = {t for (t, _), name in schemas.items() if "JointState" in name}
    ranked = sorted(joints, key=lambda t: t not in is_state)      # real JointState topics before other numbers
    if state_topic is None:
        state_topic = next((t for t in ranked if not ACTION_HINT.search(t)), None)
        states = _arms(state_topic, [t for t in joints if not ACTION_HINT.search(t)]) if state_topic else []
    else:
        states = [state_topic]
    if state_topic is None or state_topic not in joints:
        encs = sorted({e for _, e in schemas})
        listing = ", ".join(f"{t} ({e}, {n or 'no schema'})" for (t, e), n in sorted(schemas.items())[:8])
        hint = ""
        if encs and not set(encs) & {"cdr", "ros2msg", "json"}:
            hint = (f" This file uses {', '.join(encs)} messages; lampic reads ROS 2 (cdr) and JSON joint "
                    f"topics only so far.")
        raise ValueError(f"{path}: no joint state topic found (sensor_msgs/JointState, Float64MultiArray "
                         f"or JSON).{hint} Topics in the file: {listing or 'none'}. If the joints are there "
                         f"under another type, pass --state-topic")
    if action_topic is None:
        commands = [t for t in ranked if ACTION_HINT.search(t) and t not in states]
        actions = _arms(commands[0], commands) if commands else []
    else:
        actions = [action_topic] if action_topic in joints else []

    t_ns, S, state_names, begin = _side_by_side(states, joints, None, index, findings)
    signals, columns = {"observation.state": S}, {"observation.state": state_names}
    if actions:
        _, A, action_names, first = _side_by_side(actions, joints, t_ns, index, findings)
        if set(action_names) == set(state_names) and len(set(action_names)) == len(action_names) == len(state_names):
            A, action_names = A[:, [action_names.index(c) for c in state_names]], state_names
        signals["action"], columns["action"] = A, list(action_names)
        begin = max(begin, first)
    for topic in [*states, *actions]:
        times = np.sort(np.array([m[0] for m in joints[topic]], dtype=np.int64))
        silent = _stops_early(topic, times, t_ns, S, "commands" if topic in actions else "joint readings", index)
        if silent:
            findings.append(silent)
    if not actions:
        note("schema.no_action_topic", WARN, "no action/command topic found; action-vs-state checks skipped")

    # the first readings come before the first command (or before the other arm's first reading): no row to train on
    skip = int(np.searchsorted(t_ns, begin))
    if 0 < skip < len(t_ns):
        late = (begin - t_ns[0]) / 1e9
        most = skip > len(t_ns) / 2
        note("schema.rows_before_command", ERROR if most else WARN if late > 1.0 else INFO,
             f"the first {skip} readings ({late:.2f} s) came before every topic had started, so they were left out"
             + (". That is more than half of the recording" if most else ""))
        t_ns, signals = t_ns[skip:], {k: x[skip:] for k, x in signals.items()}
    t = (t_ns - t_ns[0]) / 1e9
    dt = np.diff(t)
    fps = float(1.0 / np.median(dt)) if len(dt) and np.median(dt) > 0 else 30.0

    videos = []
    for topic, frames in images.items():
        frames.sort(key=lambda x: x[0])
        shown = (np.array([tn for tn, _ in frames], dtype=np.int64) - t_ns[0]) / 1e9
        k = max(0, int(np.searchsorted(shown, 0.0, side="right")) - 1)      # the picture on show at the first row
        gap = _coverage(topic, shown[k:], float(t[-1]), index)
        if gap:
            findings.append(gap)
        videos.append(VideoRef(key=topic, kind="frames",
                               frames=[(float(s), b) for s, (_, b) in zip(shown[k:], frames[k:], strict=True)]))
    if video:
        for topic, why in unread.items():
            depth = bool(_DEPTH.search(why))
            note("video.not_checked", INFO if depth else WARN,
                 f"{topic}: {'a depth camera' if depth else 'pictures'} ({why}), which lampic does not read", camera=topic)
    rest = sorted(is_state & set(joints) - {*states, *actions})
    if rest:
        note("schema.topics_not_read", WARN, f"these joint topics were not checked: {', '.join(rest[:8])}. "
             "Pass --state-topic and --action-topic to choose others")
    return Episode(index=index, fps=fps, t=t, frame_index=np.arange(len(t)), signals=signals,
                   names=columns, videos=videos, expected_length=None, load_findings=findings)


def load_mcap(path: str, episodes=None, max_episodes=None, state_topic=None, action_topic=None,
              time_source: str = "log", video: bool = True) -> Dataset:
    if os.path.isfile(path):
        files = [path]
        root = os.path.dirname(path) or "."
    else:
        files = sorted(glob.glob(os.path.join(path, "**", "*.mcap"), recursive=True))
        root = path
    indexed_files = sorted(zip(episode_numbers(root, files), files, strict=True))
    if episodes is not None:
        wanted = set(episodes)
        indexed_files = [(ep_i, f) for ep_i, f in indexed_files if ep_i in wanted]
    if max_episodes is not None:
        indexed_files = indexed_files[:max_episodes]
    eps, ds_findings = [], []
    for ep_i, fp in indexed_files:
        try:
            eps.append(load_mcap_file(fp, ep_i, state_topic, action_topic, time_source, video))
        except Exception as e:
            ds_findings.append(Finding("schema", "schema.unreadable_episode", ERROR,
                                       f"{os.path.basename(fp)}: {e}", episode=ep_i))
    # what lampic can't read is the same in every recording: say it once, for the dataset
    said = set()
    for ep in eps:
        for f in [f for f in ep.load_findings if f.code in ("schema.topics_not_read", "video.not_checked")]:
            ep.load_findings.remove(f)
            if (f.code, f.message) not in said:
                said.add((f.code, f.message))
                ds_findings.append(dataclasses.replace(f, episode=None))
    fps = float(np.median([e.fps for e in eps])) if eps else 30.0
    return Dataset(root=root, fmt="mcap", version="mcap", fps=fps, episodes=eps,
                   load_findings=ds_findings,
                   episode_labels={ep_i: os.path.relpath(fp, root) for ep_i, fp in indexed_files})
