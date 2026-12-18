"""Write small synthetic LeRobot datasets with known, planted faults.

The scene is a rendered 2-link arm whose pose follows observation.state, so image motion and
joint motion line up exactly unless we deliberately break them.
"""

from __future__ import annotations

import json
import os
from fractions import Fraction

import av
import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

FPS = 30
NAMES = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]
W, H = 160, 120

# episode -> planted fault (episodes not listed are clean)
FAULTS = {
    1: "nan",
    2: "frozen_video",
    3: "black_frames",
    4: "video_lag",
    5: "gripper_flip",
    6: "glitch",
    7: "idle_tail",
    8: "key_swap",
    9: "frozen_encoder",
    10: "missing_frames",
    11: "zero_dropout",
    12: "stuck_zero",
    13: "camera_swap",
    14: "gripper_polarity",
    15: "gripper_scale",
    16: "lag_flicker",
    17: "lag_background",
}
# hard-but-clean viewing conditions; 16/17 also get them, 18/19 are clean episodes that must pass
CONDITIONS = {16: "flicker", 17: "background", 18: "flicker", 19: "background"}
EXPECTED_CODE = {
    "nan": "integrity.nan_inf",
    "frozen_video": "video.frozen",
    "black_frames": "video.black",
    "video_lag": "lag.desync",
    "gripper_flip": "sign.inverted",
    "glitch": "spikes.glitch",
    "idle_tail": "idle.trailing",
    "key_swap": "schema.key_swap",
    "frozen_encoder": "integrity.frozen_encoder",
    "missing_frames": "video.missing_frames",
    "zero_dropout": "spikes.zero_dropout",
    "stuck_zero": "integrity.stuck_zero",
    "camera_swap": "schema.camera_swap",
    "gripper_polarity": "gripper.polarity_flip",
    "gripper_scale": "gripper.scale_mixed",
    "lag_flicker": "lag.desync",
    "lag_background": "lag.desync",
}
N_EPISODES = 24


def trajectory(rng: np.random.Generator, n: int) -> np.ndarray:
    t = np.arange(n) / FPS
    cols = []
    for j in range(6):
        f1, f2 = rng.uniform(0.15, 0.5), rng.uniform(0.5, 1.2)
        p1, p2 = rng.uniform(0, 2 * np.pi, 2)
        amp = 40 if j < 5 else 20
        cols.append(amp * (0.7 * np.sin(2 * np.pi * f1 * t + p1) + 0.3 * np.sin(2 * np.pi * f2 * t + p2)) + (30 if j == 5 else 0))
    a = np.stack(cols, axis=1)
    # operator pauses: quick start, real motion, short settle at the end
    return a


def grasp(action: np.ndarray, state: np.ndarray, rng: np.random.Generator) -> None:
    """Close on an object mid-episode: the command squeezes to 8, the jaws stop at the object (25).
    Bigger gripper value = more open, as on SO-100/101 and ALOHA."""
    n = len(action)
    a0, a1, r = int(n * 0.35), int(n * 0.7), 6
    g = action[:, 5]
    g[a0:a0 + r] = np.linspace(g[a0], 8.0, r)
    g[a0 + r:a1] = 8.0
    g[a1:a1 + r] = np.linspace(8.0, g[min(a1 + r, n - 1)], r)
    s = np.concatenate([g[:2], g[:-2]]) + rng.normal(0, 0.05, n)
    s[a0 + 2:a1 + 2] = np.maximum(s[a0 + 2:a1 + 2], 25.0 + rng.normal(0, 0.05, len(s[a0 + 2:a1 + 2])))
    state[:, 5] = s


def _fk(s: np.ndarray):
    base = np.deg2rad(s[0])
    x0, y0 = W / 2 + 25 * np.sin(base), H - 12.0
    pts = [(x0, y0)]
    ang = np.pi / 2
    for j, L in ((1, 38), (2, 32), (3, 20)):
        ang += np.deg2rad(s[j]) * 0.9
        x0, y0 = x0 + L * np.cos(ang), y0 - L * np.sin(ang)
        pts.append((x0, y0))
    return pts, ang


def render(state: np.ndarray, rng: np.random.Generator) -> list[np.ndarray]:
    """A planar 4-link arm seen from the side; every joint changes the picture."""
    bg = (rng.integers(50, 110, size=(H // 8, W // 8, 3))).astype(np.uint8)
    bg = cv2.resize(bg, (W, H), interpolation=cv2.INTER_CUBIC)
    frames = []
    for s in state:
        img = bg.copy()
        pts, _ = _fk(s)
        cols = [(230, 200, 40), (40, 200, 230), (200, 80, 220)]
        for k in range(3):
            p, q = pts[k], pts[k + 1]
            cv2.line(img, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), cols[k], 9 - 2 * k)
        # gripper jaws: opening = gripper, rotation = wrist roll
        g = 3 + abs(s[5]) / 6
        r = np.deg2rad(s[4])
        tip = pts[-1]
        for sgn in (-1, 1):
            dx, dy = g * np.cos(r + sgn * 1.2), g * np.sin(r + sgn * 1.2)
            cv2.line(img, (int(tip[0]), int(tip[1])), (int(tip[0] + dx * 1.5), int(tip[1] + dy * 1.5)), (240, 60, 60), 4)
        noise = rng.integers(0, 3, size=img.shape, dtype=np.uint8)
        frames.append(cv2.add(img, noise))
    return frames


def render_wrist(state: np.ndarray, rng: np.random.Generator) -> list[np.ndarray]:
    """A camera riding on the wrist: the whole table slides and turns as the arm moves, and the
    gripper jaws sit still at the bottom of the picture (as on SO-100 / ALOHA wrist cameras)."""
    S = 4
    tex = rng.integers(20, 235, size=(H * S // 10, W * S // 10, 3)).astype(np.uint8)
    tex = cv2.resize(tex, (W * S, H * S), interpolation=cv2.INTER_CUBIC)
    tex = cv2.GaussianBlur(tex, (0, 0), 2)
    frames = []
    for s in state:
        pts, ang = _fk(s)
        cx, cy = pts[-1][0] * S * 0.8 + W * S * 0.1, pts[-1][1] * S * 0.8 + H * S * 0.1
        rot = np.rad2deg(ang + np.deg2rad(s[4]) * 0.5)
        M = cv2.getRotationMatrix2D((cx, cy), rot, 1.0)
        M[0, 2] += W / 2 - cx
        M[1, 2] += H / 2 - cy
        img = cv2.warpAffine(tex, M, (W, H), borderMode=cv2.BORDER_REFLECT)
        g = int(4 + abs(s[5]) / 2)
        for sgn in (-1, 1):
            x = W // 2 + sgn * g
            cv2.rectangle(img, (x - 5, H - 30), (x + 5, H), (40, 40, 45), -1)
        noise = rng.integers(0, 3, size=img.shape, dtype=np.uint8)
        frames.append(cv2.add(img, noise))
    return frames


def write_mp4(path: str, frames: list[np.ndarray], start_pts: int = 0) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    c = av.open(path, "w")
    s = c.add_stream("libx264", rate=FPS)
    s.width, s.height, s.pix_fmt = W, H, "yuv420p"
    s.options = {"crf": "23", "g": "2"}
    for i, fr in enumerate(frames):
        vf = av.VideoFrame.from_ndarray(fr, format="rgb24")
        vf.pts = start_pts + i
        vf.time_base = Fraction(1, FPS)
        for p in s.encode(vf):
            c.mux(p)
    for p in s.encode():
        c.mux(p)
    c.close()


def make_episode(i: int, rng: np.random.Generator, n: int = 240, swap_all: bool = False):
    fault = None if swap_all else FAULTS.get(i)
    action = trajectory(rng, n)
    state = np.vstack([np.repeat(action[:1], 2, axis=0), action[:-2]])  # follower lags 2 frames
    state = state + rng.normal(0, 0.05, state.shape)
    if fault != "stuck_zero":
        action[:, 5] = np.abs(action[:, 5]) + 5.0
        state[:, 5] = np.abs(state[:, 5]) + 5.0
        grasp(action, state, rng)
    if fault == "idle_tail":            # after the grasp, so nothing moves in the tail
        hold = int(3.5 * FPS)
        action[-hold:] = action[-hold - 1]
        state[-hold:] = state[-hold - 1]
    render_state = state.copy()
    if fault == "gripper_polarity":     # whole episode recorded with the opposite convention
        action[:, 5] = 60 - action[:, 5]
        state[:, 5] = 60 - state[:, 5]
    if fault == "gripper_scale":        # this episode's gripper logged as 0..1 instead of 0..60
        action[:, 5] /= 60.0
        state[:, 5] /= 60.0
    if fault == "gripper_flip":
        action[:, 5] = 60 - action[:, 5]
    if fault == "key_swap":
        action[:, [0, 1]] = action[:, [1, 0]]
    if fault == "frozen_encoder":
        state[100:160, 2] = state[100, 2]
    if fault == "glitch":
        state[120, 1] += 400.0
    if fault == "zero_dropout":
        big = np.abs(state[:, 0]) > 25
        k = next(i for i in range(60, n - 3) if big[i - 1: i + 3].all())
        state[k: k + 2, 0] = 0.0   # two frames of encoder reading exactly 0.0
    if fault == "stuck_zero":
        state[:, 5] = np.abs(state[:, 5]) + 5.0      # gripper never reads 0 normally...
        action[:, 5] = np.abs(action[:, 5]) + 5.0
        state[150:200, 5] = 0.0                     # ...but here it reads exactly 0.0 for 1.7 s
    if fault == "nan":
        state[60:63, 4] = np.nan
    frames = render(render_state, rng)
    wrist = render_wrist(render_state, rng)
    if fault == "frozen_video":
        for k in range(80, 95):
            frames[k] = frames[79]
    if fault == "black_frames":
        for k in (30, 31, 32, 33):
            frames[k] = np.zeros_like(frames[k])
    if fault in ("video_lag", "lag_flicker", "lag_background"):
        k = 6 if fault == "video_lag" else 9     # video 200 / 300 ms late (both cameras)
        frames = [frames[0]] * k + frames[:-k]
        wrist = [wrist[0]] * k + wrist[:-k]
    cond = None if swap_all else CONDITIONS.get(i)
    if cond == "flicker":
        frames = flicker(frames, rng)
    if cond == "background":
        frames = walker(frames, rng)
    if fault == "missing_frames":
        frames = frames[:-5]
    if fault == "missing_frames":
        wrist = wrist[:-5]
    if fault == "camera_swap" or swap_all:
        frames, wrist = wrist, frames
    return action.astype(np.float32), state.astype(np.float32), frames, wrist


def flicker(frames: list[np.ndarray], rng: np.random.Generator) -> list[np.ndarray]:
    """Auto-exposure hunting / mains flicker: brightness jumps +-25% every few frames."""
    out, g = [], 1.0
    for k, f in enumerate(frames):
        if k % int(rng.integers(2, 6)) == 0:
            g = float(rng.uniform(0.75, 1.25))
        out.append(np.clip(f.astype(np.float32) * g, 0, 255).astype(np.uint8))
    return out


def walker(frames: list[np.ndarray], rng: np.random.Generator) -> list[np.ndarray]:
    """Someone walking around behind the arm: a large dark shape moving on its own schedule."""
    out = []
    x, v = 10.0, 0.0
    for f in frames:
        v = float(np.clip(v + rng.normal(0, 1.5), -6, 6)) if rng.random() < 0.7 else 0.0
        x = float(np.clip(x + v, 0, 45))
        g = f.copy()
        cv2.rectangle(g, (int(x), 10), (int(x) + 28, 80), (25, 30, 35), -1)
        cv2.circle(g, (int(x) + 14, 8), 8, (60, 50, 40), -1)
        out.append(g)
    return out


def write_v21(root: str, n_episodes: int = 20, seed: int = 0, n_frames: int = 240, swap_all: bool = False) -> str:
    """swap_all: no faults, but the front and wrist videos are filed under each other's keys in every episode."""
    rng = np.random.default_rng(seed)
    features = {
        "action": {"dtype": "float32", "shape": [6], "names": NAMES},
        "observation.state": {"dtype": "float32", "shape": [6], "names": NAMES},
        "observation.images.front": {"dtype": "video", "shape": [H, W, 3], "names": ["height", "width", "channels"]},
        "observation.images.wrist": {"dtype": "video", "shape": [H, W, 3], "names": ["height", "width", "channels"]},
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
    }
    os.makedirs(os.path.join(root, "meta"), exist_ok=True)
    eps_meta = []
    gidx = 0
    for i in range(n_episodes):
        action, state, frames, wrist = make_episode(i, rng, n_frames, swap_all)
        n = len(action)
        tbl = pa.table({
            "action": pa.array(action.tolist(), type=pa.list_(pa.float32())),
            "observation.state": pa.array(state.tolist(), type=pa.list_(pa.float32())),
            "timestamp": pa.array((np.arange(n) / FPS).astype(np.float32)),
            "frame_index": pa.array(np.arange(n, dtype=np.int64)),
            "episode_index": pa.array(np.full(n, i, dtype=np.int64)),
            "index": pa.array(np.arange(gidx, gidx + n, dtype=np.int64)),
            "task_index": pa.array(np.zeros(n, dtype=np.int64)),
        })
        gidx += n
        dp = os.path.join(root, "data", "chunk-000", f"episode_{i:06d}.parquet")
        os.makedirs(os.path.dirname(dp), exist_ok=True)
        pq.write_table(tbl, dp)
        write_mp4(os.path.join(root, "videos", "chunk-000", "observation.images.front", f"episode_{i:06d}.mp4"), frames)
        write_mp4(os.path.join(root, "videos", "chunk-000", "observation.images.wrist", f"episode_{i:06d}.mp4"), wrist)
        eps_meta.append({"episode_index": i, "tasks": ["move"], "length": n})
    with open(os.path.join(root, "meta", "episodes.jsonl"), "w") as f:
        for r in eps_meta:
            f.write(json.dumps(r) + "\n")
    info = {
        "codebase_version": "v2.1", "robot_type": "synthetic", "total_episodes": n_episodes,
        "total_frames": gidx, "fps": FPS, "chunks_size": 1000,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": features,
    }
    with open(os.path.join(root, "meta", "info.json"), "w") as f:
        json.dump(info, f, indent=2)
    return root
