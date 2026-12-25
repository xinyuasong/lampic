"""Fast incremental checks that run frame-by-frame while an episode is being recorded.

Covers the cheap checks in O(1) work per frame:
  - camera FPS drops and frozen / black frames
  - stuck or exact-0.0 encoders
  - gripper command-vs-measured direction
  - idle stretches over N seconds
  - joint jerk / glitch spikes

Heavy optical-flow desync stays an after-the-episode check in LiveSupervisor.
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from ..checks._util import _strip, quaternion_groups
from ..checks.kinematics import _QUAT, _groups, _rotations, _same_turn
from ..config import Thresholds
from ..context import is_gripper, no_place, position_columns
from ..schema import ERROR, WARN, Finding


def _fmt_ts(sec: float) -> str:
    sec = max(0.0, float(sec))
    m = int(sec // 60)
    s = int(sec % 60)
    return f"{m:02d}:{s:02d}"


def own_command(j: int, names: list[str], action_names: list[str]) -> int:
    """The column of the command for reading J: the one with the same name, else the one in the same place. temperature[0] and
    qpos[0] share no more than a number."""
    word = lambda n: re.sub(r"^(?:observation\.)?state\[|^action\[", "[", n)  # noqa: E731
    if j < len(names) and (j >= len(action_names) or _strip(action_names[j]) != _strip(names[j])):
        same = [k for k, n in enumerate(action_names) if _strip(n) == _strip(names[j]) and (not _strip(n).startswith("[") or word(n) == word(names[j]))]
        if len(same) == 1:
            return same[0]
    return j


@dataclass
class _CamState:
    last_t: float | None = None
    last_gray: np.ndarray | None = None
    frozen_start: int | None = None
    frozen_start_t: float = 0.0
    frozen_count: int = 0
    frozen_emitted: bool = False
    black_count: int = 0
    black_emitted: bool = False
    awake: bool = False          # it has shown a picture in this take
    fps_drops: int = 0
    fps_drop_emitted: bool = False


_RPY = re.compile(r"^(.*?)[._]?(roll|pitch|yaw)$", re.I)


def _full_turn(a: float, b: float, least: float = 0.0) -> bool:
    """Are A and B the two ends of an angle that starts again after a full turn, in radians or degrees? One that has been
    below 0 (LEAST: its lowest reading) doesn't go from 0 to a full turn."""
    lo, hi = min(a, b), max(a, b)
    return any(abs(hi - lo - full) <= 0.01 * full and (abs(lo + hi) <= 0.01 * full or abs(lo) <= 0.01 * full and least >= -0.01 * full)
               for full in (2 * np.pi, 360.0))


class StreamingMonitor:
    """Stateful per-episode streaming checker fed one frame at a time during recording."""

    def __init__(
        self,
        fps: float = 30.0,
        joint_names: list[str] | None = None,
        th: Thresholds | None = None,
        idle_stretch_s: float | None = None,
        gripper_names: list[str] | None = None,
        expected_gripper_higher_open: bool | None = None,
        action_names: list[str] | None = None,
    ) -> None:
        self.fps = float(fps)
        self.joint_names = list(joint_names or [])
        self.action_names = list(map(str, action_names or []))
        self._own: dict[int, int] = {}
        self.th = th or Thresholds()
        self.idle_stretch_s = float(idle_stretch_s if idle_stretch_s is not None else self.th.idle_tail_s)
        self.gripper_names = set(gripper_names or [])
        self.expected_gripper_higher_open = expected_gripper_higher_open

        # Cross-episode running scales (updated as clean motion is observed)
        self._step_hist: list[np.ndarray] = []
        self._joint_scale: np.ndarray | None = None
        self._rotations: list[list[int]] | None = None      # the columns of each rotation, by name
        self._nonzero_seen: np.ndarray | None = None
        self.reset(episode_index=0)

    def reset(self, episode_index: int) -> None:
        self.episode_index = episode_index
        self.frame_idx = 0
        self.findings: list[Finding] = []
        self._cams: dict[str, _CamState] = {}
        self._prev_state: np.ndarray | None = None
        self._prev2_state: np.ndarray | None = None
        self._prev_t: float | None = None
        self._t0: float | None = None

        # Per-joint encoder tracking
        self._zero_run: np.ndarray | None = None
        self._zero_start: np.ndarray | None = None
        self._zero_emitted: np.ndarray | None = None
        self._frozen_run: np.ndarray | None = None
        self._frozen_start: np.ndarray | None = None
        self._frozen_emitted: np.ndarray | None = None
        self._spike_emitted: set[int] = set()

        # The last 0.2 s of readings, and how far each joint has been in this take
        self._recent: deque[np.ndarray] = deque(maxlen=max(1, int(round(0.2 * self.fps))) + 1)
        self._lo: np.ndarray | None = None
        self._hi: np.ndarray | None = None
        self._up: np.ndarray | None = None      # per joint: frames in a row it has been moving up (down)
        self._down: np.ndarray | None = None

        # Idle tracking
        self._idle_start_idx: int | None = None
        self._idle_start_t: float = 0.0
        self._idle_emitted: bool = False
        self._last_motion: float = 0.0

        # Gripper tracking
        self._grip_state: list[float] = []
        self._grip_action: list[float] = []
        self._grip_flip_emitted: bool = False
        self._grip_pol_emitted: bool = False

    def _is_gripper_idx(self, j: int) -> bool:
        if j < len(self.joint_names):
            name = self.joint_names[j]
            return name in self.gripper_names or is_gripper(name)
        return str(j) in self.gripper_names

    def _joint_name(self, j: int) -> str:
        if j < len(self.joint_names):
            return self.joint_names[j]
        return f"joint[{j}]"

    def _ensure_joint_buffers(self, dim: int) -> None:
        if self._zero_run is not None and len(self._zero_run) == dim:
            return
        self._zero_run = np.zeros(dim, dtype=np.int64)
        self._zero_start = np.zeros(dim, dtype=np.int64)
        self._zero_emitted = np.zeros(dim, dtype=bool)
        self._frozen_run = np.zeros(dim, dtype=np.int64)
        self._frozen_start = np.zeros(dim, dtype=np.int64)
        self._frozen_emitted = np.zeros(dim, dtype=bool)
        if self._nonzero_seen is None or len(self._nonzero_seen) != dim:
            self._nonzero_seen = np.zeros(dim, dtype=bool)
        if self._joint_scale is None or len(self._joint_scale) != dim:
            self._joint_scale = np.ones(dim, dtype=np.float64)

    def push_frame(
        self,
        t: float,
        state: np.ndarray | None = None,
        action: np.ndarray | None = None,
        images: dict[str, np.ndarray] | None = None,
    ) -> list[Finding]:
        """Ingest one live frame and return any newly triggered findings."""
        new_findings: list[Finding] = []
        if self._t0 is None:
            self._t0 = float(t)
        rel_t = float(t) - self._t0
        idx = self.frame_idx

        if state is not None:
            s = np.asarray(state, dtype=np.float64).reshape(-1)
            a = np.asarray(action, dtype=np.float64).reshape(-1) if action is not None else None
            self._ensure_joint_buffers(len(s))
            new_findings.extend(self._check_joints(idx, rel_t, s, a))

        if images:
            for cam_key, img in images.items():
                new_findings.extend(self._check_camera(idx, rel_t, float(t), cam_key, img))

        self._prev_t = float(t)
        self.frame_idx += 1
        self.findings.extend(new_findings)
        return new_findings

    def _one_joint_moves(self, s: np.ndarray) -> bool:
        """At least one joint has been moving one way for 0.3 s, at 6 x the deadband (0.3) of its typical step
        or faster. The motion estimate is a mean over all joints, so on a robot with many of them one joint
        moving on its own would read as idle. A joint that has gone nowhere yet (under 5 steps) only shows
        sensor noise. The same rule as an audit's (context.lone_motion)."""
        assert self._joint_scale is not None
        if self._lo is None or self._hi is None or len(self._lo) != len(s):
            self._recent.clear()
            self._lo, self._hi = s.copy(), s.copy()
            self._up, self._down = np.zeros(len(s), dtype=np.int64), np.zeros(len(s), dtype=np.int64)
        assert self._up is not None and self._down is not None
        self._recent.append(s.copy())
        self._lo, self._hi = np.minimum(self._lo, s), np.maximum(self._hi, s)
        if len(self._recent) < (self._recent.maxlen or 0):
            return False
        step = np.maximum(self._joint_scale, 1e-6)
        gone = (s - self._recent[0]) / step
        bar = 6 * self.th.idle_deadband * (len(self._recent) - 1)
        ok = position_columns(self.joint_names, len(s)) & (self._hi - self._lo >= 5 * step)
        self._up = np.where(ok & (gone >= bar), self._up + 1, 0)
        self._down = np.where(ok & (gone <= -bar), self._down + 1, 0)
        return bool(max(self._up.max(), self._down.max()) >= 0.3 * self.fps)

    def _same_rotation(self, j: int) -> bool:
        """Is joint J a part of a rotation, and the jump of the last two rows only another way to write it?"""
        if self._rotations is None:
            names = [str(n) for n in self.joint_names]
            self._rotations = [*quaternion_groups(names).values(), *_groups(names, _QUAT, "xyzw").values(), *_rotations(names),
                               *_rotations(names, _RPY, ("roll", "pitch", "yaw"))]
        for c in self._rotations:
            if j not in c or self._prev2_state is None or self._prev_state is None or max(c) >= len(self._prev_state):
                continue
            a, b = self._prev2_state[c], self._prev_state[c]
            if len(c) == 4 and a @ b < -np.cos(0.075) or len(c) == 3 and _same_turn(self.joint_names[j], (a, b)):
                return True
        return False

    def _check_joints(
        self, idx: int, rel_t: float, s: np.ndarray, a: np.ndarray | None
    ) -> list[Finding]:
        out: list[Finding] = []
        dim = len(s)

        # NaN / Inf check
        if not np.all(np.isfinite(s)):
            bad_j = int(np.nonzero(~np.isfinite(s))[0][0])
            out.append(Finding(
                "integrity", "integrity.nan_inf", ERROR,
                f"{self._joint_name(bad_j)} has NaN/Inf at {_fmt_ts(rel_t)}",
                episode=self.episode_index, frames=(idx, idx), joint=self._joint_name(bad_j),
            ))
            return out

        assert self._nonzero_seen is not None
        assert self._zero_run is not None and self._zero_start is not None and self._zero_emitted is not None
        assert self._frozen_run is not None and self._frozen_start is not None and self._frozen_emitted is not None
        assert self._joint_scale is not None

        self._nonzero_seen |= (np.abs(s) > 1e-9)
        one_moves = self._one_joint_moves(s)

        if self._prev_state is not None:
            step = np.abs(s - self._prev_state)
            self._step_hist.append(step)
            if len(self._step_hist) > 600:
                self._step_hist = self._step_hist[-600:]
            if len(self._step_hist) >= 20 and idx % 10 == 0:
                arr = np.stack(self._step_hist, axis=0)
                p95 = np.percentile(arr, 95, axis=0)
                self._joint_scale = np.where(p95 > 1e-6, p95, self._joint_scale)

            # Motion estimate for idle & frozen-video checks
            norm = np.maximum(self._joint_scale, 1e-6)
            motion = float(np.minimum(step / norm, 10.0).mean())
            self._last_motion = motion

            # Idle stretch over N seconds
            if motion < self.th.idle_deadband and not one_moves:
                if self._idle_start_idx is None:
                    self._idle_start_idx = idx
                    self._idle_start_t = rel_t
                dur = rel_t - self._idle_start_t
                if dur >= self.idle_stretch_s and not self._idle_emitted:
                    self._idle_emitted = True
                    out.append(Finding(
                        "idle", "idle.live_stretch", WARN,
                        f"robot idle for {dur:.1f} s at {_fmt_ts(self._idle_start_t)}",
                        episode=self.episode_index, frames=(self._idle_start_idx, idx), value=dur,
                    ))
            else:
                self._idle_start_idx = None
                self._idle_emitted = False

            # Joint jerk / jump-and-return spike (using 3-frame window)
            if self._prev2_state is not None and len(self._step_hist) >= 15:
                d_prev = np.abs(self._prev_state - self._prev2_state)
                d_curr = np.abs(s - self._prev_state)
                d_span = np.abs(s - self._prev2_state)
                for j in range(dim):
                    if j in self._spike_emitted:
                        continue
                    sc = max(float(self._joint_scale[j]), 1e-3)
                    least = float(self._lo[j]) if self._lo is not None else 0.0
                    if _full_turn(float(self._prev2_state[j]), float(self._prev_state[j]), least) or self._same_rotation(j):
                        continue        # 179.99, -179.99, 179.99 degrees is one place
                    # Classic 1-frame glitch: jumps >= 15x p95 step and comes right back
                    if d_prev[j] > 15.0 * sc and d_curr[j] > 15.0 * sc and d_span[j] < 0.35 * d_prev[j]:
                        self._spike_emitted.add(j)
                        out.append(Finding(
                            "spikes", "spikes.glitch", ERROR,
                            f"{self._joint_name(j)} jerk spike ({d_prev[j]:.1f}) at {_fmt_ts(rel_t)}",
                            episode=self.episode_index, frames=(idx - 1, idx),
                            joint=self._joint_name(j), value=float(d_prev[j]),
                        ))

            # Stuck exact-0.0 and frozen encoder checks
            min_stuck_frames = max(10, int(round(1.0 * self.fps)))
            for j in range(dim):
                # Exact 0.0 encoder dropout / stuck zero
                cmd_nonzero = (abs(a[j]) > 1e-3) if (a is not None and j < len(a)) else self._nonzero_seen[j]
                if s[j] == 0.0 and cmd_nonzero:
                    if self._zero_run[j] == 0:
                        self._zero_start[j] = idx
                    self._zero_run[j] += 1
                    if self._zero_run[j] >= min_stuck_frames and not self._zero_emitted[j]:
                        self._zero_emitted[j] = True
                        dur = self._zero_run[j] / self.fps
                        out.append(Finding(
                            "integrity", "integrity.stuck_zero", ERROR,
                            f"{self._joint_name(j)} stuck at 0.0 for {dur:.1f} s at {_fmt_ts(self._zero_start[j] / self.fps)}",
                            episode=self.episode_index, frames=(int(self._zero_start[j]), idx),
                            joint=self._joint_name(j), value=dur,
                        ))
                else:
                    self._zero_run[j] = 0

                # Frozen encoder (skip grippers since blocked jaws are normal)
                # a speed or a step of 0 is no place far away from the reading
                if j not in self._own:
                    self._own[j] = own_command(j, self.joint_names, self.action_names)
                c = self._own[j]
                # (one that is given by its number too: that says which column it is, not which way it runs)
                if not self._is_gripper_idx(j) and str(j) not in self.gripper_names and a is not None and c < len(a) and not (
                        c < len(self.action_names) and no_place(self.action_names[c])):
                    cmd_away = abs(a[c] - s[j]) > max(5.0 * float(self._joint_scale[j]), 1.0)
                    if step[j] == 0.0 and cmd_away:
                        if self._frozen_run[j] == 0:
                            self._frozen_start[j] = idx
                        self._frozen_run[j] += 1
                        if self._frozen_run[j] >= min_stuck_frames and not self._frozen_emitted[j]:
                            self._frozen_emitted[j] = True
                            dur = self._frozen_run[j] / self.fps
                            out.append(Finding(
                                "integrity", "integrity.frozen_encoder", ERROR,
                                f"{self._joint_name(j)} encoder frozen for {dur:.1f} s at {_fmt_ts(self._frozen_start[j] / self.fps)}",
                                episode=self.episode_index, frames=(int(self._frozen_start[j]), idx),
                                joint=self._joint_name(j), value=dur,
                            ))
                    else:
                        self._frozen_run[j] = 0

        # Gripper direction check (command vs measured correlation & polarity)
        if a is not None and len(a) == dim:
            grip_idxs = [j for j in range(dim) if self._is_gripper_idx(j)]
            if grip_idxs:
                gj = grip_idxs[0]
                self._grip_state.append(float(s[gj]))
                self._grip_action.append(float(a[gj]))
                if len(self._grip_state) >= 45 and len(self._grip_state) % 15 == 0:
                    gx = np.asarray(self._grip_state, dtype=np.float64)
                    gu = np.asarray(self._grip_action, dtype=np.float64)
                    if np.std(gx) > 1e-4 and np.std(gu) > 1e-4:
                        r = float(np.corrcoef(gx, gu)[0, 1])
                        if r < -0.5 and not self._grip_flip_emitted:
                            self._grip_flip_emitted = True
                            out.append(Finding(
                                "sign", "sign.inverted", ERROR,
                                f"{self._joint_name(gj)} command and measured move opposite ways (r={r:.2f})",
                                episode=self.episode_index, frames=(0, idx),
                                joint=self._joint_name(gj), value=r,
                            ))
                        elif (
                            self.expected_gripper_higher_open is not None
                            and r > 0.3
                            and not self._grip_pol_emitted
                        ):
                            span = float(np.percentile(gx, 98) - np.percentile(gx, 2))
                            if span > 1e-4:
                                still = np.abs(np.gradient(gx)) < 0.01 * span
                                err = (gu - gx) / span
                                m = still & (np.abs(err) > 0.05)
                                if m.sum() >= 8:
                                    e = err[m]
                                    d = 1 if np.median(e) > 0 else -1
                                    agree = float(np.mean(np.sign(e) == d))
                                    higher_open = d < 0
                                    if agree >= 0.8 and higher_open != self.expected_gripper_higher_open:
                                        self._grip_pol_emitted = True
                                        out.append(Finding(
                                            "gripper", "gripper.polarity_flip", ERROR,
                                            f"{self._joint_name(gj)} open/close polarity flipped vs shift convention",
                                            episode=self.episode_index, frames=(0, idx),
                                            joint=self._joint_name(gj), value=float(d),
                                        ))

        self._prev2_state = self._prev_state
        self._prev_state = s.copy()
        return out

    def _check_camera(
        self, idx: int, rel_t: float, abs_t: float, cam_key: str, img: np.ndarray
    ) -> list[Finding]:
        out: list[Finding] = []
        cs = self._cams.setdefault(cam_key, _CamState())
        short = cam_key.split(".")[-1]

        # FPS drop check
        if cs.last_t is not None:
            dt = abs_t - cs.last_t
            period = 1.0 / self.fps
            if dt > self.th.video_gap_periods * period:
                lost = max(1, int(round(dt / period)) - 1)
                cs.fps_drops += lost
                if cs.fps_drops >= 3 and not cs.fps_drop_emitted:
                    cs.fps_drop_emitted = True
                    eff_fps = 1.0 / max(dt, 1e-6)
                    out.append(Finding(
                        "video", "video.dropped_frames", ERROR,
                        f"{short} cam FPS drop (~{cs.fps_drops} frames dropped, {eff_fps:.1f} fps, gap {dt*1000:.0f} ms) at {_fmt_ts(rel_t)}",
                        episode=self.episode_index, frames=(max(0, idx - 1), idx),
                        camera=cam_key, value=float(cs.fps_drops),
                    ))
        cs.last_t = abs_t

        # Downsample to 80x60 gray (matches video_decode.py)
        arr = np.asarray(img)
        gray = (cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY) if arr.shape[2] == 3 else arr[:, :, 0]) if arr.ndim == 3 else arr
        small = cv2.resize(gray, (80, 60), interpolation=cv2.INTER_AREA)

        lstd = float(small.std())
        luma = float(small.mean())
        if lstd < self.th.uniform_std:
            cs.black_count += 1
            # a camera may need a moment at the start of a take
            if cs.black_count >= (2 if cs.awake else max(2, self.fps)) and not cs.black_emitted:
                cs.black_emitted = True
                kind = "black" if luma < self.th.black_luma else "blank"
                out.append(Finding(
                    "video", "video.black", ERROR,
                    f"{short} cam {kind} frame at {_fmt_ts(rel_t)}",
                    episode=self.episode_index, frames=(idx, idx), camera=cam_key, value=luma,
                ))
        else:
            cs.black_count, cs.awake = 0, True

        if cs.last_gray is not None:
            diff = float(np.abs(small.astype(np.float32) - cs.last_gray.astype(np.float32)).mean())
            is_moving = self._prev_state is None or self._last_motion >= self.th.moving
            if diff <= max(self.th.frozen_diff, 0.05) and is_moving:
                if cs.frozen_start is None:
                    cs.frozen_start = max(0, idx - 1)
                    cs.frozen_start_t = rel_t
                cs.frozen_count += 1
                dur = cs.frozen_count / self.fps
                if (
                    cs.frozen_count >= self.th.frozen_min_frames
                    and dur >= self.th.frozen_min_s
                    and not cs.frozen_emitted
                ):
                    cs.frozen_emitted = True
                    out.append(Finding(
                        "video", "video.frozen", ERROR,
                        f"{short} cam froze {dur:.1f} s at {_fmt_ts(cs.frozen_start_t)}",
                        episode=self.episode_index, frames=(cs.frozen_start, idx),
                        camera=cam_key, value=dur,
                    ))
            else:
                cs.frozen_start = None
                cs.frozen_count = 0
                cs.frozen_emitted = False

        cs.last_gray = small
        return out
