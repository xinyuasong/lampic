"""Default thresholds. Every one can be overridden from the CLI with --set name=value."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields


@dataclass
class Thresholds:
    # robot motion is measured per frame as mean(|joint change| / that joint's p95 change)
    moving: float = 0.3              # motion above this = robot is moving
    scene_flow_min: float = 1.0      # px/frame of local optical flow that counts as "something moved"
    scene_noise_mult: float = 8.0    # ... and this many times the camera's typical still-arm level (p75)
    scene_min_s: float = 0.3         # total time something must move while the arm is still
    idle_deadband: float = 0.05      # motion below this (smoothed over 0.2 s) = idle
    idle_tail_s: float = 2.0         # leading/trailing idle stretch worth a warning
    idle_tail_frac: float = 0.25     # ... or this fraction of the episode (if >= 0.5 s)
    # video
    uniform_std: float = 2.0         # gray-level std below this = black/blank frame
    black_luma: float = 16.0
    frozen_diff: float = 0.05        # mean abs pixel change (0-255, 80x60 gray) at or below = repeated frame
    frozen_min_frames: int = 3
    frozen_min_s: float = 0.15
    frozen_still_s: float = 1.0      # robot still: a fixed view can sit unchanged briefly, so a freeze needs this long
    video_gap_periods: float = 1.5   # timestamp gap > this many frame periods = dropped frames
    # camera-to-joint lag
    lag_window_s: float = 0.5        # search +/- this many seconds
    gripper_overload_gap: float = 0.3  # command past a stalled gripper, share of its range (0.15-0.25 is an ordinary teleop grasp)
    gripper_overload_s: float = 3.0     # ... held this long in one stretch
    lag_min_episode_s: float = 4.0   # shorter episodes are not judged for single-episode desync
    command_lag_s: float = 0.15      # an episode's command-to-motion delay this far from the dataset's = late commands
    command_lag_frames: int = 3       # ...and at least this many frames
    lag_min_corr: float = 0.35       # below this the lag estimate is not trusted
    lag_warn_ms: float = 50.0        # deviation from the dataset's typical lag
    lag_error_ms: float = 100.0
    lag_abs_warn_ms: float = 100.0   # dataset-wide median lag worth a warning
    lag_desync_min_corr: float = 0.5 # a single-episode desync (even a warning) needs this motion match;
                                     # 0.39-0.48 matches on plain walls and bowls gave false alarms
    lag_error_min_corr: float = 0.5  # an error needs at least this motion match
    lag_max_spread_ms: float = 40.0  # cameras whose per-episode estimates scatter more are not judged


def apply_overrides(th: Thresholds, items: list[str]) -> Thresholds:
    names = {f.name: f.type for f in fields(th)}
    for it in items:
        k, _, text = it.partition("=")
        k = k.strip().replace("-", "_")
        if k not in names:
            raise ValueError(f"unknown threshold {k!r}; known: {', '.join(sorted(names))}")
        try:
            v = float(text)
            if not math.isfinite(v):
                raise ValueError
        except ValueError:
            raise ValueError(f"--set {it}: {text!r} is not a number") from None
        setattr(th, k, type(getattr(th, k))(v))
    return th
