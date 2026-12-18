"""Dataset-wide reference scales, so per-episode checks judge each joint against its own norm."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from .schema import Dataset, Episode

GRIPPER = re.compile(r"(gripper|grip|claw|finger|hand)", re.I)
# readings that are not a position: they flicker with sensor noise and jump when a move starts, so
# they say nothing about *whether* the arm moves (torque, velocity, motor current, temperature, force)
RATE_LIKE = re.compile(r"(torq|effort|current|load|vel|speed|temp|force|wrench|accel)", re.I)


@dataclass
class JointScale:
    dabs_p95: float     # 95th percentile of |frame-to-frame change|
    dabs_p99: float
    dabs_med: float     # median of nonzero |change|
    lo: float           # 1st percentile value
    hi: float           # 99th percentile value
    lo_nz: float = 0.0  # same, ignoring exact 0.0 readings (so dropouts don't hide themselves)
    hi_nz: float = 0.0
    moving_share: float = 1.0   # share of frames where the value changes at all
    dabs_p95_nz: float = 0.0    # 95th percentile of the changes that are not zero

    @property
    def step(self) -> float:
        """A typical brisk step of this joint. Over all frames when it changes in most of them; when it
        stands still most of the time (a robot that waits between moves), over the frames where it
        changes, so long pauses do not shrink "a normal step" to nothing."""
        if self.moving_share < 0.5 and self.dabs_p95_nz > 0:
            return max(self.dabs_p95, self.dabs_p95_nz)
        return self.dabs_p95

    @property
    def range(self) -> float:
        return max(self.hi - self.lo, 1e-9)


@dataclass
class Context:
    fps: float
    scales: dict[str, list[JointScale]] = field(default_factory=dict)  # feature -> per joint
    motion: dict[int, np.ndarray] = field(default_factory=dict)        # episode -> per-frame motion
    motion_peak: dict[int, np.ndarray] = field(default_factory=dict)   # episode -> busiest joint's motion
    all_loaded: bool = True


def _scale(cols: list[np.ndarray]) -> JointScale:
    vals = np.concatenate([c[np.isfinite(c)] for c in cols]) if cols else np.zeros(1)
    ds = [np.abs(np.diff(c)) for c in cols if len(c) > 1]
    d = np.concatenate(ds) if ds else np.zeros(1)
    d = d[np.isfinite(d)]
    if not len(d):
        d = np.zeros(1)
    if not len(vals):
        vals = np.zeros(1)
    nz = d[d > 0]
    vnz = vals[vals != 0.0]
    if not len(vnz):
        vnz = np.zeros(1)
    # nonzero range: median over episodes, so one episode logged on another scale cannot drag it to 0
    per = [c[np.isfinite(c) & (c != 0.0)] for c in cols]
    per = [p for p in per if len(p) >= 10]
    lo_nz = float(np.median([np.percentile(p, 1) for p in per])) if per else float(np.percentile(vnz, 1))
    hi_nz = float(np.median([np.percentile(p, 99) for p in per])) if per else float(np.percentile(vnz, 99))
    return JointScale(
        moving_share=float(len(nz) / len(d)) if len(d) else 1.0,
        dabs_p95_nz=float(np.percentile(nz, 95)) if len(nz) else 0.0,
        lo_nz=lo_nz,
        hi_nz=hi_nz,
        dabs_p95=float(np.percentile(d, 95)) if len(d) else 0.0,
        dabs_p99=float(np.percentile(d, 99)) if len(d) else 0.0,
        dabs_med=float(np.median(nz)) if len(nz) else 0.0,
        lo=float(np.percentile(vals, 1)),
        hi=float(np.percentile(vals, 99)),
    )


def is_gripper(name: str) -> bool:
    return bool(GRIPPER.search(name))


def position_columns(names: list[str] | None, width: int) -> np.ndarray:
    """Columns that are positions, not torque/velocity/current readings. All of them when the names
    don't say, or when every column looks rate-like."""
    keep = np.ones(width, dtype=bool)
    if names and len(names) >= width:
        keep = np.array([not RATE_LIKE.search(str(n)) for n in names[:width]], dtype=bool)
        if not keep.any():
            keep[:] = True
    return keep


def motion_signal(ep: Episode, ctx: Context, peak: bool = False) -> np.ndarray:
    """Per-frame robot motion: mean over position joints of |change| / that joint's typical step.

    ~1.0 means "moving briskly", ~0 means still. Uses the measured state when available.
    peak=True takes the busiest joint instead of the mean, so one joint moving on its own (a small
    pan of the base) still counts as the arm moving.
    """
    feat = "observation.state" if ep.state is not None else "action"
    x = ep.signals.get(feat)
    if x is None or len(x) < 2:
        return np.zeros(ep.length)
    sc = ctx.scales.get(feat, [])
    d = np.abs(np.diff(x, axis=0))
    norm = np.array([max(s.step, 1e-9) for s in sc])[: x.shape[1]] if sc else np.ones(x.shape[1])
    if len(norm) < x.shape[1]:
        norm = np.concatenate([norm, np.ones(x.shape[1] - len(norm))])
    m = np.nan_to_num(d / norm, nan=0.0, posinf=0.0)
    keep = position_columns(ep.names.get(feat), x.shape[1])
    m = np.minimum(m[:, keep], 10.0)
    m = m.max(axis=1) if peak and m.shape[1] else m.mean(axis=1)
    return np.concatenate([[0.0], m])


def build_context(ds: Dataset) -> Context:
    ctx = Context(fps=ds.fps)
    feats = set()
    for ep in ds.episodes:
        feats.update(ep.signals)
    for f in feats:
        mats = [ep.signals[f] for ep in ds.episodes if f in ep.signals and len(ep.signals[f])]
        if not mats:
            continue
        D = max(m.shape[1] for m in mats)
        ctx.scales[f] = [_scale([m[:, j] for m in mats if m.shape[1] > j]) for j in range(D)]
    for ep in ds.episodes:
        ctx.motion[ep.index] = motion_signal(ep, ctx)
        ctx.motion_peak[ep.index] = motion_signal(ep, ctx, peak=True)
    return ctx
