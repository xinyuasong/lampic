"""Dataset-wide reference scales, so per-episode checks judge each joint against its own norm."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from .schema import Dataset, Episode

GRIPPER = re.compile(r"(gripper|grip|claw|finger|hand)", re.I)


@dataclass
class JointScale:
    dabs_p95: float     # 95th percentile of |frame-to-frame change|
    dabs_p99: float
    dabs_med: float     # median of nonzero |change|
    lo: float           # 1st percentile value
    hi: float           # 99th percentile value
    lo_nz: float = 0.0  # same, ignoring exact 0.0 readings (so dropouts don't hide themselves)
    hi_nz: float = 0.0

    @property
    def range(self) -> float:
        return max(self.hi - self.lo, 1e-9)


@dataclass
class Context:
    fps: float
    scales: dict[str, list[JointScale]] = field(default_factory=dict)  # feature -> per joint
    motion: dict[int, np.ndarray] = field(default_factory=dict)        # episode -> per-frame motion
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


def motion_signal(ep: Episode, ctx: Context) -> np.ndarray:
    """Per-frame robot motion: mean over joints of |change| / that joint's p95 change.

    ~1.0 means "moving briskly", ~0 means still. Uses the measured state when available.
    """
    feat = "observation.state" if ep.state is not None else "action"
    x = ep.signals.get(feat)
    if x is None or len(x) < 2:
        return np.zeros(ep.length)
    sc = ctx.scales.get(feat, [])
    d = np.abs(np.diff(x, axis=0))
    norm = np.array([max(s.dabs_p95, 1e-9) for s in sc]) if sc else np.ones(x.shape[1])
    m = np.nan_to_num(d / norm, nan=0.0, posinf=0.0)
    m = np.minimum(m, 10.0).mean(axis=1)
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
    return ctx
