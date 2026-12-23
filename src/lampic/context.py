"""Dataset-wide reference scales, so per-episode checks judge each joint against its own norm."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from .checks._util import explained_rows, marked_missing
from .schema import Dataset, Episode

GRIPPER = re.compile(r"(gripper|grip|claw|finger|hand)", re.I)
# readings that are not a position: they flicker with sensor noise and jump when a move starts, so
# they say nothing about *whether* the arm moves (torque, velocity, motor current, temperature, force)
RATE_LIKE = re.compile(r"(torq|effort|current|load|vel|speed|temp|force|wrench|accel)", re.I)
# commands that drive a mobile base (LeKiwi/Innate Mars 'x.vel'/'theta.vel', 'base_vx', 'cmd_vel.linear_x',
# ALOHA mobile 'linear_vel'/'angular_vel'): when they are non-zero the whole robot moves and so does
# every camera on it, even while the arm joints stand still
BASE_CMD = re.compile(r"(^|[._\s])(x|y|z|theta|yaw|omega)[._]?vel(ocity)?$|^base[._]|[._]base[._]|cmd_vel|"
                      r"(linear|angular)[._]?vel|^(vx|vy|wz)$", re.I)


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
    # episode -> per frame: a joint drifts by a visible amount within +-0.5 s (slow, careful moves that a
    # per-frame step test calls "still") or a mobile-base command is non-zero
    busy: dict[int, np.ndarray] = field(default_factory=dict)
    base: dict[int, np.ndarray] = field(default_factory=dict)           # episode -> base commanded to move
    all_loaded: bool = True
    # feature -> episode -> (T, D) mask of zeros the dataset marks as "not found" (see marked_missing)
    missing: dict[str, dict[int, np.ndarray]] = field(default_factory=dict)

    def mean_seen(self, m: np.ndarray, ep: Episode, feat: str, keep: np.ndarray | None = None) -> np.ndarray:
        """Mean of per-step, per-joint values M over the joints that were seen on both sides of the step
        (all joints, unless the dataset marks some as not found); 0 where none was."""
        gone = self.missing.get(feat, {}).get(ep.index)
        if gone is None:
            return m.mean(axis=1)
        seen = ~(gone[1:] | gone[:-1])
        seen = seen if keep is None else seen[:, keep]
        return np.where(seen, m, 0.0).sum(axis=1) / np.maximum(seen.sum(axis=1), 1)

    def unseen(self, ep: Episode) -> np.ndarray:
        """Frames where the dataset says nothing at all was found, so nothing is known about motion."""
        out = np.ones(ep.length, dtype=bool)
        for feat in ("observation.state", "action"):
            x = ep.signals.get(feat)
            if x is not None:
                out &= explained_rows(x, self.missing.get(feat, {}).get(ep.index))
        return out

    def readings(self, ep: Episode, feat: str) -> np.ndarray | None:
        """The episode's signal with NaN where the dataset says nothing was found."""
        x = ep.signals.get(feat)
        gone = self.missing.get(feat, {}).get(ep.index)
        return x if x is None or gone is None else np.where(gone, np.nan, x)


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
    d = np.abs(np.diff(ctx.readings(ep, feat), axis=0))
    norm = np.array([max(s.step, 1e-9) for s in sc])[: x.shape[1]] if sc else np.ones(x.shape[1])
    if len(norm) < x.shape[1]:
        norm = np.concatenate([norm, np.ones(x.shape[1] - len(norm))])
    m = np.nan_to_num(d / norm, nan=0.0, posinf=0.0)
    keep = position_columns(ep.names.get(feat), x.shape[1])
    m = np.minimum(m[:, keep], 10.0)
    m = m.max(axis=1) if peak and m.shape[1] else ctx.mean_seen(m, ep, feat, keep)
    return np.concatenate([[0.0], m])


def base_columns(names: list[str] | None) -> list[int]:
    """Action columns that command a mobile base (velocities), by name."""
    return [j for j, n in enumerate(names or []) if BASE_CMD.search(str(n))]


def base_moving(ep: Episode, ctx: Context, level: float = 0.05) -> np.ndarray:
    """Per frame: some base-velocity command is away from zero by more than LEVEL of its usual size."""
    a = ep.signals.get("action")
    cols = base_columns(ep.names.get("action")) if a is not None else []
    if not cols:
        return np.zeros(ep.length, dtype=bool)
    sc = ctx.scales.get("action", [])
    out = np.zeros(len(a), dtype=bool)
    for j in cols:
        if j >= a.shape[1]:
            continue
        big = max(abs(sc[j].lo), abs(sc[j].hi)) if j < len(sc) else float(np.nanmax(np.abs(a[:, j])))
        if big <= 1e-9:
            continue
        out |= np.nan_to_num(np.abs(a[:, j])) > level * big
    return out[: ep.length] if len(out) >= ep.length else np.concatenate([out, np.zeros(ep.length - len(out), bool)])


def _window_range(x: np.ndarray, k: int) -> np.ndarray:
    """Per frame: max - min of x over frames i-k..i+k (x: (T, D)); edges padded with the edge value."""
    xp = np.pad(x, ((k, k), (0, 0)), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(xp, 2 * k + 1, axis=0)   # (T, D, 2k+1)
    return win.max(axis=-1) - win.min(axis=-1)


SIDE_PREFIX = re.compile(r"^(left|right)", re.I)


def parked_sides(ds: Dataset, feat: str = "observation.state", ratio: float = 0.1) -> dict[str, list[int]]:
    """Sides of a two-armed robot that stay put over the whole dataset (a bimanual rig run one-handed):
    side -> its columns. A side counts as parked when its joints' median p1..p99 range is under RATIO
    of the other side's."""
    eps = [e for e in ds.episodes if e.signals.get(feat) is not None and len(e.signals[feat]) > 1]
    names = (eps[0].names.get(feat) or []) if eps else []
    if not names:
        return {}
    named = [e.signals[feat] for e in eps if e.signals[feat].shape[1] == len(names)]
    if not named:
        return {}
    X = np.concatenate(named)
    rng = np.nanpercentile(X, 99, axis=0) - np.nanpercentile(X, 1, axis=0)
    cols: dict[str, list[int]] = {}
    for j, n in enumerate(names):
        m = SIDE_PREFIX.match(str(n))
        if m:
            cols.setdefault(m.group(1).lower(), []).append(j)
    if set(cols) != {"left", "right"}:
        return {}
    spread = {k: float(np.median(rng[v])) for k, v in cols.items()}
    return {k: v for k, v in cols.items()
            if spread[k] < ratio * spread["right" if k == "left" else "left"]}


def drifting(ep: Episode, ctx: Context, win_s: float = 0.5, frac: float = 0.02,
             skip: list[int] | None = None) -> np.ndarray:
    """Per frame: some position joint travels more than FRAC of its full range within +-WIN_S. A slow,
    careful move (lifting something heavy, a teleoperator easing the arm in) changes a joint by a
    small fraction of its usual per-frame step, so the step-based motion signal reads it as still;
    the camera still sees the arm move."""
    feat = "observation.state" if ep.state is not None else "action"
    x = ep.signals.get(feat)
    sc = ctx.scales.get(feat, [])
    if x is None or len(x) < 3 or not sc:
        return np.zeros(ep.length, dtype=bool)
    keep = position_columns(ep.names.get(feat), x.shape[1])
    keep &= np.array([j < len(sc) and sc[j].range > 1e-6 for j in range(x.shape[1])])
    for j in skip or []:
        if j < len(keep):
            keep[j] = False   # a parked arm's range is sensor jitter: any wobble would read as a big drift
    if not keep.any():
        return np.zeros(ep.length, dtype=bool)
    rng = np.array([sc[j].range for j in range(x.shape[1]) if keep[j]])
    k = max(1, int(round(win_s * (ep.fps or ctx.fps or 30))))
    w = _window_range(np.nan_to_num(x[:, keep].astype(np.float64)), k) / rng
    out = (w > frac).any(axis=1)
    return out[: ep.length] if len(out) >= ep.length else np.concatenate([out, np.zeros(ep.length - len(out), bool)])


def build_context(ds: Dataset) -> Context:
    ctx = Context(fps=ds.fps)
    feats = set()
    for ep in ds.episodes:
        feats.update(ep.signals)
    for f in feats:
        if f in ("observation.state", "action"):
            ctx.missing[f] = marked_missing(ds, f)[0]
        mats = [ctx.readings(ep, f) for ep in ds.episodes if f in ep.signals and len(ep.signals[f])]
        if not mats:
            continue
        D = max(m.shape[1] for m in mats)
        ctx.scales[f] = [_scale([m[:, j] for m in mats if m.shape[1] > j]) for j in range(D)]
    parked = [j for v in parked_sides(ds).values() for j in v]
    for ep in ds.episodes:
        ctx.motion[ep.index] = motion_signal(ep, ctx)
        ctx.motion_peak[ep.index] = motion_signal(ep, ctx, peak=True)
        ctx.base[ep.index] = base_moving(ep, ctx)
        ctx.busy[ep.index] = drifting(ep, ctx, skip=parked if ep.state is not None else None) | ctx.base[ep.index]
    return ctx
