"""Dataset-wide reference scales, so per-episode checks judge each joint against its own norm."""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field

import numpy as np

from .checks._util import DELTA_NAME, _runs, explained_rows, marked_missing
from .schema import Dataset, Episode

GRIPPER = re.compile(r"(gripper|grip|claw|finger|hand)", re.I)
# readings that are not a position: they flicker with sensor noise and jump when a move starts, so
# they say nothing about *whether* the arm moves (torque, velocity, motor current, temperature, force)
RATE_LIKE = re.compile(r"(torq|effort|current|load|vel|speed|temp|force|wrench|accel)", re.I)
_CURRENT = re.compile(r"current", re.I)
_WORD = re.compile(r"[A-Z]?[a-z]+|[A-Z]+")
_POSITION_WORDS = {"q", "qpos", "pos", "position", "positions", "pose", "poses", "angle", "angles", "xyz", "rpy", "quat"}
_MOTOR_WORDS = {"motor", "axis", "phase"}     # 'q_axis_current' is amperes
# commands that drive a mobile base (LeKiwi/Innate Mars 'x.vel'/'theta.vel', 'base_vx', 'cmd_vel.linear_x',
# ALOHA mobile 'linear_vel'/'angular_vel'): when they are non-zero the whole robot moves and so does
# every camera on it, even while the arm joints stand still
BASE_CMD = re.compile(r"(^|[._\s])(x|y|z|theta|yaw|omega)[._]?vel(ocity)?$|^base[._]|[._]base[._]|cmd_vel|"
                      r"(linear|angular)[._]?vel|^(vx|vy|wz)$", re.I)
# the parts of a ROS Twist. An arm can be driven by one too, so see base_columns
_TWIST = re.compile(r"^(linear|angular)[._]?([xyz])$", re.I)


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


def is_rate(name: str) -> bool:
    """A torque, velocity or motor-current reading, by name. "current" next to a position word means the
    present position ('robot_q_current', 'current_pose'), not amperes ('motor_current', 'current.q_0')."""
    for part in re.split(r"[./\s]", name):
        words = {w.lower() for w in _WORD.findall(part)}
        if words & _POSITION_WORDS and not words & _MOTOR_WORDS:
            part = _CURRENT.sub("", part)
        if RATE_LIKE.search(part) or "tau" in words:
            return True
    return False


def no_place(name: str) -> bool:
    """A command that is a speed, a step or a force by its name: it can't be compared with where the joint is."""
    # the "vel" in these is no velocity, wrist_twist.pos is where a wrist is, and delta_robot/j1 a kind of robot
    name = re.sub(r"swivel|travel|level|delta_?robot|twist(?=\w*[._\s-]q?pos(?:ition)?$)", "", name, flags=re.I)
    return is_rate(name) or bool(DELTA_NAME.search(name))


def position_columns(names: list[str] | None, width: int) -> np.ndarray:
    """Columns that are positions, not torque/velocity/current readings. All of them when the names
    don't say, or when every column looks rate-like."""
    keep = np.ones(width, dtype=bool)
    if names and len(names) >= width:
        keep = np.array([not is_rate(str(n)) for n in names[:width]], dtype=bool)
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


def travelling(ds: Dataset, ctx: Context, feat: str, min_steps: float = 5.0) -> np.ndarray:
    """Columns that go somewhere: in at least one episode they cover MIN_STEPS of their own typical steps, and more
    than a trace of what the robot's other joints cover. A joint that never does (a locked head, an unused arm) only
    shows sensor noise, and its "typical step" is that noise, so a locked waist that sags by a few ticks covers many."""
    sc = ctx.scales.get(feat, [])
    far = np.zeros(len(sc))
    for ep in ds.episodes:
        x = ctx.readings(ep, feat)
        if x is None or len(x) < 2:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)     # a column with no reading at all
            lo, hi = np.nanpercentile(x, [1, 99], axis=0)
        w = min(len(far), x.shape[1])
        far[:w] = np.maximum(far[:w], np.nan_to_num((hi - lo)[:w], nan=0.0, posinf=0.0))
    goes = far >= min_steps * np.array([max(s.step, 1e-9) for s in sc])
    return goes & (far > 0.003 * np.median(far[goes])) if goes.any() else goes


def lone_motion(ep: Episode, ctx: Context, travels: dict[str, np.ndarray], deadband: float = 0.05,
                win_s: float = 0.2, min_s: float = 0.3) -> np.ndarray:
    """Per frame: at least one joint, measured or commanded, moves at 6 x DEADBAND (0.3) of its typical step
    or faster, one way, for MIN_S or longer. TRAVELS: feature -> its travelling() columns.

    The motion signal is a mean over all joints, so the more joints a robot has, the less one of them
    counts: a lift that moves on its own is 1/6 on a small arm and 1/21 on a two-armed robot, which is under
    the idle deadband (0.05). Six times the deadband is what it asks of one joint out of six, so the answer
    for arms of up to six joints does not change. The move is net travel over WIN_S, so a reading that
    flickers in place does not count, and a twitch or a glitch is over before MIN_S."""
    k = max(1, int(round(win_s * ep.fps)))
    ahead = (k - 1) // 2
    out = np.zeros(ep.length, dtype=bool)
    for feat, ok in travels.items():
        x = ctx.readings(ep, feat)
        if x is None or len(x) < 2 or len(x) != ep.length:
            continue
        w = min(len(ok), x.shape[1])
        cols = np.nonzero(ok[:w] & position_columns(ep.names.get(feat), x.shape[1])[:w])[0]
        if not len(cols):
            continue
        step = np.array([max(ctx.scales[feat][j].step, 1e-9) for j in cols])
        i = np.arange(len(x)) + ahead
        gone = x[np.clip(i, 0, len(x) - 1)][:, cols] - x[np.clip(i - k, 0, len(x) - 1)][:, cols]
        gone = np.nan_to_num(gone, nan=0.0, posinf=0.0, neginf=0.0) / step
        for way in (gone >= 6 * deadband * k, gone <= -6 * deadband * k):
            for j in np.nonzero(way.any(axis=0))[0]:
                for a, b in _runs(way[:, j]):
                    if b - a + 1 >= min_s * ep.fps:
                        out[a:b + 1] = True
    return out


def base_columns(names: list[str] | None) -> list[int]:
    """Action columns that command a mobile base (velocities), by name. A plain 'linear_x' or 'angular_z' is
    one as long as the command stays on the floor: with a 'linear_z', 'angular_x' or 'angular_y' beside it,
    it moves an arm's tool as well as it could a base."""
    names = [str(n) for n in names or []]
    twist = {j: (m.group(1) + m.group(2)).lower() for j, n in enumerate(names) if (m := _TWIST.search(n))}
    if not set(twist.values()) <= {"linearx", "lineary", "angularz"}:
        twist = {}
    return [j for j, n in enumerate(names) if j in twist or BASE_CMD.search(n)]


def base_moving(ep: Episode, ctx: Context, level: float = 0.05, cols: list[int] | None = None) -> np.ndarray:
    """Per frame: some base-velocity command is away from zero by more than LEVEL of its usual size. COLS: only these."""
    a = ep.signals.get("action")
    cols = (base_columns(ep.names.get("action")) if cols is None else cols) if a is not None else []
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
    if "observation.state" in ctx.scales:     # a joint this dataset never uses only flickers, by all of its range
        # by 2.5 steps: a wrist that shakes 3 times a second covers its whole range in 3, flickering in under 2
        parked += np.nonzero(~travelling(ds, ctx, "observation.state", min_steps=2.5))[0].tolist()
    for ep in ds.episodes:
        ctx.motion[ep.index] = motion_signal(ep, ctx)
        ctx.motion_peak[ep.index] = motion_signal(ep, ctx, peak=True)
        ctx.base[ep.index] = base_moving(ep, ctx)
        ctx.busy[ep.index] = drifting(ep, ctx, skip=parked if ep.state is not None else None) | ctx.base[ep.index]
    return ctx
