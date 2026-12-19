"""Small helpers shared by the checks."""

from __future__ import annotations

import contextlib
import re

import numpy as np


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Inclusive (start, end) index pairs of True runs."""
    if not len(mask):
        return []
    m = np.concatenate([[False], mask.astype(bool), [False]])
    d = np.diff(m.astype(np.int8))
    starts = np.nonzero(d == 1)[0]
    ends = np.nonzero(d == -1)[0] - 1
    return list(zip(starts.tolist(), ends.tolist(), strict=False))


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5:
        return float("nan")
    a, b = a[ok], b[ok]
    sa, sb = a.std(), b.std()
    if sa < 1e-12 or sb < 1e-12:
        return float("nan")
    return float(((a - a.mean()) * (b - b.mean())).mean() / (sa * sb))


def _strip(name: str) -> str:
    m = re.match(r"^[\w./]+\[(\d+)\]$", name)
    if m:  # generic names: action[3] and observation.state[3] (or qpos[3]) are the same channel
        return f"[{m.group(1)}]"
    for p in ("observation.state.", "action.", "main_", "follower_", "leader_"):
        name = name.replace(p, "")
    return name.lower()


def paired_spaces(state_names, action_names) -> bool:
    """Is action[j] meant to drive state[j]? False when both sides carry real names and share
    almost none of them (end-effector deltas vs joint state, as in Bridge/RT-1): then pairing
    channels by position compares unrelated things. Generic names (action[3]) count as paired."""
    s = [_strip(x) for x in state_names]
    a = [_strip(x) for x in action_names]
    generic = lambda xs: all(x.startswith("[") for x in xs)  # noqa: E731
    if s == a or (generic(s) and generic(a)):
        return True
    if generic(s) or generic(a):
        # one side unnamed: paired unless the named side says it is a delta / velocity / end-effector command
        named = action_names if generic(s) else state_names
        return not any(DELTA_NAME.search(x) or "terminate" in x.lower() for x in named)
    return len(set(s) & set(a)) >= len(a) / 2


DELTA_NAME = re.compile(r"(delta|vel|velocity|twist|world_vector|rel_)", re.I)
# orientation channels: quaternion parts flip sign as a whole (q and -q are the same rotation) and
# rotation-matrix / axis-angle parts are coupled by geometry, so jumps and cross-correlations there
# say nothing about broken sensors or swapped cables
ORIENT_NAME = re.compile(r"(quat|orient|rot(ation)?(_|\b|\[)|axis_angle|(^|[._\[])(q[wxyz]|r[0-2][0-2])($|[\]_.])|roll|pitch|yaw|euler)", re.I)


def orientation_channels(X: np.ndarray, names: list[str]) -> set[int]:
    """Channel indexes that hold orientation: by name, or 4 adjacent channels of unit norm (a quaternion)."""
    out = {j for j, n in enumerate(names[: X.shape[1]]) if ORIENT_NAME.search(n)}
    for j in range(X.shape[1] - 3):
        nrm = np.linalg.norm(X[:, j:j + 4], axis=1)
        if len(nrm) and np.nanmedian(np.abs(nrm - 1)) < 0.01 and np.nanmax(np.abs(X[:, j:j + 4])) <= 1.0001:
            out |= set(range(j, j + 4))
    return out


def discrete_channel(x: np.ndarray, max_levels: int = 3) -> bool:
    """A flag or mode channel (e.g. -1/+1): almost all values sit on a few levels."""
    fx = x[np.isfinite(x)]
    if len(fx) < 10:
        return False
    vals, counts = np.unique(np.round(fx, 2), return_counts=True)
    top = np.sort(counts)[::-1][:max_levels].sum()
    return top >= 0.98 * len(fx)


def action_is_delta(ds) -> bool:
    """True when the action is a velocity or step command rather than a target position: across
    the dataset, action[j] follows the change of state[j] much better than state[j] itself.
    (xArm and many sim datasets command end-effector velocity; a zero action then means "hold".)"""
    cached = getattr(ds, "_action_is_delta", None)
    if cached is not None:
        return cached
    names = next((e.names.get("action") for e in ds.episodes if e.names.get("action")), []) or []
    if names and sum(bool(DELTA_NAME.search(n)) for n in names) >= len(names) / 2:
        with contextlib.suppress(AttributeError):
            ds._action_is_delta = True
        return True
    pos, vel = [], []
    for e in ds.episodes:
        S, A = e.state, e.action
        if S is None or A is None or S.shape[1] != A.shape[1] or e.length < 10:
            continue
        dS = np.diff(S, axis=0)
        for j in range(S.shape[1]):
            cp, cv = _corr(A[:, j], S[:, j]), _corr(A[:-1, j], dS[:, j])
            if np.isfinite(cp) and np.isfinite(cv):
                pos.append(cp)
                vel.append(cv)
    out = bool(vel) and float(np.median(vel)) > 0.5 and float(np.median(vel)) > float(np.median(pos)) + 0.2
    with contextlib.suppress(AttributeError):
        ds._action_is_delta = out
    return out


def gripper_like_channels(ds, feat: str = "observation.state") -> set[int]:
    """Unnamed channels that behave like a gripper: span 0..1 (or ~0..100), spend most
    frames near two levels, and snap between them in a frame or two across episodes."""
    cache = getattr(ds, "_gripper_like_channels", None)
    if cache is None:
        cache = {}
        with contextlib.suppress(AttributeError):
            ds._gripper_like_channels = cache
    if feat in cache:
        return set(cache[feat])
    arrays = [e.signals[feat] for e in ds.episodes if feat in e.signals and len(e.signals[feat]) >= 4]
    if not arrays:
        cache[feat] = set()
        return set()
    D = min(a.shape[1] for a in arrays)
    out: set[int] = set()
    for j in range(D):
        cols = [a[:, j] for a in arrays]
        cat = np.concatenate(cols)
        fin = cat[np.isfinite(cat)]
        if len(fin) < 20:
            continue
        lo, hi = float(fin.min()), float(fin.max())
        rng = hi - lo
        is_unit = lo >= -0.05 and hi <= 1.05 and 0.5 <= rng <= 1.1
        is_pct = lo >= -5.0 and hi <= 105.0 and 50.0 <= rng <= 110.0
        if not (is_unit or is_pct):
            continue
        near_lo = float(np.mean(fin <= lo + 0.15 * rng))
        near_hi = float(np.mean(fin >= hi - 0.15 * rng))
        if near_lo < 0.05 or near_hi < 0.05 or (near_lo + near_hi) < 0.80:
            continue
        snap_eps = 0
        for c in cols:
            if len(c) < 3:
                continue
            d1 = np.abs(np.diff(c))
            d2 = np.abs(c[2:] - c[:-2])
            if (np.any(np.isfinite(d1) & (d1 >= 0.20 * rng))
                    or np.any(np.isfinite(d2) & (d2 >= 0.30 * rng))):
                snap_eps += 1
        min_eps = 2 if len(arrays) >= 3 else 1
        if snap_eps >= min_eps:
            out.add(j)
    cache[feat] = out
    return set(out)


def model_input(ds, feat: str) -> bool:
    """Would a trainer feed (and so normalise) this feature? LeRobot's dataset_to_policy_features keeps
    'observation.*' and 'action*' keys only; booleans and text are never normalised. Telemetry such
    as 'debug.*', 'teleop.engaged' or 'quality.replay_verified' is bookkeeping, not a model input."""
    spec = (getattr(ds, "features", None) or {}).get(feat)
    dtype = spec.get("dtype") if isinstance(spec, dict) else None
    if dtype in ("bool", "string", "language", "dict", "struct", "video", "image"):
        return False
    if feat == "action" or feat.startswith(("action.", "observation.")):
        return True
    # formats without an info.json schema name their streams freely: keep the old behaviour there
    return getattr(ds, "fmt", None) != "lerobot"
