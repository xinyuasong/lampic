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


def same_joints(state_names, action_names) -> bool:
    """Do both sides name the same joints in the same order? 'gripper' and 'gripper_cmd' are one joint."""
    s, a = ([_ROLE.sub("", _strip(x)) for x in names] for names in (state_names, action_names))
    return all(s) and s == a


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
    if len(set(s) & set(a)) >= len(a) / 2:
        return True
    # 'elbow.pos' and 'elbow.cmd' (or 'elbow_goal') in the same order: the reading and the command of one joint
    return same_joints(state_names, action_names)


_ROLE = re.compile(r"([._\s-](pos|position|state|meas|measured|actual|cmd|command|commanded|goal|target|des|desired|ref))+$")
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


def _reached_later(ds, within_s: float = 0.6, close: float = 0.25) -> bool:
    """Do the readings arrive where the command pointed, up to WITHIN_S later? A target position that a slow arm
    follows also fits the change of the reading better than the reading itself, like a speed, but it has the size
    of the reading and leaves almost nothing over (under CLOSE of the joint's spread) at the right delay."""
    left = []
    for e in ds.episodes[:: max(1, len(ds.episodes) // 50)]:
        S, A = e.state, e.action
        if S is None or A is None or S.shape[1] != A.shape[1] or e.length < 30:
            continue
        spread = np.nanstd(S, axis=0)
        ok = spread > 1e-9
        delays = range(0, min(int(within_s * e.fps) + 1, e.length // 3))
        off = np.min([np.nanstd(S[k:] - A[:len(A) - k], axis=0) for k in delays], axis=0)
        left += (off[ok] / spread[ok]).tolist()
    return bool(left) and float(np.median(left)) < close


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
    out = bool(vel) and float(np.median(vel)) > 0.5 and float(np.median(vel)) > float(np.median(pos)) + 0.2 \
        and not _reached_later(ds)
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


_SIDE = re.compile(r"(?:^|[^a-z])(left|right)(?:[^a-z]|$)|^(l|r)_", re.I)


def side_of(name: str) -> str | None:
    """'left' or 'right' when the name says so (left_x, observation.right_arm, l_wrist), else None."""
    m = _SIDE.search(name)
    if not m:
        return None
    s = (m.group(1) or m.group(2)).lower()
    return "left" if s.startswith("l") else "right"


_FOUND_FLAG = re.compile(r"(?:^|[._\[])(?:is_?)?(valid|visible|detected|tracked|present|found)(?:$|[._\]])", re.I)
# only tracking of people: a hand out of view is normal there. A robot arm whose own "valid" column drops
# has lost its encoder, and that must stay a fault.
_PERSON = re.compile(r"hand|finger|palm|body|skeleton|keypoint|human|person", re.I)


def marked_missing(ds, feat: str) -> tuple[dict[int, np.ndarray], list[tuple[str, str, float]]]:
    """Zeros in FEAT that the dataset itself marks as "not found" (hand tracking writes zeros for a hand
    that is out of view, next to a 0/1 column such as 'observation.hands.valid').

    Returns ({episode: (T, D) bool mask of such zeros}, [(side or 'all', flag column, share of frames)]).
    The flag may also be a confidence between 0 and 1, where 0 means "not found".
    A flag counts only when it lines up with the zeros over the whole dataset: at least 90% of the flagged
    frames are zeros for that side, and it explains at least half of that side's zeros. The flag may be
    read at the same frame or one later (an action that is the next frame's pose). Zeros the flag does
    not explain stay out of the mask, so a real dropout is still reported."""
    cache = getattr(ds, "_marked_missing", None)
    if cache is None:
        cache = {}
        with contextlib.suppress(AttributeError):
            ds._marked_missing = cache
    if feat in cache:
        return cache[feat]
    masks: dict[int, np.ndarray] = {}
    how: list[tuple[str, str, float]] = []
    cache[feat] = (masks, how)
    eps = [e for e in ds.episodes if e.signals.get(feat) is not None and e.signals[feat].ndim == 2 and len(e.signals[feat])]
    names = next((e.names.get(feat) for e in eps if e.names.get(feat)), None)
    if not names:
        return cache[feat]
    D = len(names)
    eps = [e for e in eps if e.signals[feat].shape[1] == D]
    groups: dict[str, list[int]] = {}
    for j, n in enumerate(names):
        sd = side_of(str(n))
        if sd:
            groups.setdefault(sd, []).append(j)
    groups["all"] = list(range(D))
    groups = {g: c for g, c in groups.items() if len(c) >= 3}   # one or two zeros can be a real reading
    zero = {g: [np.all(e.signals[feat][:, c] == 0, axis=1) for e in eps] for g, c in groups.items()}
    groups = {g: c for g, c in groups.items() if any(z.any() for z in zero[g])}
    if not groups:
        return cache[feat]

    # columns from 0 to 1 named like a "found" flag, by the side they speak for
    flags: list[tuple[str, str, int]] = []
    for key in sorted({k for e in eps for k in e.signals}):
        cn = next((e.names.get(key) for e in eps if e.names.get(key)), None) or []
        whole = bool(_FOUND_FLAG.search(key))
        for c, n in enumerate(cn):
            if not (whole or _FOUND_FLAG.search(str(n))) or not _PERSON.search(f"{key} {n}"):
                continue
            cols = [e.signals[key][:, c] for e in eps
                    if key in e.signals and e.signals[key].ndim == 2 and e.signals[key].shape[1] > c]
            if len(cols) == len(eps) and all(((x >= 0) & (x <= 1)).all() for x in cols):
                flags.append((side_of(str(n)) or side_of(key) or "all", key, c))

    for g, cols in groups.items():
        best = None
        for sd, key, c in flags:
            if sd != g:
                continue
            for shift in (0, 1):
                gone, both, nz, ng = [], 0, 0, 0
                for e, z in zip(eps, zero[g], strict=True):
                    x = e.signals[key][:, c] == 0
                    if len(x) != len(z):
                        break
                    if shift:
                        x = np.append(x[1:], x[-1])   # the last action has no next frame: it repeats
                    gone.append(x)
                    both += int((x & z).sum())
                    nz += int(z.sum())
                    ng += int(x.sum())
                if len(gone) == len(eps) and both and both >= 0.9 * ng and both >= 0.5 * nz:
                    score = both / nz + both / ng
                    if best is None or score > best[0]:
                        best = (score, key, gone, both)
        if best is None:
            continue
        _, key, gone, both = best
        for e, z, x in zip(eps, zero[g], gone, strict=True):
            hit = z & x
            if hit.any():
                m = masks.setdefault(e.index, np.zeros((len(z), D), dtype=bool))
                m[np.ix_(hit, cols)] = True
        how.append((g, key, both / sum(len(z) for z in zero[g])))
    return cache[feat]


def explained_rows(X: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    """Frames where everything that is ever non-zero in X is a marked-missing zero."""
    if mask is None:
        return np.zeros(len(X), dtype=bool)
    live = np.any(X != 0, axis=0) | mask.any(axis=0)
    return mask.any(axis=1) & np.all(mask[:, live], axis=1)
