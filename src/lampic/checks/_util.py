"""Small helpers shared by the checks."""

from __future__ import annotations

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
    return list(zip(starts.tolist(), ends.tolist()))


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


def action_is_delta(ds) -> bool:
    """True when the action is a velocity or step command rather than a target position: across
    the dataset, action[j] follows the change of state[j] much better than state[j] itself.
    (xArm and many sim datasets command end-effector velocity; a zero action then means "hold".)"""
    cached = getattr(ds, "_action_is_delta", None)
    if cached is not None:
        return cached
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
    try:
        ds._action_is_delta = out
    except AttributeError:
        pass
    return out
