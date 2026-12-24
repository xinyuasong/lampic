"""Train/validation split risks that come from how episodes were recorded.

  split.tail_shift       warn  the last 20% of episodes look unlike the first 80% (recorded in blocks:
                               a new object position, scene or operator at the end). A tail split such as
                               `lerobot-train --dataset.eval_split` then validates on conditions the model
                               never trained on.
  split.session_blocks   warn  most episodes look most like their neighbours in recording order, so a random
                               episode split puts near-copies in train and validation and the validation loss
                               overstates how well the policy generalises.

Each episode is described by what its fixed cameras saw on average (a 16x12 colour thumbnail) and
by where the robot ended. Dataset-level only; it never quarantines an episode.
"""

from __future__ import annotations

import numpy as np

from ..context import Context
from ..schema import WARN, Dataset, Finding, VideoFeatures

MIN_EPISODES = 12
TAIL = 0.2


def _features(ds: Dataset, ctx: Context, videos: dict[int, list[VideoFeatures]] | None,
              roles: dict[str, str] | None, extra: dict | None = None) -> tuple[list[int], np.ndarray] | None:
    eps = sorted(ds.episodes, key=lambda e: e.index)
    cams = sorted({vf.camera for vfs in (videos or {}).values() for vf in vfs
                   if vf.mean_img is not None and (roles or {}).get(vf.camera) != "mounted"})
    sc = ctx.scales.get("observation.state", [])
    rows, ids = [], []
    for e in eps:
        parts = []
        imgs = {vf.camera: vf.mean_img for vf in (videos or {}).get(e.index, []) if vf.mean_img is not None}
        imgs.update((extra or {}).get(e.index, {}))
        if cams:
            if not all(c in imgs for c in cams):
                continue
            parts += [imgs[c].reshape(-1).astype(np.float64) for c in cams]
        if e.state is not None and len(e.state) and sc and e.state.shape[1] == len(sc):
            w = np.array([max(s.hi - s.lo, 1e-9) for s in sc])
            end = np.nan_to_num(e.state[-1] / w)
            # weigh the end pose like one camera, so neither swamps the other
            reps = max(1, int(round(parts[0].size / max(len(end), 1)))) if cams else 1
            parts.append(np.repeat(end, reps))
        if not parts:
            continue
        rows.append(np.concatenate(parts))
        ids.append(e.index)
    # an episode without joint readings can't be compared with one that has them
    sizes = [len(r) for r in rows]
    usual = max(sorted(set(sizes), reverse=True), key=sizes.count, default=0)
    rows, ids = [r for r in rows if len(r) == usual], [i for i, r in zip(ids, rows, strict=True) if len(r) == usual]
    if len(rows) < MIN_EPISODES:
        return None
    X = np.stack(rows)
    sd = X.std(0)
    X = (X - X.mean(0)) / np.where(sd > 1e-9, sd, 1.0)
    return ids, X


def _nearest(X: np.ndarray, rows: slice, among: slice, block: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """For every episode in ROWS its nearest other episode in AMONG: (distance, position). Worked out a block of
    rows at a time: a table of every pair would take 110 GB for 100,000 episodes."""
    X = X.astype(np.float32)
    B = X[among]
    b2 = (B * B).sum(1)
    dist, pos = [], []
    for start in range(rows.start, rows.stop, block):
        A = X[start:min(start + block, rows.stop)]
        d2 = (A * A).sum(1)[:, None] + b2[None] - 2.0 * (A @ B.T)
        own = np.arange(start, start + len(A)) - among.start
        same = (own >= 0) & (own < len(B))
        d2[np.nonzero(same)[0], own[same]] = np.inf
        near = d2.argmin(1)
        pos.append(near + among.start)
        dist.append(np.sqrt(np.maximum(d2[np.arange(len(A)), near], 0.0)))
    return np.concatenate(dist).astype(np.float64), np.concatenate(pos)


def check_split(ds: Dataset, ctx: Context, videos: dict[int, list[VideoFeatures]] | None = None,
                roles: dict[str, str] | None = None, mean_imgs: dict | None = None) -> list[Finding]:
    out: list[Finding] = []
    if not ctx.all_loaded:
        return out
    f = _features(ds, ctx, videos, roles, mean_imgs)
    if f is None:
        return out
    ids, X = f
    n = len(ids)
    # 1. tail split: is the last 20% like anything in the first 80%?
    k = max(2, int(round(TAIL * n)))
    head, tail = slice(0, n - k), slice(n - k, n)
    head_nn = _nearest(X, head, head)[0]
    tail_nn = _nearest(X, tail, head)[0]
    ref = float(np.median(head_nn))
    ratio = float(np.median(tail_nn)) / ref if ref > 0 else 0.0
    if ratio >= 1.8:
        far = int((tail_nn > 2 * ref).sum())
        out.append(Finding("split", "split.tail_shift", WARN,
                           f"the last {k} episodes (from ep {ids[n - k]}) look unlike the first {n - k}: their closest "
                           f"earlier episode is {ratio:.1f}x further away than usual ({far} of {k} more than 2x). The "
                           f"data was likely recorded in blocks. A tail validation split (lerobot-train "
                           f"--dataset.eval_split) would hold out conditions the model never trains on; shuffle "
                           f"episodes or choose the validation set by hand", value=ratio))

    # 2. session blocks: is each episode's nearest neighbour usually right next to it?
    nn = _nearest(X, slice(0, n), slice(0, n))[1]
    pos = np.array(ids)
    adj = float(np.mean(np.abs(pos[nn] - pos) <= 2))
    chance = min(1.0, 4.0 / max(n - 1, 1))
    if adj >= 0.6 and adj >= 4 * chance:
        out.append(Finding("split", "split.session_blocks", WARN,
                           f"{100 * adj:.0f}% of episodes look most like an episode recorded right before or after "
                           f"them (chance would be about {100 * chance:.0f}%): they come in near-identical blocks. A "
                           f"random episode split puts near-copies in train and validation, so validation loss "
                           f"overstates generalisation; split by recording block instead", value=adj))
    return out
