"""Normalisation stats: will q01/q99 (or mean/std) blow a joint up before the model sees it?

Both big VLA stacks normalise every state/action dimension with the 1st and 99th percentile:

  LeRobot  y = 2 (x - q01) / (q99 - q01) - 1, and q99 - q01 == 0 is replaced by 1e-8
           (lerobot src/lerobot/processor/normalize_processor.py, QUANTILES mode)
  OpenPI   y = (x - q01) / (q99 - q01 + 1e-6) * 2 - 1
           (openpi src/openpi/transforms.py _normalize_quantile)

That is fine while a joint moves through its whole range. It breaks on a joint that sits still for
more than 98% of frames and moves now and then (an unused wrist roll, a gripper that rarely opens,
a joint that was only touched in two episodes): q01 == q99, so the rare frames map to +-1e6..1e8.
That overflows FP16 (max 65504) and dominates the loss in bf16/fp32. Nothing crashes, the stats
file looks normal, and training quietly goes wrong. We recompute the quantiles the way training
would, replay both formulas on every frame, and say which joints and episodes blow up.

Codes (family "flat"):
  flat.quantile_blowup   error  normalised values beyond +-100 (FP16 overflow is called out)
                         warn   beyond +-10
  flat.quantile_collapse warn   q99 - q01 under 1% of the joint's full range: rare moves get squashed
  flat.zscore_blowup     warn   mean/std normalisation sends some frames past 50 sigma
  flat.quantiles_too_wide warn  stats.json's q01..q99 is at least twice as wide as the data's: real motion
                                is squeezed into a small part of -1..1
  flat.norm_stats_stale  error  supplied stats (OpenPI norm_stats.json, a LeRobot stats.json, or the
                                normaliser saved in a LeRobot policy checkpoint) do not match this data
"""

from __future__ import annotations

import glob
import json
import os
import struct

import numpy as np

from ..context import Context, parked_sides
from ..schema import ERROR, INFO, WARN, Dataset, Episode, Finding
from .stats import nonfinite_stats

FP16_MAX = 65504.0
FEATS = ("observation.state", "action")
OPENPI_KEYS = {"state": "observation.state", "actions": "action"}


def _lerobot(x, q01, q99):
    d = q99 - q01
    d = np.where(d == 0, 1e-8, d)
    return 2.0 * (x - q01) / d - 1.0


def _openpi(x, q01, q99):
    return (x - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0


def _openpi_quantiles(v: np.ndarray, bins: int = 5000) -> tuple[float, float]:
    """q01/q99 the way OpenPI's compute_norm_stats gets them (openpi/shared/normalize.py RunningStats):
    a 5000-bin histogram over [min, max], each quantile = the left edge of the bin where the running
    count reaches it. On a joint that sits on one value for >98% of frames both land on that bin's edge."""
    lo, hi = float(v.min()), float(v.max())
    edges = np.linspace(lo - 1e-10, hi + 1e-10, bins + 1)
    cs = np.cumsum(np.histogram(v, bins=edges)[0])
    return tuple(float(edges[min(np.searchsorted(cs, q * len(v)), bins)]) for q in (0.01, 0.99))


def _fmt(x: float) -> str:
    return f"{(x + 0.0):.4g}"   # + 0.0 turns -0.0 into 0.0


def _columns(ds: Dataset, feat: str):
    eps = [e for e in ds.episodes if feat in e.signals and len(e.signals[feat])]
    if not eps:
        return [], None
    d = eps[0].signals[feat].shape[1]
    eps = [e for e in eps if e.signals[feat].shape[1] == d]
    return eps, (eps[0].names.get(feat) or [f"{feat}[{j}]" for j in range(d)])


def load_openpi_norm_stats(path: str) -> dict[str, dict[str, np.ndarray]]:
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    raw = raw.get("norm_stats", raw)
    out = {}
    for k, v in raw.items():
        feat = OPENPI_KEYS.get(k, k)
        out[feat] = {s: np.asarray(v[s], dtype=np.float64) for s in ("mean", "std", "q01", "q99") if v.get(s) is not None}
    return out


_STATS = ("mean", "std", "q01", "q99")
_ST_DTYPES = {"F64": "<f8", "F32": "<f4", "F16": "<f2", "I64": "<i8", "I32": "<i4"}


def _read_safetensors(path: str) -> dict[str, np.ndarray]:
    """Minimal safetensors reader (8-byte header length, JSON header, raw little-endian data)."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        head = json.loads(f.read(n))
        base = 8 + n
        out = {}
        for k, v in head.items():
            if k == "__metadata__":
                continue
            a, b = v["data_offsets"]
            f.seek(base + a)
            raw = f.read(b - a)
            if v["dtype"] == "BF16":
                arr = (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view(np.float32)
            elif v["dtype"] in _ST_DTYPES:
                arr = np.frombuffer(raw, _ST_DTYPES[v["dtype"]])
            else:
                continue
            out[k] = arr.astype(np.float64).reshape(v["shape"]) if v["shape"] else arr.astype(np.float64)
    return out


def _from_flat(flat: dict[str, np.ndarray]) -> dict[str, dict[str, np.ndarray]]:
    """'observation.state.mean' (LeRobot processor files) or
    'normalize_inputs.buffer_observation_state.mean' (older LeRobot policy weights)."""
    out: dict[str, dict[str, np.ndarray]] = {}
    for k, v in flat.items():
        feat, _, stat = k.rpartition(".")
        if stat not in _STATS or not feat:
            continue
        if ".buffer_" in feat or feat.startswith("buffer_"):
            feat = feat.split("buffer_", 1)[1]
            feat = {"observation_state": "observation.state"}.get(feat, feat)
        out.setdefault(feat, {})[stat] = v.reshape(-1)
    return out


def load_norm_stats(path: str) -> dict[str, dict[str, np.ndarray]]:
    """Stats a model will normalise with: an OpenPI norm_stats.json, a LeRobot meta/stats.json, a
    LeRobot normaliser .safetensors, or a checkpoint folder holding one of those."""
    if os.path.isdir(path):
        found = (sorted(glob.glob(os.path.join(path, "**", "norm_stats.json"), recursive=True))
                 or sorted(glob.glob(os.path.join(path, "**", "*normalizer_processor.safetensors"), recursive=True))
                 or sorted(glob.glob(os.path.join(path, "**", "model.safetensors"), recursive=True)))
        if not found:
            raise ValueError(f"no norm_stats.json, *normalizer_processor.safetensors or model.safetensors under {path}")
        path = found[0]
    if path.endswith(".safetensors"):
        st = _from_flat(_read_safetensors(path))
        if not st:
            raise ValueError(f"{path} holds no normalisation stats (keys ending in .mean/.std/.q01/.q99)")
        return st
    return load_openpi_norm_stats(path)


def _averaged(eps, feat: str, j: int, q01: float, q99: float, span: float) -> bool:
    """Do stats.json's q01/q99 equal the frame-weighted MEAN of per-episode quantiles? Older LeRobot
    releases merged episode stats that way, which pulls the tails in: a gripper that closes fully in
    8 of 81 episodes gets q01 = -0.16 when 1% of all frames sit at -1."""
    if len(eps) < 3 or span <= 0:
        return False
    lo, hi, n = [], [], []
    for e in eps:
        x = e.signals[feat][:, j]
        x = x[np.isfinite(x)]
        if len(x):
            a, b = np.percentile(x, [1, 99])
            lo.append(a)
            hi.append(b)
            n.append(len(x))
    if not n:
        return False
    w = np.asarray(n, float) / sum(n)
    tol = 0.02 * span
    return abs(float(np.dot(w, lo)) - q01) < tol and abs(float(np.dot(w, hi)) - q99) < tol


# How much wider than the data stats.json's q01..q99 may be. LeRobot merges episodes by keeping the lowest
# q01 and the highest q99 of any single episode, so a little too wide is normal: 7 healthy public sets
# (Dec 2026) had a widest joint of 1.1 to 1.5 times the real range.
TOO_WIDE = 2.0


def _widest(eps, feat: str, j: int, q01: float, q99: float, width: float) -> bool:
    """Do stats.json's q01/q99 equal the lowest q01 and the highest q99 of any single episode? That is
    how LeRobot merges episodes (compute_stats.py aggregate_feature_stats): bounds, not percentiles."""
    lo, hi = [], []
    for e in eps:
        x = np.sort(e.signals[feat][:, j])
        x = x[np.isfinite(x)]
        if len(x):
            # LeRobot reads a histogram: the first sample where the running count reaches q * n
            a, b = (x[max(int(np.ceil(q * len(x) - 1e-9)) - 1, 0)] for q in (0.01, 0.99))
            lo.append(a)
            hi.append(b)
    tol = 0.02 * width
    return len(lo) > 1 and abs(min(lo) - q01) < tol and abs(max(hi) - q99) < tol


def check_take(ep: Episode, norm_stats: dict | None) -> list[Finding]:
    """Joints of one episode that spend most of it far outside the range the supplied stats give them. A single take
    is no sample of a dataset, so check_norm's comparison of the two says little about it. This does. Only readings:
    training code may turn commands into differences before it takes their stats."""
    feat = "observation.state"
    ext, x = (norm_stats or {}).get(feat, {}), ep.signals.get(feat)
    if x is None:
        return []
    out = []
    for j, name in enumerate(ep.names.get(feat, [])):
        def stat(k, j=j):
            return float(ext[k][j]) if k in ext and j < len(ext[k]) else float("nan")

        with np.errstate(all="ignore"):
            if stat("q99") > stat("q01"):
                far, says = np.abs(_lerobot(x[:, j], stat("q01"), stat("q99"))) > 2, \
                    f"q01..q99 = {stat('q01'):.4g}..{stat('q99'):.4g}"
            elif stat("std") > 0:
                far, says = np.abs(x[:, j] - stat("mean")) > 3 * stat("std"), \
                    f"mean {stat('mean'):.4g}, std {stat('std'):.4g}"
            else:
                continue          # no stats for it, or it never moved where they were taken
        if far.mean() > 0.5:
            out.append(Finding("flat", "flat.norm_stats_stale", WARN,
                               f"{feat} '{name}': the supplied stats have {says}, and in this take it stays around "
                               f"{np.nanmedian(x[:, j]):.4g}. A model normalised with them sees it far out of range",
                               episode=ep.index, joint=name, value=float(np.nanmedian(x[:, j]))))
    return out


def check_norm(ds: Dataset, ctx: Context, norm_stats: dict | None = None) -> list[Finding]:
    out: list[Finding] = []
    averaged: list[tuple[str, str, float, float]] = []
    for feat in FEATS:
        eps, names = _columns(ds, feat)
        if not eps:
            continue
        X = np.concatenate([e.signals[feat] for e in eps])
        ext = (norm_stats or {}).get(feat, {})
        out += nonfinite_stats(feat, ext, names, "the supplied stats for")
        parked = {j for cols in parked_sides(ds, feat).values() for j in cols}
        with np.errstate(all="ignore"):
            typical = float(np.nanmedian(np.ptp(np.nanpercentile(X, [1, 99], axis=0), axis=0)))
        wide: list[tuple[float, str, str, bool]] = []
        # Stats from a subset of episodes differ from full-dataset stats by chance, and OpenPI
        # computes action stats after its own transforms (delta actions in several configs), so
        # those comparisons are notes rather than a failed gate.
        stale_sev = ERROR
        if not getattr(ctx, "all_loaded", True):
            stale_sev = INFO
        elif feat == "action":
            stale_sev = WARN
        for j, name in enumerate(names[:X.shape[1]]):
            v = X[:, j]
            v = v[np.isfinite(v)]
            if len(v) < 50:
                continue
            mn, mx = float(v.min()), float(v.max())
            if mx - mn <= 1e-9:
                continue                      # a constant joint normalises to a constant: harmless
            q01, q99 = (float(q) for q in np.percentile(v, [1, 99]))
            dmean, dsd = float(v.mean()), float(v.std())
            if "mean" in ext and "std" in ext and j < len(ext["mean"]) and j < len(ext["std"]) and dsd > 1e-9:
                em, es = float(ext["mean"][j]), float(ext["std"][j])
                if np.isfinite(em) and np.isfinite(es) and (abs(em - dmean) > 0.25 * dsd or not (0.67 < (es + 1e-12) / dsd < 1.5)):
                    out.append(Finding("flat", "flat.norm_stats_stale", stale_sev,
                                       f"{feat} '{name}': supplied stats have mean {em:.4g}, std {es:.4g}; this data "
                                       f"gives mean {dmean:.4g}, std {dsd:.4g}. A model normalised with them sees this "
                                       f"joint shifted by {abs(em - dmean) / max(es, 1e-9):.2g} of its std. Recompute the "
                                       f"stats, or train on data like the checkpoint's", joint=name, value=em - dmean))
            # the stats a supplied OpenPI file would use instead
            if "q01" in ext and "q99" in ext and j < len(ext["q01"]):
                e01, e99 = float(ext["q01"][j]), float(ext["q99"][j])
                if not (np.isfinite(e01) and np.isfinite(e99)):
                    continue        # already reported, and nothing can be worked out from it
                tol = 0.05 * max(q99 - q01, 1e-6 * max(1.0, abs(q99)))
                if abs(e01 - q01) > tol or abs(e99 - q99) > tol:
                    out.append(Finding("flat", "flat.norm_stats_stale", stale_sev,
                                       f"{feat} '{name}': supplied stats have q01..q99 = {e01:.4g}..{e99:.4g}, "
                                       f"this data gives {q01:.4g}..{q99:.4g}. Recompute the stats for this dataset",
                                       joint=name, value=e99 - e01))
                q01, q99 = e01, e99
            mean = float(ext["mean"][j]) if "mean" in ext and j < len(ext["mean"]) else float(v.mean())
            sd = float(ext["std"][j]) if "std" in ext and j < len(ext["std"]) else float(v.std())
            z = max(abs(mx - mean), abs(mn - mean)) / (sd + 1e-6)
            # what each trainer will actually divide by: supplied stats when given; otherwise LeRobot
            # reads meta/stats.json (its own histogram quantiles) and OpenPI recomputes them its way
            lr01, lr99, pi01, pi99 = q01, q99, q01, q99
            src_lr = src_pi = "the data"
            if not ("q01" in ext and "q99" in ext and j < len(ext["q01"])):
                dsq = (getattr(ds, "stats", None) or {}).get(feat, {})
                try:
                    a = float(np.asarray(dsq["q01"]).reshape(-1)[j])
                    b = float(np.asarray(dsq["q99"]).reshape(-1)[j])
                    if np.isfinite(a) and np.isfinite(b):
                        lr01, lr99, src_lr = a, b, "stats.json"
                except (KeyError, IndexError, TypeError, ValueError):
                    pass
                pi01, pi99 = _openpi_quantiles(v)
                src_pi = "OpenPI's own"
                width = q99 - q01
                # Not a fault when the wide range is what keeps a rare move (a gripper that opens once)
                # inside the scale, or when the joint is parked and its "range" is sensor noise.
                if (src_lr == "stats.json" and getattr(ctx, "all_loaded", True) and j not in parked
                        and width > 0.01 * typical and lr99 - lr01 >= TOO_WIDE * width
                        and max(abs(_lerobot(mx, q01, q99)), abs(_lerobot(mn, q01, q99))) <= 10):
                    wide.append(((lr99 - lr01) / width, name,
                                 f"stats {_fmt(lr01)}..{_fmt(lr99)}, data {_fmt(q01)}..{_fmt(q99)}",
                                 _widest(eps, feat, j, lr01, lr99, width)))
            worst_lr = float(max(abs(_lerobot(mx, lr01, lr99)), abs(_lerobot(mn, lr01, lr99))))
            worst_pi = float(max(abs(_openpi(mx, pi01, pi99)), abs(_openpi(mn, pi01, pi99))))
            worst = max(worst_lr, worst_pi)
            use_lr = worst_lr >= worst_pi
            f01, f99 = (lr01, lr99) if use_lr else (pi01, pi99)
            fy = _lerobot if use_lr else _openpi
            rng = q99 - q01
            if worst > 10:
                per = []
                for e in eps:
                    x = e.signals[feat][:, j]
                    x = x[np.isfinite(x)]
                    if len(x):
                        y = np.max(np.abs(fy(x, f01, f99)))
                        if y > 10:
                            per.append((float(y), e.index))
                per.sort(reverse=True)
                # One wild reading makes OpenPI's histogram so coarse that every frame of every episode blows up.
                # The episodes that cause it are the ones past the plain percentiles.
                causes = [e.index for e in eps if np.nanmax(np.abs(_lerobot(e.signals[feat][:, j], q01, q99))) > 10] \
                    if q99 > q01 else []
                causes = causes or sorted(i for _, i in per)
                yall = np.abs(fy(v, f01, f99))
                share = float(np.mean(yall > 3))
                sev = ERROR if worst > 100 else WARN
                fp16 = (" Overflows FP16 (max 65504) to inf." if worst > FP16_MAX else
                        " FP16 survives but these frames swamp the loss.")
                epl = ", ".join(str(i) for _, i in per[:8]) + (" ..." if len(per) > 8 else "")
                if (lr01, lr99) == (pi01, pi99):
                    qtxt = f"q01..q99 = {_fmt(lr01)}..{_fmt(lr99)} (width {_fmt(lr99 - lr01)})"
                else:
                    qtxt = (f"q01..q99 = {_fmt(lr01)}..{_fmt(lr99)} in {src_lr} (LeRobot), "
                            f"{_fmt(pi01)}..{_fmt(pi99)} from {src_pi} quantiles (OpenPI)")
                if src_lr == "stats.json" and use_lr and worst_pi <= 10 and _averaged(eps, feat, j, lr01, lr99, mx - mn):
                    averaged.append((feat, name, worst_lr, share))
                    continue
                out.append(Finding("flat", "flat.quantile_blowup", sev,
                                   f"{feat} '{name}': {qtxt} but the data spans "
                                   f"{_fmt(mn)}..{_fmt(mx)}. After quantile normalisation frames reach |y| = {worst_lr:.3g} "
                                   f"(LeRobot) / {worst_pi:.3g} (OpenPI).{fp16} {share * 100:.2f}% of frames land past +-3 ({'LeRobot' if use_lr else 'OpenPI'}), "
                                   f"in {len(per)} episode(s): {epl}. Mean/std normalisation would put them at {z:.3g} sigma"
                                   + (" (a safer choice for this joint)." if z < 50 else "."),
                                   joint=name, value=worst, episodes=causes))
            elif rng < 0.01 * (mx - mn):
                out.append(Finding("flat", "flat.quantile_collapse", WARN,
                                   f"{feat} '{name}': q01..q99 covers {rng / (mx - mn) * 100:.2f}% of the joint's range "
                                   f"({_fmt(mn)}..{_fmt(mx)}); the rare moves outside it are what the model will see least",
                                   joint=name, value=rng / (mx - mn)))
            if z > 50:
                out.append(Finding("flat", "flat.zscore_blowup", WARN,
                                   f"{feat} '{name}': mean/std normalisation sends some frames to {z:.3g} sigma "
                                   f"(std {sd:.3g}, data {_fmt(mn)}..{_fmt(mx)})",
                                   joint=name, value=z))
        if wide:
            wide.sort(key=lambda w: -w[0])
            why = (" Those bounds are the lowest and highest of each episode's own percentiles, which is how LeRobot merges "
                   "episodes, so a few unusual episodes set the range for all." if all(m for *_, m in wide) else "")
            out.append(Finding("flat", "flat.quantiles_too_wide", WARN,
                               f"stats.json q01..q99 for {feat} is at least {TOO_WIDE:g}x wider than the data on "
                               f"{len(wide)} of {len(names)} channel(s): "
                               + "; ".join(f"'{n}' {r:.1f}x ({t})" for r, n, t, _ in wide[:3])
                               + ("; and more" if len(wide) > 3 else "")
                               + f". Quantile normalisation then squeezes 98% of the frames of '{wide[0][1]}' into about "
                               f"{100 / wide[0][0]:.0f}% of the -1..1 range.{why} Recompute q01/q99 over all frames "
                               f"together (`lampic export` does)", joint=feat, value=wide[0][0]))
    if averaged:
        averaged.sort(key=lambda h: -h[2])
        top = "; ".join(f"{f} '{n}' |y| {y:.3g}, {sh * 100:.1f}% of frames past +-3" for f, n, y, sh in averaged[:4])
        out.append(Finding("flat", "flat.quantiles_averaged", WARN,
                           f"stats.json q01/q99 for {len(averaged)} joint(s) equal the frame-weighted average of each "
                           f"episode's own q01/q99, not the quantiles of all frames together (how older LeRobot "
                           f"releases merged stats; current LeRobot keeps the widest per-episode bounds). Rare moves "
                           f"then fall outside the range: {top}{'; and more' if len(averaged) > 4 else ''}. Recompute "
                           f"q01/q99 over all frames together (`lampic export` does)",
                           value=float(len(averaged))))
    return out
