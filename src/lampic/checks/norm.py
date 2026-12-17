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
  flat.norm_stats_stale  error  a supplied OpenPI norm_stats.json does not match this data
"""

from __future__ import annotations

import json

import numpy as np

from ..context import Context
from ..schema import ERROR, WARN, Dataset, Finding

FP16_MAX = 65504.0
FEATS = ("observation.state", "action")
OPENPI_KEYS = {"state": "observation.state", "actions": "action"}


def _lerobot(x, q01, q99):
    d = q99 - q01
    d = np.where(d == 0, 1e-8, d)
    return 2.0 * (x - q01) / d - 1.0


def _openpi(x, q01, q99):
    return (x - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0


def _columns(ds: Dataset, feat: str):
    eps = [e for e in ds.episodes if feat in e.signals and len(e.signals[feat])]
    if not eps:
        return [], None
    d = eps[0].signals[feat].shape[1]
    eps = [e for e in eps if e.signals[feat].shape[1] == d]
    return eps, (eps[0].names.get(feat) or [f"{feat}[{j}]" for j in range(d)])


def load_openpi_norm_stats(path: str) -> dict[str, dict[str, np.ndarray]]:
    with open(path) as f:
        raw = json.load(f)
    raw = raw.get("norm_stats", raw)
    out = {}
    for k, v in raw.items():
        feat = OPENPI_KEYS.get(k, k)
        out[feat] = {s: np.asarray(v[s], dtype=np.float64) for s in ("mean", "std", "q01", "q99") if v.get(s) is not None}
    return out


def check_norm(ds: Dataset, ctx: Context, norm_stats: dict | None = None) -> list[Finding]:
    out: list[Finding] = []
    for feat in FEATS:
        eps, names = _columns(ds, feat)
        if not eps:
            continue
        X = np.concatenate([e.signals[feat] for e in eps])
        ext = (norm_stats or {}).get(feat, {})
        for j, name in enumerate(names):
            v = X[:, j]
            v = v[np.isfinite(v)]
            if len(v) < 50:
                continue
            mn, mx = float(v.min()), float(v.max())
            if mx - mn <= 1e-9:
                continue                      # a constant joint normalises to a constant: harmless
            q01, q99 = (float(q) for q in np.percentile(v, [1, 99]))
            # the stats a supplied OpenPI file would use instead
            if "q01" in ext and "q99" in ext and j < len(ext["q01"]):
                e01, e99 = float(ext["q01"][j]), float(ext["q99"][j])
                tol = 0.05 * max(q99 - q01, 1e-6 * max(1.0, abs(q99)))
                if abs(e01 - q01) > tol or abs(e99 - q99) > tol:
                    out.append(Finding("flat", "flat.norm_stats_stale", ERROR,
                                       f"{feat} '{name}': norm_stats.json has q01..q99 = {e01:.4g}..{e99:.4g}, "
                                       f"this data gives {q01:.4g}..{q99:.4g}. Recompute the stats for this dataset",
                                       joint=name, value=e99 - e01))
                q01, q99 = e01, e99
            mean = float(ext["mean"][j]) if "mean" in ext and j < len(ext["mean"]) else float(v.mean())
            sd = float(ext["std"][j]) if "std" in ext and j < len(ext["std"]) else float(v.std())
            z = max(abs(mx - mean), abs(mn - mean)) / (sd + 1e-6)
            worst_lr = float(max(abs(_lerobot(mx, q01, q99)), abs(_lerobot(mn, q01, q99))))
            worst_pi = float(max(abs(_openpi(mx, q01, q99)), abs(_openpi(mn, q01, q99))))
            worst = max(worst_lr, worst_pi)
            rng = q99 - q01
            if worst > 10:
                per = []
                for e in eps:
                    x = e.signals[feat][:, j]
                    x = x[np.isfinite(x)]
                    if len(x):
                        y = np.max(np.abs(_lerobot(x, q01, q99)))
                        if y > 10:
                            per.append((float(y), e.index))
                per.sort(reverse=True)
                yall = np.abs(_lerobot(v, q01, q99))
                share = float(np.mean(yall > 3))
                sev = ERROR if worst > 100 else WARN
                fp16 = (" Overflows FP16 (max 65504) to inf." if worst > FP16_MAX else
                        " FP16 survives but these frames swamp the loss.")
                epl = ", ".join(str(i) for _, i in per[:8]) + (" ..." if len(per) > 8 else "")
                out.append(Finding("flat", "flat.quantile_blowup", sev,
                                   f"{feat} '{name}': q01..q99 = {q01:.4g}..{q99:.4g} (width {rng:.3g}) but the data spans "
                                   f"{mn:.4g}..{mx:.4g}. After quantile normalisation frames reach |y| = {worst_lr:.3g} "
                                   f"(LeRobot) / {worst_pi:.3g} (OpenPI).{fp16} {share * 100:.2f}% of frames land past +-3, "
                                   f"in {len(per)} episode(s): {epl}. Mean/std normalisation would put them at {z:.3g} sigma"
                                   + (" (a safer choice for this joint)." if z < 50 else "."),
                                   joint=name, value=worst))
            elif rng < 0.01 * (mx - mn):
                out.append(Finding("flat", "flat.quantile_collapse", WARN,
                                   f"{feat} '{name}': q01..q99 covers {rng / (mx - mn) * 100:.2f}% of the joint's range "
                                   f"({mn:.4g}..{mx:.4g}); the rare moves outside it are what the model will see least",
                                   joint=name, value=rng / (mx - mn)))
            if z > 50:
                out.append(Finding("flat", "flat.zscore_blowup", WARN,
                                   f"{feat} '{name}': mean/std normalisation sends some frames to {z:.3g} sigma "
                                   f"(std {sd:.3g}, data {mn:.4g}..{mx:.4g})",
                                   joint=name, value=z))
    return out
