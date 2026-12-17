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
  flat.norm_stats_stale  error  supplied stats (OpenPI norm_stats.json, a LeRobot stats.json, or the
                                normaliser saved in a LeRobot policy checkpoint) do not match this data
"""

from __future__ import annotations

import glob
import json
import os
import struct

import numpy as np

from ..context import Context
from ..schema import ERROR, INFO, WARN, Dataset, Finding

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


def check_norm(ds: Dataset, ctx: Context, norm_stats: dict | None = None) -> list[Finding]:
    out: list[Finding] = []
    for feat in FEATS:
        eps, names = _columns(ds, feat)
        if not eps:
            continue
        X = np.concatenate([e.signals[feat] for e in eps])
        ext = (norm_stats or {}).get(feat, {})
        # Stats from a subset of episodes differ from full-dataset stats by chance, and OpenPI
        # computes action stats after its own transforms (delta actions in several configs), so
        # those comparisons are notes rather than a failed gate.
        stale_sev = ERROR
        if not getattr(ctx, "all_loaded", True):
            stale_sev = INFO
        elif feat == "action":
            stale_sev = WARN
        for j, name in enumerate(names):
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
