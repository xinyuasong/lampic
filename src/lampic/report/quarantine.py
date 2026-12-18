"""quarantine.json: machine-readable verdicts a training script can filter on."""

from __future__ import annotations

import datetime as _dt
import json
from collections import Counter
from dataclasses import asdict

from .. import __version__
from ..engine import CHECKS, AuditResult
from ..schema import ERROR, WARN


def build(result: AuditResult, source: str, fail_on: str = ERROR, target: str | None = None) -> dict:
    ds = result.dataset
    q = set(result.quarantined)
    w = set(result.warned)
    per_ep: dict[int, list] = {}
    for f in result.findings:
        if f.episode is not None:
            per_ep.setdefault(f.episode, []).append(f)
    by_check = {}
    for key, label in CHECKS:
        fs = [f for f in result.findings if f.check == key]
        by_check[key] = {
            "label": label,
            "ran": key in result.checks_run,
            "episodes_error": len({f.episode for f in fs if f.severity == ERROR and f.episode is not None}),
            "episodes_warn": len({f.episode for f in fs if f.severity == WARN and f.episode is not None}),
            "dataset_findings": sum(1 for f in fs if f.episode is None and f.severity in (ERROR, WARN)),
        }
    all_eps = [e.index for e in ds.episodes]
    # episodes that failed to load still count as checked (they are quarantined)
    n_eps = len(set(all_eps) | set(q) | set(w))
    lag = {}
    for e in result.lag:
        if e.lag_ms == e.lag_ms:  # not NaN
            lag.setdefault(str(e.episode), {})[e.camera] = {"lag_ms": round(e.lag_ms, 1), "match_r": round(e.corr, 3)}
    return {
        "tool": "lampic",
        "tool_version": __version__,
        "source": source,
        "format": ds.fmt,
        "dataset_version": ds.version,
        "robot_type": ds.robot_type,
        "fps": ds.fps,
        "created_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "summary": {
            "episodes_checked": n_eps,
            "quarantined": len(q),
            "warned": len(w),
            "quarantined_pct": round(100 * len(q) / n_eps, 1) if n_eps else 0.0,
            "passed": not result.failed(fail_on),
            "fail_on": fail_on,
            "seconds": round(result.seconds, 1),
            "checks": by_check,
            "codes": dict(Counter(f.code for f in result.findings if f.severity in (ERROR, WARN))),
        },
        "quarantine_episodes": sorted(q),
        "warn_episodes": sorted(w),
        "clean_episodes": [i for i in all_eps if i not in q],
        "episodes": {
            str(i): {
                "verdict": "quarantine" if i in q else "warn",
                **({"label": ds.episode_labels[i]} if i in ds.episode_labels else {}),
                "findings": [f.to_json() for f in fs],
            }
            for i, fs in sorted(per_ep.items()) if i in q or i in w
        },
        "dataset_findings": [f.to_json() for f in result.findings if f.episode is None],
        "camera_lag": lag,
        "thresholds": asdict(result.thresholds),
        "target": _target_doc(target),
    }


def _target_doc(target: str | None) -> dict | None:
    """The model convention the gripper was checked against (--target), or None when none was named."""
    if not target:
        return None
    from ..checks.gripper import CONVENTIONS
    c = CONVENTIONS.get(target)
    if c is None:
        return {"key": target}
    return {"key": target, "label": c.label, "lo": c.lo, "hi": c.hi, "higher_is_open": c.higher_is_open}


def write(result: AuditResult, path: str, source: str, fail_on: str = ERROR, target: str | None = None) -> dict:
    doc = build(result, source, fail_on, target)
    with open(path, "w") as f:
        json.dump(doc, f, indent=2)
    return doc


def load_clean_episodes(path: str, exclude_warn: bool = False) -> tuple[list[int], list[int]]:
    """Read a quarantine.json file and return (keep_episode_ids, drop_episode_ids)."""
    with open(path) as f:
        doc = json.load(f)
    clean = [int(i) for i in doc.get("clean_episodes", [])]
    quarantined = [int(i) for i in doc.get("quarantine_episodes", [])]
    warned = [int(i) for i in doc.get("warn_episodes", [])]
    if exclude_warn:
        warn_set = set(warned)
        keep = [i for i in clean if i not in warn_set]
        drop = sorted(set(quarantined) | warn_set)
        return keep, drop
    return clean, sorted(set(quarantined))
