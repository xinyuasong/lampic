"""quarantine.json: machine-readable verdicts a training script can filter on."""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
from collections import Counter
from dataclasses import asdict

import numpy as np

from .. import __version__, _json, cost
from ..checks._util import paired_spaces
from ..engine import CHECKS, AuditResult
from ..schema import ERROR, WARN


def _finding_doc(f) -> dict:
    d = f.to_json()
    d["training_cost"] = cost.training_cost(f.code)["label"]
    if cost.is_meaning(f.code):
        d["meaning"] = True
    return d


def build(result: AuditResult, source: str, fail_on: str = ERROR, target: str | None = None) -> dict:
    ds = result.dataset
    q = set(result.quarantined)
    w = set(result.warned)
    per_ep: dict[int, list] = {}
    for f in result.findings:
        if f.episode is not None:
            per_ep.setdefault(f.episode, []).append(f)
    for fs in per_ep.values():
        # wrong-meaning faults first, then faults with a measured training cost (stable otherwise)
        fs.sort(key=lambda f: cost.order_key(f.code))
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
    # Keep "episodes" sparse for existing consumers. Quick looks are not full checks.
    coverage = {}
    failed = {f.check for f in result.findings if f.code.endswith(".check_failed")}
    if any(f.code in {"gripper.dexterous", "gripper.unknown"} for f in result.findings):
        failed.add("gripper")
    skipped = {f.episode for f in result.findings if f.code in {"schema.too_short", "schema.shape_mismatch"}}
    declared = {k for k, v in ds.features.items() if isinstance(v, dict) and v.get("dtype") in ("image", "video")}
    for ep in ds.episodes:
        i = ep.index
        ran = set(result.checks_run) - failed if i not in skipped else set()
        if ep.state is None or ep.length <= 20:
            ran.discard("gripper")
        if (ep.state is None or ep.action is None or ep.length <= 10
                or ep.state.shape[1] != ep.action.shape[1]
                or not paired_spaces(ep.names.get("observation.state", []), ep.names.get("action", []))):
            ran.discard("sign")
        if ep.state is None and ep.action is None:
            ran.difference_update({"idle", "spikes", "flat"})
        expected = declared | {ref.key for ref in ep.videos}
        decoded = {v.camera for v in result.videos.get(i, []) if len(v.t) and not v.errors}
        if not decoded or expected - decoded:
            ran.discard("video")
        if i in result.screen_hits:
            # Frame checks ran, but pooled cross-episode checks omitted this take.
            coverage[str(i)] = ["video.cross_episode"]
        if "video" not in ran or expected - lag.get(str(i), {}).keys():
            ran.discard("lag")
        coverage.setdefault(str(i), []).extend(k for k, _ in CHECKS if k not in ran)
    for i in set(q) | set(w):
        coverage.setdefault(str(i), [k for k, _ in CHECKS])
    return {
        "not_checked": coverage,
        "tool": "lampic",
        "tool_version": __version__,
        "source": source,
        "format": ds.fmt,
        **({"partial_source": True} if ds.partial_source else {}),
        "dataset_version": ds.version,
        "robot_type": ds.robot_type,
        "fps": ds.fps,
        "created_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "summary": {
            "episodes_checked": n_eps,
            "episodes_in_source": getattr(ds, "total_episodes", None),
            "quarantined": len(q),
            "warned": len(w),
            "quarantined_pct": round(100 * len(q) / n_eps, 1) if n_eps else 0.0,
            "passed": not result.failed(fail_on),
            "fail_on": fail_on,
            "seconds": round(result.seconds, 1),
            "checks": by_check,
            "hours": cost.hours(result),
            "codes": dict(Counter(f.code for f in result.findings if f.severity in (ERROR, WARN))),
        },
        "quarantine_episodes": sorted(q),
        "warn_episodes": sorted(w),
        "clean_episodes": [i for i in all_eps if i not in q],
        "episodes": {
            str(i): {
                "verdict": "quarantine" if i in q else "warn",
                **({"label": ds.episode_labels[i]} if i in ds.episode_labels else {}),
                "findings": [_finding_doc(f) for f in fs],
            }
            for i, fs in sorted(per_ep.items()) if i in q or i in w
        },
        "dataset_findings": [_finding_doc(f) for f in sorted((f for f in result.findings if f.episode is None),
                                                               key=lambda f: cost.order_key(f.code))],
        "camera_lag": lag,
        "episode_fingerprints": {str(e.index): fingerprint(e) for e in ds.episodes},
        "thresholds": asdict(result.thresholds),
        "target": _target_doc(target),
    }


def fingerprint(ep) -> str:
    """Changes when a reading of the episode changes. Export uses it to notice verdicts that are out of date."""
    h = hashlib.sha1()
    for k in sorted(ep.signals):
        h.update(k.encode())
        h.update(np.ascontiguousarray(ep.signals[k]).tobytes())
    return h.hexdigest()[:16]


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
    _json.write(doc, path)
    return doc


def without_camera_check(doc: dict) -> list[int]:
    """Episodes in DOC whose video nobody looked at, in an audit that checked the video of others. (An audit without
    any video check says so in its list of checks.)"""
    if not (doc["summary"].get("checks", {}).get("video") or {}).get("ran"):
        return []
    return sorted(int(i) for i, missing in (doc.get("not_checked") or {}).items() if "video" in missing)


def load_clean_episodes(path: str, exclude_warn: bool = False) -> tuple[list[int], list[int]]:
    """Read a quarantine.json file and return (keep_episode_ids, drop_episode_ids)."""
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    drop = set(doc.get("quarantine_episodes", [])) | set(doc.get("warn_episodes", []) if exclude_warn else [])
    return [int(i) for i in doc.get("clean_episodes", []) if i not in drop], sorted(int(i) for i in drop)


def _last_name(source: str) -> str:
    return re.split(r"[\\/]", str(source).rstrip("\\/"))[-1]


def check_same_dataset(path: str, ds, source: str) -> dict:
    """The verdicts in PATH, or ValueError when they were given to other recordings than the ones in DS, which was
    loaded from SOURCE."""
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    said = doc.get("episode_fingerprints") or {}      # audits before 0.7.3 have none
    known = [e for e in ds.episodes if str(e.index) in said]
    changed = [e.index for e in known if said[str(e.index)] != fingerprint(e)]
    audited = _last_name(doc.get("source") or "")
    renamed = audited not in ("", ".", "..", _last_name(os.path.abspath(source)))
    if (renamed and not said) or (said and len(changed) == len(known)):
        raise ValueError(f"{path} is the audit of another dataset ({doc.get('source')}): run `lampic audit` on this one")
    if changed:
        raise ValueError(f"episodes {changed[:20]} changed since the audit in {path}: run `lampic audit` again")
    return doc
