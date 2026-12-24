"""safe-to-send.json: the verdicts of an audit without anything that says whose data it was.

quarantine.json and autopsy.html name folders, files, joints and cameras, and hold pictures. This copy is not made by
taking those out. It is built from nothing, and only takes numbers, and words that are Lampic's own. So a field that a
later version adds to quarantine.json stays home until somebody lists it here."""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Iterator
from dataclasses import fields
from typing import Any

from .. import _json, cost
from ..checks.gripper import CONVENTIONS
from ..config import Thresholds
from ..engine import CHECKS
from .html_report import _HOLD_HEADINGS, hold_heading

FORMATS = ("lerobot", "mcap", "hdf5", "rlds", "zarr", "webdataset")
_CHECK_KEYS = [k for k, _ in CHECKS]
_CODE = re.compile(rf"({'|'.join(_CHECK_KEYS)})\.[a-z_]{{1,40}}")
_VERSION = r"\d+(\.\d+){1,3}((a|b|rc|\.post|\.dev)\d{1,4})?"      # what follows a "+" is free text
_SEVERITIES = ("error", "warn", "info")


_MAX = 10 ** 9        # no count, episode or frame number is longer, but a phone number is, or text written as a number


def _num(x: Any, digits: int = 4) -> int | float | None:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    if isinstance(x, int):
        return x if abs(x) < _MAX else None
    return float(f"{x:.{digits}g}") if math.isfinite(x) else None


def _int(x: Any) -> int:
    if not isinstance(x, int) or _num(x) is None:
        raise ValueError(f"an episode or frame number in this audit is not a whole number under {_MAX}. A long number can "
                         f"hold a date or a name in code, and a copy without it would mislead")
    return x


def _ints(xs: Any) -> list[int]:
    return [_int(x) for x in xs or []]


def _episodes(doc: dict, key: str) -> Iterator[tuple[str, Any]]:
    """The entries of a table in quarantine.json that has the episode number as its key."""
    for i, v in (doc.get(key) or {}).items():
        yield str(_int(int(i) if re.fullmatch(r"-?[0-9]{1,30}", str(i)) else None)), v


def _match(pattern: str, x: Any) -> str | None:
    return x if isinstance(x, str) and re.fullmatch(pattern, x, re.ASCII) else None


class _Names:
    """`camera 1` for the first camera met, and so on. The same audit always gives the same numbers."""

    def __init__(self) -> None:
        self.of: dict[tuple[str, str], str] = {}

    def number(self, kind: str, name: Any) -> str:
        key = (kind, str(name))
        if key not in self.of:
            self.of[key] = f"{kind} {1 + sum(k == kind for k, _ in self.of)}"
        return self.of[key]


def _finding(f: dict, names: _Names, worn: bool) -> dict:
    code = f.get("code")
    if not (isinstance(code, str) and _CODE.fullmatch(code) and f.get("severity") in _SEVERITIES):
        raise ValueError("this audit has a kind of finding that this version of Lampic doesn't know: run `lampic audit` again")
    check = code.split(".")[0]
    out: dict[str, Any] = {"check": check, "code": code, "severity": f["severity"]}
    where = [names.number(kind, f[kind]) for kind in ("joint", "camera") if f.get(kind) is not None]
    heading = hold_heading(code, check, worn)
    if code not in _HOLD_HEADINGS:      # the name of the check alone can be far off: "no_stats" isn't a blow-up
        heading += ": " + code.split(".")[1].replace("_", " ")
    out["message"] = heading + (f" ({', '.join(where)})" if where else "")
    for kind in ("joint", "camera"):
        if f.get(kind) is not None:
            out[kind] = names.number(kind, f[kind])
    if f.get("episode") is not None:
        out["episode"] = _int(f["episode"])
    if f.get("episodes"):
        out["episodes"] = _ints(f["episodes"])
    if _num(f.get("value")) is not None:
        out["value"] = _num(f["value"])
    if f.get("frames"):
        out["frames"] = _ints(f["frames"])
    out["training_cost"] = cost.training_cost(code)["label"]
    if cost.is_meaning(code):
        out["meaning"] = True
    return out


def _findings(fs: Any, names: _Names, worn: bool) -> list[dict]:
    return [_finding(f, names, worn) for f in fs or []]


def safe(doc: dict, name: str = "dataset") -> tuple[dict, dict[str, str]]:
    """(the copy of a quarantine.json that can leave the building, {`camera 1`: what it is called here}). NAME stands
    in for the dataset's own name. The copy has the layout of quarantine.json, so whatever reads that reads this."""
    names = _Names()
    s = doc.get("summary") or {}
    fmt = doc.get("format") if doc.get("format") in FORMATS else None
    worn = fmt == "webdataset"
    checks = {}
    for key, label in CHECKS:
        c = (s.get("checks") or {}).get(key) or {}
        checks[key] = {"label": label, "ran": c.get("ran") is True,
                       **{k: _num(c.get(k)) or 0 for k in ("episodes_error", "episodes_warn", "dataset_findings")}}
    episodes = {i: {"verdict": "quarantine" if e.get("verdict") == "quarantine" else "warn",
                    "findings": _findings(e.get("findings"), names, worn)} for i, e in _episodes(doc, "episodes")}
    dataset_findings = _findings(doc.get("dataset_findings"), names, worn)
    lag = {i: {names.number("camera", cam): {k: _num(v.get(k)) for k in ("lag_ms", "match_r")} for cam, v in cams.items()}
           for i, cams in _episodes(doc, "camera_lag")}
    target = (doc.get("target") or {}).get("key")
    conv = CONVENTIONS.get(target) if isinstance(target, str) else None
    out = {
        "safe_copy": True,
        "tool": "lampic",
        "tool_version": _match(_VERSION, str(doc.get("tool_version")).split("+")[0]),
        "source": name,
        "format": fmt,
        **({"partial_source": True} if doc.get("partial_source") else {}),
        "dataset_version": _match(r"v?\d{1,2}(\.\d{1,2})?", doc.get("dataset_version")),
        "fps": _num(doc.get("fps")),
        "created_utc": _match(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", doc.get("created_utc")),
        "summary": {
            **{k: _num(s.get(k)) for k in ("episodes_checked", "episodes_in_source", "quarantined", "warned",
                                           "quarantined_pct", "seconds")},
            "passed": s.get("passed") is True,
            "fail_on": "warn" if s.get("fail_on") == "warn" else "error",
            "checks": checks,
            "hours": {k: _num((s.get("hours") or {}).get(k)) for k in ("total", "usable", "held_back",
                                                                       "with_measured_cost")},
            "codes": {c: _num(n) for c, n in (s.get("codes") or {}).items() if _CODE.fullmatch(c)},
        },
        **{k: _ints(doc.get(k)) for k in ("quarantine_episodes", "warn_episodes", "clean_episodes")},
        "episodes": episodes,
        "dataset_findings": dataset_findings,
        "camera_lag": lag,
        "not_checked": {i: [c for c in cs if c in (*_CHECK_KEYS, "video.cross_episode")]
                        for i, cs in _episodes(doc, "not_checked")},
        "thresholds": {f.name: _num((doc.get("thresholds") or {}).get(f.name), 6) for f in fields(Thresholds)},
        "target": {"key": target, "label": conv.label, "lo": conv.lo, "hi": conv.hi,
                   "higher_is_open": conv.higher_is_open} if conv else None,
    }
    return out, {number: real for (_, real), number in names.of.items()}


def _is_ours(path: str) -> bool:
    """PATH is a safe copy from an earlier run, so it may be replaced."""
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f).get("safe_copy") is True
    except (OSError, ValueError, AttributeError):
        return False


def write(audit_out_dir: str, out_path: str) -> dict[str, dict[str, str]]:
    """Write the safe copy of the audit in AUDIT_OUT_DIR. Returns, per dataset, which name each number stands for:
    that list is for the people who own the data and is written nowhere."""
    from .acceptance import _newest_audit

    if not os.path.isdir(audit_out_dir):
        raise FileNotFoundError(f"audit output folder does not exist: {audit_out_dir}")
    found = _newest_audit(audit_out_dir)
    if found is None:
        raise FileNotFoundError(f"no quarantine.json or summary.json found in {audit_out_dir} (run `lampic audit` first)")
    kind, doc = found
    if os.path.isdir(out_path):
        raise IsADirectoryError(f"--out {out_path} is a folder: give the name of the file to write")
    if os.path.lexists(out_path) and not _is_ours(out_path):
        raise FileExistsError(f"--out {out_path} is there already and is not a safe copy: pick another name")
    keys: dict[str, dict[str, str]] = {}
    if kind == "quarantine.json":
        safe_doc, keys["dataset"] = safe(doc)
    else:
        rows = []
        for n, row in enumerate(doc.get("datasets") or [], 1):
            name = f"dataset {n}"
            keys[name] = {name: str(row.get("source"))}
            path = os.path.join(audit_out_dir, row["quarantine"]) if row.get("quarantine") else None
            if path is None or not os.path.isfile(path):
                rows.append({"source": name, "error": "could not be read"})
                continue
            with open(path, encoding="utf-8") as f:
                one, more = safe(json.load(f), name)
            rows.append(one)
            keys[name].update(more)
        safe_doc = {"safe_copy": True, "tool": "lampic", "datasets": rows}
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    _json.write(safe_doc, out_path)
    return keys
