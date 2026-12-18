#!/usr/bin/env python3
"""WP5.4: False-alarm sweep across pinned public datasets.

Runs `lampic audit <dataset> --json --no-video --max-episodes N` on a pinned
set of 22 public robotics datasets and compares two JSON snapshots so any new
or changed finding is printed before shipping a detector change.

Usage:
    # 1. Record a baseline snapshot
    python tools/regression/false_alarm_sweep.py --snapshot baseline.json

    # 2. Record a candidate snapshot (after code changes)
    python tools/regression/false_alarm_sweep.py --snapshot candidate.json

    # 3. Print every finding that differs between them
    python tools/regression/false_alarm_sweep.py --compare baseline.json candidate.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from typing import Any

SWEEP_DATASETS: list[str] = [
    "lerobot/svla_so100_stacking",
    "lerobot/svla_so100_sorting",
    "lerobot/svla_so101_pickplace",
    "lerobot/svla_so100_pickplace",
    "danaaubakirova/koch_test",
    "lerobot/koch_pick_place_5_lego",
    "lerobot/aloha_static_battery",
    "lerobot/aloha_static_cups_open",
    "lerobot/aloha_mobile_cabinet",
    "lerobot/unitreeh1_fold_clothes",
    "00ri/so100_battery",
    "StrandsAgents/so101_arm2_fill_wrist",
    "whosricky/so101_pick_blue_cube_3cams",
    "youjiang97/so100_tt",
    "pranavsaroha/so100_medicine_0602",
    "lerobot/nyu_door_opening_surprising_effectiveness",
    "lerobot/utokyo_xarm_pick_and_place",
    "lerobot/xarm_lift_medium",
    "lerobot/libero_10",
    "physical-intelligence/libero",
    "lerobot/LIBERO_10-Cosmos3",
    "lerobot/high_quality_folding",
]


def _finding_key(f: dict[str, Any]) -> tuple[str, str, Any, Any, Any]:
    return (
        str(f.get("code", "")),
        str(f.get("severity", "")),
        f.get("episode"),
        f.get("channel") or f.get("camera") or "",
        f.get("signal") or "",
    )


def run_one(dataset: str, max_episodes: int, timeout: int) -> dict[str, Any]:
    cmd = [
        sys.executable,
        "-m",
        "lampic",
        "audit",
        dataset,
        "--json",
        "--no-video",
        "--max-episodes",
        str(max_episodes),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        return {"dataset": dataset, "ok": False, "error": f"timeout after {timeout}s", "findings": []}

    raw = proc.stdout.strip()
    if not raw:
        return {
            "dataset": dataset,
            "ok": False,
            "returncode": proc.returncode,
            "error": (proc.stderr or "").strip()[-400:],
            "findings": [],
        }
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        return {
            "dataset": dataset,
            "ok": False,
            "returncode": proc.returncode,
            "error": f"invalid JSON: {exc}",
            "findings": [],
        }

    findings = data.get("findings") or []
    compact = [
        {
            "code": f.get("code"),
            "severity": f.get("severity"),
            "episode": f.get("episode"),
            "channel": f.get("channel"),
            "camera": f.get("camera"),
            "signal": f.get("signal"),
            "message": f.get("message"),
        }
        for f in findings
    ]
    return {
        "dataset": dataset,
        "ok": True,
        "returncode": proc.returncode,
        "episodes_checked": data.get("episodes_checked"),
        "findings": compact,
    }


def compare_snapshots(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    """Return human-readable diff lines for every finding that differs between snapshots."""
    lines: list[str] = []
    old_map = {r["dataset"]: r for r in old.get("results", [])}
    new_map = {r["dataset"]: r for r in new.get("results", [])}
    for ds in sorted(set(old_map) | set(new_map)):
        ro = old_map.get(ds)
        rn = new_map.get(ds)
        if ro is None:
            lines.append(f"+ DATASET {ds}: {len(rn.get('findings', []))} findings (new)")
            continue
        if rn is None:
            lines.append(f"- DATASET {ds}: removed")
            continue
        if ro.get("ok") != rn.get("ok"):
            lines.append(f"~ DATASET {ds}: ok {ro.get('ok')} -> {rn.get('ok')} ({rn.get('error', '')})")
        co = Counter(_finding_key(f) for f in ro.get("findings", []))
        cn = Counter(_finding_key(f) for f in rn.get("findings", []))
        for k in sorted(set(co) | set(cn)):
            if co[k] != cn[k]:
                code, sev, ep, ch, sig = k
                loc = f"ep={ep}" if ep is not None else "dataset"
                if ch:
                    loc += f" {ch}"
                if sig:
                    loc += f" ({sig})"
                delta = cn[k] - co[k]
                sign = "+" if delta > 0 else ""
                lines.append(f"  {ds} | {code} [{sev}] {loc}: {co[k]} -> {cn[k]} ({sign}{delta})")
    return lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Lampic false-alarm sweep across pinned public datasets.")
    ap.add_argument("--snapshot", help="Run sweep and write JSON snapshot to this path.")
    ap.add_argument("--compare", nargs=2, metavar=("OLD_JSON", "NEW_JSON"), help="Compare two snapshot JSON files.")
    ap.add_argument("--max-episodes", type=int, default=5, help="Episodes per dataset (default: 5).")
    ap.add_argument("--timeout", type=int, default=120, help="Per-dataset timeout in seconds (default: 120).")
    ap.add_argument("--datasets", nargs="*", help="Optional subset of datasets to run.")
    args = ap.parse_args(argv)

    if args.compare:
        with open(args.compare[0], encoding="utf-8") as f:
            old = json.load(f)
        with open(args.compare[1], encoding="utf-8") as f:
            new = json.load(f)
        diffs = compare_snapshots(old, new)
        if not diffs:
            print("No differences in findings.")
            return 0
        print(f"{len(diffs)} finding difference(s):")
        for line in diffs:
            print(line)
        return 1

    datasets = args.datasets or SWEEP_DATASETS
    results = []
    for i, ds in enumerate(datasets, 1):
        print(f"[{i}/{len(datasets)}] {ds} ...", flush=True)
        res = run_one(ds, args.max_episodes, args.timeout)
        status = f"ok ({len(res['findings'])} findings)" if res["ok"] else f"ERROR: {res.get('error', '')}"
        print(f"    -> {status}", flush=True)
        results.append(res)

    payload = {"max_episodes": args.max_episodes, "results": results}
    if args.snapshot:
        with open(args.snapshot, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"Wrote snapshot to {args.snapshot}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
