#!/usr/bin/env python3
"""Run the Lampic regression matrix (tools/regression/matrix.yaml)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import pty
import re
import select
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import yaml
from setup_checkouts import DEFAULT_CACHE, setup_all

MATRIX_PATH = Path(__file__).resolve().parent / "matrix.yaml"
VERDICT_PREFIXES = (
    "OK",
    "GRIPPER ",
    "CANNOT TELL",
    "PASS",
    "WARN",
    "FAIL",
    "lampic",
)


def _has_video_extra() -> bool:
    return (
        importlib.util.find_spec("av") is not None
        and importlib.util.find_spec("cv2") is not None
    )


def _run_pty(
    cmd: list[str], cwd: Path, answer: str, env: dict[str, str], timeout: float
) -> tuple[int, str, float]:
    master, slave = pty.openpty()
    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        stdin=slave,
        stdout=slave,
        stderr=slave,
        env=env,
        close_fds=True,
    )
    os.close(slave)
    chunks: list[bytes] = []
    sent = False
    while time.monotonic() - t0 < timeout:
        ready, _, _ = select.select([master], [], [], 0.2)
        if ready:
            try:
                data = os.read(master, 4096)
                if not data:
                    break
                chunks.append(data)
                joined = b"".join(chunks)
                if not sent and (
                    b"Number:" in joined or b"[y/n]" in joined.lower()
                ):
                    time.sleep(0.1)
                    os.write(master, (answer + "\n").encode("utf-8"))
                    sent = True
            except OSError:
                break
        if proc.poll() is not None:
            while True:
                r2, _, _ = select.select([master], [], [], 0.1)
                if not r2:
                    break
                try:
                    data = os.read(master, 4096)
                    if not data:
                        break
                    chunks.append(data)
                except OSError:
                    break
            break
    if proc.poll() is None:
        remaining = max(0.0, timeout - (time.monotonic() - t0))
        try:
            proc.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            chunks.append(b"\n[TIMEOUT]")
    elapsed = time.monotonic() - t0
    os.close(master)
    return int(proc.returncode or 0), b"".join(chunks).decode("utf-8", "replace"), elapsed


def _run_plain(
    cmd: list[str], cwd: Path, env: dict[str, str], timeout: float
) -> tuple[int, str, float]:
    t0 = time.monotonic()
    try:
        res = subprocess.run(
            cmd,
            check=False,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
            text=True,
            timeout=timeout,
        )
        return res.returncode, res.stdout, time.monotonic() - t0
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout if isinstance(exc.stdout, str) else ""
        return 124, out + "\n[TIMEOUT]", time.monotonic() - t0


def _first_verdict_line(output: str) -> str:
    lines = [ln.strip() for ln in output.splitlines() if ln.strip()]
    for ln in lines:
        if any(ln.startswith(p) for p in VERDICT_PREFIXES):
            if ln.startswith("lampic: camera checks skipped"):
                continue
            return ln
    return lines[0] if lines else "(no output)"


def _parse_quarantine(out_dir: Path) -> tuple[set[int] | None, set[str]]:
    qpath = out_dir / "quarantine.json"
    if not qpath.exists():
        return None, set()
    data = json.loads(qpath.read_text(encoding="utf-8"))
    keep_out: set[int] = {int(x) for x in data.get("quarantine_episodes", [])}
    codes: set[str] = set()

    for f in data.get("dataset_findings", []):
        if isinstance(f, dict) and f.get("code"):
            codes.add(str(f["code"]))

    episodes = data.get("episodes", [])
    if isinstance(episodes, dict):
        episodes = list(episodes.values())
    for ep in episodes:
        if not isinstance(ep, dict):
            continue
        verdict = str(ep.get("verdict", "")).upper()
        ep_idx = ep.get("episode", ep.get("index"))
        if verdict in {"FAIL", "QUARANTINE", "DROP", "KEEP_OUT"} and ep_idx is not None:
            keep_out.add(int(ep_idx))
        for f in ep.get("findings", []):
            if isinstance(f, dict) and f.get("code"):
                codes.add(str(f["code"]))
    return keep_out, codes


def _eval_row(
    row: dict[str, Any],
    cache_dir: Path,
    offline: bool,
    timeout: float,
) -> tuple[str, int, str, float, list[str]]:
    if row.get("requires_video") and not _has_video_extra():
        return "SKIP", 0, "requires lampic[video]", 0.0, []

    cwd = cache_dir / str(row["cwd"])
    if not cwd.exists():
        return "FAIL", -1, f"missing checkout dir: {cwd}", 0.0, [f"missing cwd {cwd}"]

    runs_dir = str(MATRIX_PATH.parent / "runs")
    is_report = bool(row["command"] and str(row["command"][0]) == "report")
    is_audit = bool(row["command"] and str(row["command"][0]) == "audit")
    is_diff = bool(row["command"] and str(row["command"][0]) == "diff-runs")
    env = os.environ.copy()
    if offline:
        env["HF_HUB_OFFLINE"] = "1"

    tmp_ctx = tempfile.TemporaryDirectory(prefix="lampic-reg-") if (is_audit or is_diff or is_report) else None
    out_dir = Path(tmp_ctx.name) if tmp_ctx else None
    audit_dir = (out_dir / "audit_in") if (is_report and out_dir is not None) else None
    report_out = (out_dir / "report.html") if (is_report and out_dir is not None) else None

    if is_report and row.get("pre_command") and audit_dir is not None:
        pre_exp = [
            str(arg).replace("{runs}", runs_dir).replace("{audit_out}", str(audit_dir))
            for arg in row["pre_command"]
        ]
        pre_cmd = [sys.executable, "-m", "lampic", *pre_exp]
        if "--out" not in pre_cmd:
            pre_cmd.extend(["--out", str(audit_dir)])
        _run_plain(pre_cmd, cwd, env, timeout)

    expanded = [
        str(arg)
        .replace("{runs}", runs_dir)
        .replace("{audit_out}", str(audit_dir or ""))
        .replace("{out}", str(report_out or out_dir or ""))
        for arg in row["command"]
    ]
    cmd = [sys.executable, "-m", "lampic", *expanded]
    if (is_audit or is_diff) and out_dir is not None and "--out" not in cmd:
        cmd.extend(["--out", str(out_dir)])
    if is_report and report_out is not None and "--out" not in cmd:
        cmd.extend(["--out", str(report_out)])

    try:
        stdin_spec = str(row.get("stdin", "none"))
        if stdin_spec.startswith("tty:"):
            answer = stdin_spec.split(":", 1)[1]
            rc, output, elapsed = _run_pty(cmd, cwd, answer, env, timeout)
        else:
            rc, output, elapsed = _run_plain(cmd, cwd, env, timeout)

        if offline and (
            "LocalEntryNotFoundError" in output
            or "Cannot find the requested files in the cached path" in output
            or "OfflineModeIsEnabled" in output
            or "Cannot reach https://huggingface.co" in output
        ):
            return "SKIP", rc, "not cached (--offline)", elapsed, []

        reasons: list[str] = []
        exp_exit = row.get("expected_exit")
        if exp_exit is not None and rc != int(exp_exit):
            reasons.append(f"exit {rc} != expected {exp_exit}")

        verdict_line = _first_verdict_line(output)
        exp_prefix = row.get("expected_verdict_prefix")
        if exp_prefix and not verdict_line.startswith(exp_prefix):
            reasons.append(
                f"first verdict line {verdict_line!r} does not start with {exp_prefix!r}"
            )

        for needle in row.get("expected_contains", []) or []:
            if needle not in output:
                reasons.append(f"missing substring {needle!r}")

        for needle in row.get("expected_not_contains", []) or []:
            if needle in output:
                reasons.append(f"unexpected substring {needle!r}")

        if is_audit and out_dir is not None:
            keep_out, codes = _parse_quarantine(out_dir)
            if "expected_keep_out" in row and row["expected_keep_out"] is not None:
                exp_set = {int(x) for x in row["expected_keep_out"]}
                if keep_out is None:
                    reasons.append("quarantine.json not written")
                elif keep_out != exp_set:
                    reasons.append(
                        f"keep_out {sorted(keep_out)} != expected {sorted(exp_set)}"
                    )
            for code in row.get("expected_finding_codes", []) or []:
                if code not in codes and code not in output:
                    reasons.append(f"missing finding code {code!r}")

        if is_diff and out_dir is not None and rc in (0, 1):
            from lampic.diff_runs import BANNED_WORDS, FOOTER_TEXT

            html_path = out_dir / "report.html"
            json_path = out_dir / "diff.json"
            if not html_path.is_file() or not json_path.is_file():
                reasons.append("diff-runs did not write report.html and diff.json")
            else:
                html_txt = html_path.read_text(encoding="utf-8")
                json_txt = json_path.read_text(encoding="utf-8")
                if len(html_txt.encode("utf-8")) >= 5 * 1024 * 1024:
                    reasons.append("report.html exceeds 5 MB")
                if FOOTER_TEXT not in html_txt:
                    reasons.append("missing verbatim footer in report.html")
                html_no_footer = html_txt.replace(FOOTER_TEXT, "")
                for w in BANNED_WORDS:
                    pat = re.compile(r"\b" + re.escape(w) + r"\b", re.IGNORECASE)
                    if pat.search(html_no_footer) or pat.search(json_txt):
                        reasons.append(f"banned word {w!r} found in diff report")
                for attr in re.findall(r'(?:src|href)\s*=\s*["\']([^"\']*)["\']', html_txt, re.IGNORECASE):
                    if "http" in attr.lower():
                        reasons.append(f"network URL in HTML src/href: {attr}")

        if is_report and report_out is not None and rc == 0:
            if not report_out.is_file():
                reasons.append("report did not write report.html")
            else:
                html_txt = report_out.read_text(encoding="utf-8")
                for needle in row.get("expected_report_contains", []) or []:
                    if needle not in html_txt:
                        reasons.append(f"missing report HTML substring {needle!r}")
                for needle in row.get("expected_report_not_contains", []) or []:
                    if needle in html_txt:
                        reasons.append(f"unexpected report HTML substring {needle!r}")
                for attr in re.findall(r'(?:src|href)\s*=\s*["\']([^"\']*)["\']', html_txt, re.IGNORECASE):
                    if "http" in attr.lower():
                        reasons.append(f"network URL in report HTML src/href: {attr}")

        if reasons:
            if row.get("known_unreproduced"):
                return (
                    "KNOWN",
                    rc,
                    f"{verdict_line} ({row['known_unreproduced']})",
                    elapsed,
                    reasons,
                )
            return "FAIL", rc, verdict_line, elapsed, reasons
        return "PASS", rc, verdict_line, elapsed, []
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Lampic regression matrix.")
    parser.add_argument("--matrix", type=Path, default=MATRIX_PATH)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--only", type=str, default="", help="Comma-separated row IDs")
    parser.add_argument("--group", type=str, default="", help="Comma-separated groups (4a,4b,4c)")
    parser.add_argument("--offline", action="store_true", help="Skip rows requiring uncached downloads")
    parser.add_argument("--setup", action="store_true", help="Ensure checkouts exist before running")
    parser.add_argument("--timeout", type=float, default=180.0, help="Per-row timeout in seconds")
    args = parser.parse_args()

    if args.setup or not (args.cache_dir / "openvla").exists():
        setup_all(args.cache_dir)

    data = yaml.safe_load(args.matrix.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = data["rows"]

    only_ids = {s.strip() for s in args.only.split(",") if s.strip()}
    groups = {s.strip() for s in args.group.split(",") if s.strip()}
    if only_ids:
        rows = [r for r in rows if r["id"] in only_ids]
    if groups:
        rows = [r for r in rows if str(r.get("group", "")) in groups]

    counts = {"PASS": 0, "FAIL": 0, "SKIP": 0, "KNOWN": 0}
    failures: list[tuple[str, list[str]]] = []
    t_start = time.monotonic()

    for row in rows:
        status, rc, verdict, elapsed, reasons = _eval_row(
            row, args.cache_dir, args.offline, args.timeout
        )
        counts[status] += 1
        short_verdict = verdict if len(verdict) <= 88 else verdict[:85] + "..."
        print(
            f"{status:<5} {row['id']:<28} rc={rc:<3} {elapsed:6.2f}s  {short_verdict}",
            flush=True,
        )
        if status == "FAIL":
            for reason in reasons:
                print(f"      -> {reason}", flush=True)
            failures.append((row["id"], reasons))

    total_time = time.monotonic() - t_start
    print(
        f"\nSUMMARY: {len(rows)} rows | "
        f"{counts['PASS']} passed, {counts['FAIL']} failed, "
        f"{counts['KNOWN']} known_unreproduced, {counts['SKIP']} skipped "
        f"({total_time:.1f}s)"
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
