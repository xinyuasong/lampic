"""Batch audit summary report (summary.html and summary.json)."""
from __future__ import annotations

import datetime
import html
import os
import re
from typing import Any

from .. import __version__, _json

CSS = """
*{box-sizing:border-box}body{margin:0;font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
color:#111827;background:#f6f7f9}main{max-width:1100px;margin:0 auto;padding:28px 20px 60px}
h1{font-size:24px;margin:0 0 6px}.muted{color:#6b7280}
.mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12.5px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:10px;margin:18px 0}
.kpi{background:#fff;border:1px solid #e5e7eb;border-radius:10px;padding:12px 14px}.kpi b{display:block;font-size:22px}
table{width:100%;border-collapse:collapse;background:#fff;border:1px solid #e5e7eb;border-radius:10px;overflow:hidden}
th,td{text-align:left;padding:9px 12px;border-bottom:1px solid #f0f1f3;vertical-align:top}
th{background:#f9fafb;font-weight:600;font-size:13px}
.badge{display:inline-block;padding:2px 9px;border-radius:999px;font-weight:600;font-size:12px}
.pass{background:#dcfce7;color:#166534}.fail{background:#fee2e2;color:#991b1b}.err{background:#f3f4f6;color:#374151}
a{color:#2563eb;text-decoration:none}a:hover{text-decoration:underline}
"""


def _e(s: Any) -> str:
    return html.escape(str(s))


def slug_for_source(source: str, used: set[str]) -> str:
    """A folder name for SOURCE that isn't in USED yet. Macs and Windows take `Cup` and `cup` for one folder."""
    s = source.rstrip("/\\")
    base = os.path.basename(os.path.abspath(s)) or "dataset" if os.path.exists(source) else s.replace("/", "__")
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("_") or "dataset"
    cand = slug
    n = 2
    while cand.casefold() in used:
        cand = f"{slug}_{n}"
        n += 1
    used.add(cand.casefold())
    return cand


def build_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    worst_rc = max((int(r["exit_code"]) for r in rows), default=0)
    return {
        "tool_version": __version__,
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "exit_code": worst_rc,
        "totals": {
            "datasets": len(rows),
            "passed": sum(1 for r in rows if r["exit_code"] == 0),
            "failed": sum(1 for r in rows if r["exit_code"] == 1),
            "errors": sum(1 for r in rows if r["exit_code"] >= 2),
            "kept": sum(int(r.get("kept") or 0) for r in rows),
            "held": sum(int(r.get("held") or 0) for r in rows),
            "not_checked_episodes": sum(int(r.get("not_checked_episodes") or 0) for r in rows),
        },
        "datasets": rows,
    }


def render_html(doc: dict[str, Any]) -> str:
    t = doc["totals"]
    trs = []
    for r in doc["datasets"]:
        rc = int(r["exit_code"])
        cls = "pass" if rc == 0 else ("fail" if rc == 1 else "err")
        verdict = "PASS" if rc == 0 else ("FAIL" if rc == 1 else "ERROR")
        nc_parts = []
        if r.get("not_checked_episodes"):
            nc_parts.append(f"cameras of {r['not_checked_episodes']} ep")
        if r.get("not_checked_checks"):
            nc_parts.append(", ".join(r["not_checked_checks"]))
        nc_txt = "; ".join(nc_parts) if nc_parts else "0"
        link = f'<a href="{_e(r["report"])}">autopsy.html</a>' if r.get("report") else '<span class="muted">none</span>'
        trs.append(
            f"<tr>"
            f'<td class="mono">{_e(r["source"])}</td>'
            f'<td><span class="badge {cls}">{verdict}</span></td>'
            f'<td>{r["kept"]}</td>'
            f'<td>{r["held"]}</td>'
            f'<td>{_e(nc_txt)}</td>'
            f"<td>{link}</td>"
            f"</tr>"
        )
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Lampic Batch Audit Summary</title>
<style>{CSS}</style></head><body><main>
<h1>Batch Audit Summary</h1>
<div class="muted mono">{t['datasets']} datasets · lampic {_e(doc['tool_version'])} · {_e(doc['created_utc'])}</div>
<div class="kpis">
<div class="kpi"><b>{t['datasets']}</b>datasets</div>
<div class="kpi"><b>{t['passed']}</b>passed</div>
<div class="kpi"><b>{t['failed']}</b>failed</div>
<div class="kpi"><b>{t['kept']}</b>episodes kept</div>
<div class="kpi"><b>{t['held']}</b>episodes held</div>
</div>
<table>
<thead><tr><th>Dataset</th><th>Verdict</th><th>Kept</th><th>Held</th><th>Not checked</th><th>Report</th></tr></thead>
<tbody>{''.join(trs)}</tbody>
</table>
</main></body></html>"""


def write(rows: list[dict[str, Any]], out_dir: str) -> dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    doc = build_summary(rows)
    _json.write(doc, os.path.join(out_dir, "summary.json"))
    with open(os.path.join(out_dir, "summary.html"), "w", encoding="utf-8") as f:
        f.write(render_html(doc))
    return doc
