"""Single-file HTML shift report written at the end of an lampic watch session."""

from __future__ import annotations

import html

from .. import _json
from .supervisor import LiveSupervisor

CSS = """
*{box-sizing:border-box}body{margin:0;font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
color:#111827;background:#f6f7f9}main{max-width:1100px;margin:0 auto;padding:28px 20px 60px}
h1{font-size:24px;margin:0 0 4px}h2{font-size:17px;margin:28px 0 10px}
.muted{color:#6b7280}.mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12.5px}
.badge{display:inline-block;padding:2px 9px;border-radius:999px;font-weight:600;font-size:12px}
.pass{background:#dcfce7;color:#166534}.warn{background:#fef3c7;color:#92400e}.fail{background:#fee2e2;color:#991b1b}
.keep{background:#e0f2fe;color:#075985}.re-record{background:#fef3c7;color:#92400e}.discard{background:#f3f4f6;color:#374151}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px;margin:18px 0}
.kpi{background:#fff;border:1px solid #e5e7eb;border-radius:10px;padding:12px 14px}.kpi b{display:block;font-size:22px}
.yield-bar{height:12px;background:#e5e7eb;border-radius:999px;overflow:hidden;margin:10px 0 6px}
.yield-fill{height:100%;background:#16a34a}
table{width:100%;border-collapse:collapse;background:#fff;border:1px solid #e5e7eb;border-radius:10px;overflow:hidden}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid #f0f1f3;vertical-align:top}th{background:#f9fafb;font-weight:600;font-size:13px}
"""


def _e(v) -> str:
    return html.escape(str(v))


def render_shift_html(stats: dict) -> str:
    yield_pct = stats["yield_pct"]
    cause_rows = []
    for c in stats["ranked_causes"]:
        cause_rows.append(
            f"<tr><td class='mono'>{_e(c['code'])}</td><td>{c['count']}</td>"
            f"<td>{c['pct']}%</td><td>{_e(c['example'])}</td></tr>"
        )
    ep_rows = []
    for ep in stats["episodes"]:
        ep_rows.append(
            f"<tr><td class='mono'>{ep['episode']}"
            f"{' · ' + _e(ep['label']) if ep.get('label') else ''}"
            f"{'' if ep.get('dataset_episode') is not None or ep['decision'] != 're-record' else ' · not saved'}</td>"
            f"<td>{ep['duration_s']:.1f} s</td>"
            f"<td><span class='badge {_e(ep['verdict'])}'>{_e(ep['verdict'].upper())}</span></td>"
            f"<td><span class='badge {_e(ep['decision'])}'>{_e(ep['decision'])}</span></td>"
            f"<td class='mono'>{ep['audit_s']:.2f} s</td>"
            f"<td>{_e(ep['reason'])}</td></tr>"
        )
    discard_html = ""
    if stats.get("delete_discarded_command"):
        ids = ", ".join(str(i) for i in stats.get("discarded_dataset_episodes", []))
        folder = stats["delete_discarded_in"]
        where = f"open a terminal in {_e(folder)} and run" if folder else "run"
        discard_html = (
            "<h2>Discarded Episodes</h2>"
            f"<p>Saved to the dataset but marked discard: episode {_e(ids)}. They are still in the dataset. For a copy without "
            f"them in {_e(stats['delete_discarded_to'])}, {where}:</p>"
            f"<pre class='mono' style='white-space:pre-wrap;background:#fff;border:1px solid #e5e7eb;border-radius:10px;padding:10px'>"
            f"{_e(stats['delete_discarded_command'])}</pre>"
        )
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Shift Report · {_e(stats['source'])}</title>
<style>{CSS}</style></head><body><main>
<h1>Teleop Shift Report</h1>
<div class="muted mono">{_e(stats['source'])} · lampic {_e(stats['tool_version'])} · {_e(stats['started_utc'])} → {_e(stats['finished_utc'])}</div>
<div class="kpis">
  <div class="kpi"><b>{stats['usable_minutes']:.2f} / {stats['total_minutes']:.2f} min</b>usable vs total ({yield_pct}% yield)</div>
  <div class="kpi"><b>{stats['episodes_recorded']}</b>episodes recorded</div>
  <div class="kpi"><b>{stats['episodes_kept']}</b>kept</div>
  <div class="kpi"><b>{stats['episodes_rerecorded']}</b>re-recorded</div>
  <div class="kpi"><b>{stats['episodes_discarded']}</b>discarded</div>
  <div class="kpi"><b>{stats['median_audit_s']:.2f} s</b>median audit time</div>
</div>
<div class="yield-bar"><div class="yield-fill" style="width:{min(max(yield_pct, 0), 100)}%"></div></div>
<div class="muted">Shift yield = usable minutes (kept episodes without errors) / total recorded minutes.</div>
<h2>Failure Causes (Ranked)</h2>
{('<table><tr><th>Code</th><th>Episodes</th><th>Share</th><th>Example</th></tr>' + ''.join(cause_rows) + '</table>') if cause_rows else '<p class="muted">No warnings or failures during this shift.</p>'}
{discard_html}
<h2>Episode Log</h2>
{('<table><tr><th>Episode</th><th>Length</th><th>Verdict</th><th>Decision</th><th>Audit</th><th>Reason</th></tr>' + ''.join(ep_rows) + '</table>') if ep_rows else '<p class="muted">No episodes recorded.</p>'}
</main></body></html>"""


def write_shift_report(supervisor: LiveSupervisor, html_path: str, json_path: str | None = None) -> dict:
    stats = supervisor.shift_stats()
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(render_shift_html(stats))
    if json_path:
        _json.write(stats, json_path)
    return stats
