"""The comparison as one self-contained page: no server, no outside links."""
from __future__ import annotations

from html import escape as esc
from typing import Any

from ..setupcheck.lerobot import _short_slot
from .row import DIFFERS, SAME

FOOTER_TEXT = (
    "A difference is a lead, not a cause. "
    "Rerun the bad setup with one setting changed back to confirm."
)


def _table(doc: dict[str, Any], rows: list[dict[str, Any]], first: str = "Setting", status: bool = True) -> str:
    """The rows that differ come first."""
    def tr(r: dict[str, Any]) -> str:
        st = r.get("status", "")
        cls = {DIFFERS: "status-diff", SAME: "status-same"}.get(st, "status-na")
        badge = f'<td><span class="badge {cls}">{esc(st)}</span></td>' if status else ""
        return (f'<tr class="{cls if status else ""}"><td><strong>{esc(r["setting"])}</strong></td><td>{esc(r["good"])}</td>'
                f'<td>{esc(r["bad"])}</td>{badge}<td class="src">{esc(r["source"])}</td></tr>')

    return (f'<table><thead><tr><th>{first}</th><th>Good ({esc(doc["good_name"])})</th><th>Bad ({esc(doc["bad_name"])})</th>'
            + ("<th>Status</th>" if status else "") + "<th>Where read from</th></tr></thead><tbody>"
            + "".join(map(tr, sorted(rows, key=lambda r: r.get("status") != DIFFERS))) + "</tbody></table>")


def _section(title: str, body: str) -> str:
    return f"<section><h2>{title}</h2>{body}</section>" if body else ""


def _difference(doc: dict[str, Any], r: dict[str, Any]) -> str:
    to_test = (f'<div class="to-test"><strong>To test it:</strong> <code>{esc(r["to_test"])}</code></div>'
               if r.get("to_test") else "")
    return (f'<div class="diff-card"><div class="diff-title">{esc(r["setting"])}</div>'
            f'<div class="diff-pair"><span><strong>Good ({esc(doc["good_name"])}):</strong> {esc(r["good"])}</span>'
            f'<span><strong>Bad ({esc(doc["bad_name"])}):</strong> {esc(r["bad"])}</span></div>{to_test}</div>')


def _camera(slot: str, good: dict[str, Any], bad: dict[str, Any]) -> str:
    def side(name: str, cam: dict[str, Any]) -> str:
        changing = "n/a" if cam.get("changing") is None else f"{cam['changing']:.2f}"
        pictures = "".join(f'<img src="{u}" alt="{name.lower()} {esc(_short_slot(slot))}">' for u in cam["frames"])
        return (f'<div class="cam-side"><div class="cam-meta"><strong>{name}:</strong> {esc(cam["source_key"])} '
                f'(changing={changing})</div><div class="strip">'
                + (pictures or f'<span class="na">{esc(cam.get("error") or "not available")}</span>') + "</div></div>")

    differs = " cam-diff" if good["source_key"] != bad["source_key"] else ""
    return (f'<div class="cam-slot{differs}"><h3>{esc(_short_slot(slot))}</h3>'
            f'<div class="cam-row">{side("Good", good)}{side("Bad", bad)}</div></div>')


def render(doc: dict[str, Any], cameras: dict[str, dict[str, dict[str, Any]]]) -> str:
    rows = doc["rows"]

    def part(section: str) -> str:
        some = [r for r in rows if r["section"] == section]
        return _table(doc, some) if some else ""

    differences = "\n".join(_difference(doc, r) for r in rows if r["status"] == DIFFERS)
    notes = "".join(f"<p>{esc(n)}</p>" for n in doc["notes"])
    kept = doc["bookkeeping_differences"]
    bookkeeping = (f'<details class="bookkeeping"><summary>Other differences (paths, logging) ({len(kept)})</summary>'
                   f'{_table(doc, kept, "Key", status=False)}</details>' if kept else "")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Lampic diff-runs: {esc(doc["good_name"])} vs {esc(doc["bad_name"])}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 24px auto; max-width: 1180px; color: #1a1d21; line-height: 1.45; padding: 0 16px; }}
  h1 {{ font-size: 1.6rem; margin: 0 0 4px; }}
  .sub {{ color: #555; margin: 0 0 18px; font-size: 0.95rem; }}
  h2 {{ font-size: 1.15rem; margin: 24px 0 10px; border-bottom: 1px solid #e2e6ea; padding-bottom: 4px; }}
  h3 {{ font-size: 1rem; margin: 0 0 8px; }}
  .diff-card {{ border-left: 4px solid #c92a2a; background: #fff5f5; padding: 12px 14px; margin: 10px 0; border-radius: 4px; }}
  .diff-title {{ font-weight: 700; margin-bottom: 6px; }}
  .diff-pair {{ display: flex; flex-direction: column; gap: 4px; font-size: 0.92rem; }}
  .to-test {{ margin-top: 8px; font-size: 0.9rem; background: #fff; padding: 6px 8px; border-radius: 3px; border: 1px solid #f1c0c0; word-break: break-all; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; margin-top: 8px; }}
  th, td {{ border: 1px solid #dee2e6; padding: 8px 10px; text-align: left; vertical-align: top; word-break: break-word; }}
  th {{ background: #f8f9fa; }}
  th, td:first-child {{ word-break: normal; min-width: 90px; }}
  tr.status-diff {{ background: #fff5f5; }}
  .badge {{ display: inline-block; white-space: nowrap; padding: 2px 7px; border-radius: 10px; font-weight: 600; font-size: 0.8rem; }}
  .badge.status-diff {{ background: #ffe3e3; color: #a61e1e; }}
  .badge.status-same {{ background: #e6fcf5; color: #087f5b; }}
  .badge.status-na {{ background: #f1f3f5; color: #495057; }}
  .src {{ color: #555; font-size: 0.82rem; }}
  .cam-slot {{ border: 1px solid #dee2e6; border-radius: 6px; padding: 12px; margin: 12px 0; }}
  .cam-diff {{ border-color: #c92a2a; background: #fff9f9; }}
  .cam-row {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
  .cam-meta {{ font-size: 0.86rem; margin-bottom: 6px; }}
  .strip {{ display: grid; grid-template-columns: repeat(6, 1fr); gap: 4px; }}
  .strip img {{ width: 100%; height: auto; border-radius: 3px; display: block; border: 1px solid #ced4da; }}
  .na {{ color: #666; font-size: 0.85rem; }}
  details.bookkeeping {{ margin-top: 18px; border: 1px solid #dee2e6; border-radius: 6px; padding: 10px 14px; background: #f8f9fa; }}
  details.bookkeeping summary {{ cursor: pointer; font-weight: 600; color: #495057; }}
  footer {{ margin-top: 28px; padding-top: 12px; border-top: 1px solid #dee2e6; color: #495057; font-size: 0.9rem; font-style: italic; }}
</style>
</head>
<body>
<h1>{esc(doc["headline"])}</h1>
<p class="sub">Good: <strong>{esc(doc["good_name"])}</strong> &nbsp;vs&nbsp; Bad: <strong>{esc(doc["bad_name"])}</strong> (stack: {esc(doc["stack"])})</p>
{_section("Notes", notes)}
{_section("Differences", differences or '<p class="none">No settings differ between the two runs.</p>')}
{_section("All settings", part("core"))}
{_section("Training and eval settings", part("training_eval"))}
{_section("Other settings in the config files", part("other_train_config"))}
{bookkeeping}
{_section("Camera feeds by input slot", "".join(_camera(s, c["good"], c["bad"]) for s, c in cameras.items()))}
<footer>{esc(FOOTER_TEXT)}</footer>
</body>
</html>
"""
