"""Buyer-facing acceptance report generated from an audit output folder (single or batch)."""
from __future__ import annotations

import datetime
import html
import json
import math
import os
import re
from pathlib import Path
from typing import Any

from .. import __version__
from .._paths import stays_below
from .html_report import group_holds
from .quarantine import without_camera_check

WORDMARK_SVG = (
    '<svg class="wm" viewBox="0 0 2788 948" role="img" aria-label="lampic">'
    '<path d="M0 94.9L122 30V748H0Z"/>'
    '<path d="M407.6 756.7L374.7 754.0L347.9 748.7L324.6 740.7L314.0 735.7L299.2 727.0L290.0 720.4L277.2 709.3'
    'L269.4 701.1L258.6 687.6L248.9 672.5L243.1 661.7L233.1 637.9L227.0 618.2L223.6 604.1L219.4 581.1L217.3 564.3'
    'L215.1 536.2L214.3 514.1L214.3 447.9L216.4 406.6L218.2 389.1L222.0 365.4L228.9 337.0L233.1 324.1L240.4 306.0'
    'L248.9 289.5L258.6 274.4L273.2 256.7L285.6 245.1L304.0 231.9L319.2 223.7L335.9 217.0L354.2 211.7L382.1 207.1'
    'L418.2 205.1L654.0 205.0L654.0 757.0ZM419.6 652.5L462.0 653.0L475.7 651.7L488.8 647.7L500.9 641.2L511.5 632.5'
    'L516.1 627.4L523.7 616.0L529.0 603.3L531.7 589.9L532.0 379.0L530.7 365.3L529.0 358.7L523.7 346.0L516.1 334.6'
    'L511.5 329.5L500.9 320.8L495.0 317.3L482.3 312.0L468.9 309.3L428.3 309.1L409.1 310.9L400.1 313.2L392.1 316.5'
    'L384.7 320.7L378.0 325.8L371.9 331.8L364.5 341.2L358.0 352.3L353.8 361.6L348.9 375.6L345.9 387.2L340.8 418.6'
    'L339.2 440.4L338.5 468.7L338.7 508.8L339.9 532.9L342.0 553.1L345.0 570.7L348.9 586.4L353.8 600.4L359.6 612.6'
    'L368.1 625.7L375.9 634.3L384.7 641.3L394.7 646.7L406.0 650.5Z"/>'
    '<path d="M1064.0 474.0L1062.2 428.1L1060.0 408.9L1056.0 387.5L1051.8 372.2L1045.5 355.3L1037.8 341.0L1030.8 331.3'
    'L1021.0 321.6L1012.2 315.8L1002.4 311.8L991.3 309.5L971.9 309.2L960.2 311.0L950.1 314.6L939.0 321.6L931.0 329.2'
    'L923.8 338.4L917.4 349.3L911.8 361.8L907.1 375.9L903.1 391.6L898.3 423.1L896.7 444.0L896.0 469.2L896.0 748.0'
    'L774.0 748.0L774.0 214.0L896.0 214.3L911.4 210.3L931.4 207.1L955.3 205.3L980.0 205.0L1004.7 205.3L1028.6 207.1'
    'L1048.6 210.3L1066.3 215.0L1082.4 221.1L1097.1 228.8L1110.6 237.9L1125.0 250.4L1139.4 237.9L1157.6 226.1'
    'L1178.2 216.9L1201.4 210.3L1221.4 207.1L1245.3 205.3L1284.8 205.1L1318.6 207.1L1332.2 209.0L1350.6 213.3'
    'L1361.8 216.9L1377.5 223.5L1387.1 228.8L1400.6 237.9L1409.0 244.7L1420.6 256.2L1431.0 269.2L1440.4 283.6'
    'L1448.7 299.5L1453.6 310.9L1460.1 329.3L1465.5 349.4L1472.0 387.5L1475.0 423.8L1475.9 458.9L1476.0 748.0'
    'L1354.0 748.0L1354.0 469.2L1353.3 444.0L1351.2 418.2L1348.6 400.0L1345.0 383.5L1340.7 368.7L1335.5 355.3'
    'L1329.5 343.6L1322.7 333.6L1315.1 325.2L1306.7 318.5L1299.9 314.6L1292.4 311.8L1284.3 309.9L1274.6 309.1'
    'L1261.9 309.2L1252.9 310.4L1245.0 312.6L1237.8 315.8L1231.1 320.0L1224.9 325.2L1213.8 338.4L1209.0 346.4'
    'L1203.2 358.5L1196.0 379.7L1192.3 395.8L1189.4 413.5L1187.4 433.2L1186.3 455.7L1186.0 748.0L1064.0 748.0Z"/>'
    '<path d="M1690.0 948.0L1568.0 883.1L1568.0 205.0L1803.8 205.1L1839.9 207.1L1867.8 211.7L1886.1 217.0L1908.0 226.3'
    'L1927.5 238.2L1944.8 252.7L1960.0 269.8L1973.1 289.5L1984.1 311.8L1991.0 330.4L1998.4 357.9L2002.6 380.9'
    'L2006.3 415.9L2007.7 447.9L2007.9 500.8L2006.3 546.1L2002.6 581.1L1996.8 611.2L1991.0 631.6L1984.1 650.2'
    'L1976.0 667.2L1963.4 687.6L1948.8 705.3L1936.4 716.9L1918.0 730.1L1902.8 738.3L1886.1 745.0L1867.8 750.3'
    'L1847.3 754.0L1832.0 755.7L1803.8 756.9L1690.0 757.0ZM1690.0 583.0L1691.3 596.7L1695.3 609.8L1701.8 621.9'
    'L1705.9 627.4L1715.6 637.1L1727.0 644.7L1739.7 650.0L1746.3 651.7L1760.0 653.0L1798.4 652.8L1809.6 651.7'
    'L1821.9 648.8L1832.4 644.2L1844.0 636.2L1853.9 625.7L1862.4 612.6L1869.5 597.0L1875.1 578.8L1879.4 557.7'
    'L1881.7 538.3L1883.3 508.8L1883.5 468.7L1882.8 440.4L1881.2 418.6L1878.6 399.8L1875.1 383.2L1870.7 368.4'
    'L1865.4 355.3L1857.5 341.2L1850.1 331.8L1841.8 324.0L1832.4 317.8L1819.0 312.3L1802.4 309.5L1760.0 309.0'
    'L1746.3 310.3L1733.2 314.3L1721.1 320.8L1710.5 329.5L1701.8 340.1L1698.3 346.0L1693.0 358.7L1690.3 372.1'
    'L1690.0 379.0Z"/>'
    '<g transform="translate(2095.4 748) skewX(-14)"><rect x="0" y="-534" width="122" height="534"/>'
    '<rect x="0" y="-697" width="122" height="122"/></g>'
    '<path d="M2642.4 756.9L2609.9 755.7L2580.7 751.7L2555.9 745.0L2534.0 735.7L2514.5 723.8L2497.2 709.3L2489.3 701.1'
    'L2478.5 687.6L2465.9 667.2L2455.4 644.1L2447.0 618.2L2440.6 589.0L2437.2 564.3L2434.6 525.7L2434.0 461.2'
    'L2435.0 425.8L2438.2 389.1L2442.0 365.4L2448.9 337.0L2455.4 317.9L2465.9 294.8L2475.2 279.3L2489.3 260.9'
    'L2505.6 245.1L2519.1 235.0L2539.2 223.7L2555.9 217.0L2574.2 211.7L2594.6 208.0L2618.4 205.8L2654.0 205.0'
    'L2689.6 205.8L2713.3 208.0L2727.2 210.3L2746.1 215.1L2763.3 221.3L2774.6 226.6L2739.5 367.2L2730.6 349.9'
    'L2720.6 336.3L2709.2 325.4L2696.2 317.2L2681.5 311.8L2663.9 309.2L2640.1 309.5L2623.4 312.7L2611.7 317.2'
    'L2598.7 325.4L2589.5 333.9L2579.2 347.0L2570.5 362.6L2563.3 380.7L2557.8 401.4L2554.5 419.8L2552.3 440.4'
    'L2551.2 464.4L2551.2 497.6L2552.8 527.0L2555.2 546.9L2559.8 569.2L2564.6 585.1L2572.1 602.7L2581.2 617.9'
    'L2589.5 628.1L2601.2 638.5L2611.7 644.8L2623.4 649.3L2636.5 652.1L2648.3 652.9L2668.4 652.4Z"/></svg>'
)

CSS = """
:root{
  color-scheme:light dark;
  --paper:light-dark(#faf9f5,#141c13);
  --ink:light-dark(#141413,#ece7da);
  --mute:light-dark(#5e5d59,#b3aea2);
  --line:light-dark(#e3e0d5,#2c3428);
  --card:light-dark(#f0eee6,#1b2519);
  --act:light-dark(#34502c,#9fbd8f);
  --forest:#1f2c1d;
  --ffg:#efeadb;
  --fmute:rgba(239,234,219,.74);
  --bad:#b93b26;
  --warn:#b36b19;
  --ok:#3e6b35;
}
*{box-sizing:border-box}
html,body{margin:0;padding:0;background:var(--paper);color:var(--ink)}
body{font:15px/1.55 ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;-webkit-font-smoothing:antialiased}
main{max-width:980px;margin:0 auto;padding:34px 24px 64px}
header.top{display:flex;justify-content:space-between;align-items:flex-end;gap:16px;padding-bottom:18px;border-bottom:1px solid var(--line)}
.brand{display:flex;align-items:baseline;gap:14px}
.wm{height:24px;width:auto;fill:var(--ink);display:block}
.doc-kind{font-size:13px;letter-spacing:.04em;text-transform:uppercase;color:var(--mute);font-weight:600}
.doc-date{font-size:13px;color:var(--mute);font-family:ui-monospace,SFMono-Regular,Menlo,monospace;text-align:right}
dl.meta{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px 18px;margin:16px 0 24px;padding:0}
dl.meta div{min-width:0}
dl.meta dt{font-size:11.5px;text-transform:uppercase;letter-spacing:.05em;color:var(--mute);margin:0 0 2px}
dl.meta dd{margin:0;font-size:13.5px;font-weight:500;overflow-wrap:anywhere}
.mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12.5px}
section.verdict{background:var(--forest);color:var(--ffg);border-radius:14px;padding:28px 28px 24px;margin-bottom:28px}
.verdict .kicker{font-size:11.5px;letter-spacing:.08em;text-transform:uppercase;color:var(--fmute);font-weight:600;margin-bottom:8px}
.verdict h1{font:500 32px/1.15 Georgia,"Times New Roman",serif;margin:0 0 10px;color:var(--ffg)}
.verdict p.lead{margin:0 0 20px;color:var(--fmute);max-width:74ch;font-size:15px}
.figs{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin-bottom:18px}
.fig{background:rgba(255,255,255,.06);border:1px solid rgba(239,234,219,.14);border-radius:10px;padding:12px 14px}
.fig b{display:block;font:500 26px/1.1 Georgia,"Times New Roman",serif;color:var(--ffg);margin-bottom:3px}
.fig span{font-size:12.5px;color:var(--fmute)}
.batch-wrap{margin-top:6px}
.batch-label{display:flex;justify-content:space-between;font-size:11.5px;color:var(--fmute);margin-bottom:6px}
.batch{display:flex;gap:2px;height:14px;border-radius:4px;overflow:hidden;background:rgba(255,255,255,.08)}
.batch i{display:block;flex:1 1 0;min-width:2px;height:100%;font-style:normal}
.batch i.ok{background:#6e9b61}
.batch i.warn{background:#d4973b}
.batch i.hold{background:#d45b44}
.hero-frame{margin:18px 0 0;background:rgba(0,0,0,.22);border:1px solid rgba(239,234,219,.16);border-radius:10px;padding:12px;display:flex;gap:16px;align-items:center}
.hero-frame figure{margin:0;flex:0 0 auto}
.hero-frame img{width:220px;max-width:100%;height:auto;border-radius:6px;display:block}
.hero-frame .thumb-wrap{position:relative;display:inline-block;width:220px}
.hero-frame .thumb-wrap img{width:100%;height:auto}
.hero-frame .hero-cap{font-size:13px;color:var(--fmute)}
.hero-frame .hero-cap strong{display:block;color:var(--ffg);margin-bottom:4px;font-size:14px}
h2{font:500 22px/1.25 Georgia,"Times New Roman",serif;margin:32px 0 12px;padding-bottom:6px;border-bottom:1px solid var(--line)}
h3{font-size:16px;margin:0 0 6px}
.sec-note{color:var(--mute);margin:-4px 0 14px;font-size:14px}
.held{background:var(--card);border:1px solid var(--line);border-left:4px solid var(--bad);border-radius:10px;padding:16px 18px;margin:12px 0}
.held-head{display:flex;justify-content:space-between;align-items:baseline;gap:12px;flex-wrap:wrap;margin-bottom:6px}
.held-eps{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12.5px;color:var(--bad);font-weight:600}
.held ul{margin:6px 0 10px;padding-left:18px}
.held li{margin:3px 0;font-size:14px}
.strip{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;margin-top:10px}
.strip figure{margin:0;background:var(--paper);border:1px solid var(--line);border-radius:7px;padding:6px}
.strip .thumb-wrap{position:relative;display:block;width:100%}
.strip img{width:100%;height:auto;border-radius:4px;display:block}
.strip figcaption{font-size:11.5px;color:var(--mute);margin-top:4px;line-height:1.3}
.det-ov{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
.two{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin-top:10px}
.panel{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px 18px}
.panel h3{font-size:15px;margin:0 0 10px}
.trim-row{display:grid;grid-template-columns:56px 1fr 56px;gap:8px;align-items:center;margin:7px 0;font-size:13.5px}
.trim-bar{height:8px;background:var(--line);border-radius:99px;overflow:hidden}
.trim-bar span{display:block;height:100%;background:var(--warn);border-radius:99px}
.trim-detail{grid-column:1 / -1;font-size:12.5px;color:var(--mute);margin:-3px 0 4px}
.note-list{margin:0;padding-left:18px;font-size:13.5px}
.note-list li{margin:5px 0}
ol.fix{margin:10px 0 0;padding-left:20px}
ol.fix li{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:11px 14px;margin:8px 0;font-size:14px}
.sev{display:inline-block;font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.05em;padding:1px 7px;border-radius:999px;margin-right:6px;vertical-align:1px}
.sev.err{background:rgba(185,59,38,.14);color:var(--bad)}
.sev.warn{background:rgba(179,107,25,.15);color:var(--warn)}
.cost{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;margin-top:10px}
.cost-card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px 18px}
.cost-card .tag{display:inline-block;font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.05em;padding:2px 8px;border-radius:999px;background:var(--line);color:var(--mute);margin-bottom:8px}
.cost-card b{display:block;font:500 24px/1.15 Georgia,"Times New Roman",serif;margin-bottom:6px}
.cost-card p{margin:0;font-size:13px;color:var(--mute)}
.cost-empty{background:var(--card);border:1px dashed var(--line);border-radius:10px;padding:16px 18px;font-size:14px;color:var(--mute)}
.limits ul,ul.checks{margin:8px 0 0;padding-left:18px;font-size:13.5px}
.limits li,ul.checks li{margin:4px 0}
table.batch-tbl{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden;margin-top:10px;font-size:13.5px}
table.batch-tbl th,table.batch-tbl td{text-align:left;padding:9px 12px;border-bottom:1px solid var(--line);vertical-align:top}
table.batch-tbl th{font-size:12px;text-transform:uppercase;letter-spacing:.04em;color:var(--mute)}
.badge{display:inline-block;padding:2px 8px;border-radius:999px;font-size:11.5px;font-weight:700}
.badge.pass{background:rgba(62,107,53,.16);color:var(--ok)}
.badge.fail{background:rgba(185,59,38,.15);color:var(--bad)}
.badge.err{background:var(--line);color:var(--mute)}
.ds-block{margin-top:34px;padding-top:20px;border-top:2px solid var(--line)}
.ds-block-head{display:flex;justify-content:space-between;align-items:baseline;gap:12px;flex-wrap:wrap}
a{color:var(--act);text-decoration:none}
a:hover{text-decoration:underline}
.muted{color:var(--mute)}
footer{margin-top:40px;padding-top:14px;border-top:1px solid var(--line);font-size:12.5px;color:var(--mute)}
@media (max-width:760px){
  .figs,.two,.cost,.strip{grid-template-columns:1fr 1fr}
  .hero-frame{flex-direction:column;align-items:flex-start}
}
@media (max-width:520px){
  .figs,.two,.cost,.strip{grid-template-columns:1fr}
}
@page{size:A4;margin:0}
@media print{
  html,body{background:#faf9f5!important;color:#141413;-webkit-print-color-adjust:exact;print-color-adjust:exact}
  body{padding:12mm;-webkit-box-decoration-break:clone;box-decoration-break:clone}
  main{max-width:none;padding:0}
  section.verdict{-webkit-print-color-adjust:exact;print-color-adjust:exact}
  .held,.panel,.cost-card{break-inside:avoid}
}
"""

NOTHING_READ = "the audit read no episodes, so there is nothing to accept or hold back"
_TRIM_CODES = {"idle.leading", "idle.trailing"}  # the codes checks/stats.py writes
_SCOPE_LIMITS = [
    "Task success quality (whether the robot actually finished the task)",
    "Operator yield or per-collector error rates",
    "Duplicate or near-duplicate episodes across separate batches",
    "Hardware camera latency below the frame-rate correlation limit",
    "Force, torque, tactile, or audio streams",
]


def _e(s: Any) -> str:
    return html.escape(str(s))


def _fmt_money(v: float) -> str:
    if v >= 100:
        return f"${v:,.0f}"
    return f"${v:,.2f}"


def _fmt_pct(num: int, den: int) -> str:
    if den <= 0:
        return "0%"
    pct = 100.0 * num / den
    if pct == 0 or pct >= 10:
        return f"{pct:.0f}%"
    return f"{pct:.1f}%"


def _rebuild_figure(fig: str) -> str | None:
    import html as _html
    m = re.search(r'src="data:image/(jpeg|png|webp);base64,([A-Za-z0-9+/=]+)"', fig)
    if not m:
        return None
    c = re.search(r"<figcaption>(.*?)</figcaption>", fig, re.DOTALL)
    cap = _html.escape(_html.unescape(re.sub(r"<[^>]*>", "", c.group(1))) if c else "")
    return (f'<figure><img alt="{cap}" src="data:image/{m.group(1)};base64,{m.group(2)}">'
            f"<figcaption>{cap}</figcaption></figure>")


def _extract_autopsy_frames(autopsy_path: str) -> dict[int, list[str]]:
    """Extract per-episode <figure>...</figure> thumbnails from autopsy.html."""
    if not os.path.isfile(autopsy_path):
        return {}
    try:
        with open(autopsy_path, encoding="utf-8") as fh:
            raw = fh.read()
    except OSError:
        return {}
    out: dict[int, list[str]] = {}
    parts = re.split(r'(?=<div class="card [qw]" id="ep\d+">)', raw)
    for part in parts:
        m = re.match(r'<div class="card [qw]" id="ep(\d+)">', part)
        if not m:
            continue
        ep = int(m.group(1))
        # Prefer evidence thumbnails before <details> filmstrip; fall back to filmstrip if none.
        before_details = part.split("<details", 1)[0]
        figs = re.findall(r"<figure>.*?</figure>", before_details, re.DOTALL)
        if not figs:
            figs = re.findall(r"<figure>.*?</figure>", part, re.DOTALL)
        # The audit folder can come from someone else, so nothing is pasted back as HTML: each thumbnail is
        # rebuilt from its base64 picture and its caption text only.
        clean = [r for r in (_rebuild_figure(f) for f in figs) if r]
        if clean:
            out[ep] = clean
    return out


def _parse_seconds(msg: str) -> float | None:
    m = re.search(r"(\d+(?:\.\d+)?)\s*s\b", msg)
    if m:
        return float(m.group(1))
    return None


def _episode_findings_map(doc: dict[str, Any]) -> dict[int, list[dict[str, Any]]]:
    ep_map: dict[int, list[dict[str, Any]]] = {}
    for k, v in (doc.get("episodes") or {}).items():
        try:
            ei = int(k)
        except (TypeError, ValueError):
            continue
        if isinstance(v, dict):
            ep_map[ei] = list(v.get("findings") or [])
    return ep_map


def _held_and_warned(doc: dict[str, Any]) -> tuple[set[int], set[int]]:
    """The episodes to hold back, and the ones to accept with a note. An audit run with --fail-on warn holds both."""
    q = {int(x) for x in doc.get("quarantine_episodes") or []}
    w = {int(x) for x in doc.get("warn_episodes") or []} - q
    return (q | w, set()) if (doc.get("summary") or {}).get("fail_on") == "warn" else (q, w)


def _headline(total: int, held: int, problems: int, where: str = "") -> str:
    """The verdict in one line. PROBLEMS are the ones of the whole dataset that made the audit fail: accepting its
    episodes only makes sense once they are fixed."""
    after = f" after fixing {problems} problem{'s' if problems != 1 else ''} of the whole dataset" if problems else ""
    if held == 0:
        return f"Accept all {total} episodes{where}{after}."
    return f"Accept {total - held} of {total} episodes{where}{after}. Hold back {held}."


def _render_batch_bar(doc: dict[str, Any]) -> str:
    q_set, w_set = _held_and_warned(doc)
    ep_ids = sorted({int(x) for x in doc.get("clean_episodes") or []} | q_set | w_set)
    if not ep_ids:
        return ""
    # Cap individual bars at 150 so the bar stays legible on large batches
    step = max(1, len(ep_ids) // 150)
    cells = []
    for i in range(0, len(ep_ids), step):
        chunk = ep_ids[i : i + step]
        if any(e in q_set for e in chunk):
            cls = "hold"
            label = f"ep {chunk[0]}: hold back"
        elif any(e in w_set for e in chunk):
            cls = "warn"
            label = f"ep {chunk[0]}: warn/trim"
        else:
            cls = "ok"
            label = f"ep {chunk[0]}: accept"
        cells.append(f'<i class="{cls}" title="{_e(label)}"></i>')
    return (
        '<div class="batch-wrap">'
        f'<div class="batch-label"><span>Episode order ({ep_ids[0]}–{ep_ids[-1]})</span>'
        '<span>green = accept · amber = trim / note · red = hold back</span></div>'
        f'<div class="batch">{"".join(cells)}</div></div>'
    )


def _render_cost_section(
    total_eps: int,
    held_eps: int,
    trim_eps: int,
    fix_count: int,
    gpu_cost_per_hour: float | None,
    run_hours: float | None,
) -> str:
    held_pct = _fmt_pct(held_eps, total_eps)
    if gpu_cost_per_hour is None or run_hours is None:
        return (
            "<h2>Training cost impact</h2>"
            '<div class="cost-empty">'
            f"<strong>Cost estimate not computed.</strong> This batch holds back {held_eps} of {total_eps} "
            f"episodes ({held_pct}) and flags {trim_eps} for idle-end trimming. "
            "Pass <code>--gpu-cost-per-hour</code> and <code>--run-hours</code> to estimate training and rerun "
            "cost from your own GPU rate and run length."
            "</div>"
        )
    run_cost = gpu_cost_per_hour * run_hours
    held_share_cost = run_cost * (held_eps / total_eps) if total_eps > 0 else 0.0
    return (
        "<h2>Training cost impact</h2>"
        '<p class="sec-note">The dollar figures are estimates calculated only from '
        f"<code>--gpu-cost-per-hour={gpu_cost_per_hour:g}</code> and "
        f"<code>--run-hours={run_hours:g}</code>. No model was trained on this data, so this report "
        "cannot say how much the held-back episodes would have hurt one.</p>"
        '<div class="cost">'
        '<div class="cost-card">'
        '<span class="tag">measured from audit</span>'
        f"<b>{held_eps} / {total_eps} ({held_pct})</b>"
        f"<p>Episodes held back ({trim_eps} more flagged for idle-end trimming).</p>"
        "</div>"
        '<div class="cost-card">'
        '<span class="tag">estimate from flags</span>'
        f"<b>{_e(_fmt_money(run_cost))} a rerun</b>"
        f"<p>One training run ({_e(_fmt_money(gpu_cost_per_hour))}/hr × {run_hours:g} hr): what it costs "
        "to train again if a data problem is found after training.</p>"
        "</div>"
        '<div class="cost-card">'
        '<span class="tag">estimate from flags</span>'
        f"<b>{_e(_fmt_money(held_share_cost))}</b>"
        f"<p>The share of one run spent on the held-back episodes ({held_pct} of the episodes × the run cost).</p>"
        "</div>"
        "</div>"
    )


def _target_text(doc: dict[str, Any]) -> str:
    t = doc.get("target")
    if not t:
        return "no model named (audit run without --target)"
    if not t.get("label"):
        return str(t.get("key"))
    way = "bigger = open" if t.get("higher_is_open") else "bigger = closed"
    return f"{t['label']} conventions (gripper {t['lo']:g} to {t['hi']:g}, {way})"


def _render_dataset_sections(
    doc: dict[str, Any],
    frames_by_ep: dict[int, list[str]],
    *,
    heading_level: str = "h2",
) -> dict[str, Any]:
    """Render the hold cards, trim/notes, fixes, and not-checked sections for one dataset."""
    s = doc.get("summary") or {}
    total = int(s.get("episodes_checked") or 0)
    q_ids, w_ids = (sorted(x) for x in _held_and_warned(doc))
    kept = max(0, total - len(q_ids))
    ep_map = _episode_findings_map(doc)
    ds_findings = [f for f in (doc.get("dataset_findings") or []) if f.get("severity") in ("error", "warn")]
    blocking = [f for f in ds_findings if f["severity"] == "error" or s.get("fail_on") == "warn"]
    blind = without_camera_check(doc)      # accepted or not, nobody looked at their video
    blind_kept = [i for i in blind if i not in set(q_ids)]

    # 1. Grouped hold cards
    groups = group_holds(q_ids, ep_map)
    held_cards = []
    hero_html = ""
    for heading, ep_ids in groups:
        ep_ids_sorted = sorted(ep_ids)
        ep_list = ", ".join(str(i) for i in ep_ids_sorted)
        reasons = []
        seen_msgs: set[str] = set()
        group_figs: list[str] = []
        for ei in ep_ids_sorted:
            errs = [f for f in ep_map.get(ei, []) if f.get("severity") == "error"] or ep_map.get(ei, [])
            for f in errs:
                msg = str(f.get("message") or f.get("code") or "")
                key = f"{ei}:{msg}"
                if msg and key not in seen_msgs:
                    seen_msgs.add(key)
                    reasons.append(f"<li><strong>Ep {ei}:</strong> {_e(msg)}</li>")
            if ei in frames_by_ep:
                for fig in frames_by_ep[ei]:
                    if len(group_figs) < 4:
                        group_figs.append(fig)
                    if not hero_html:
                        hero_html = (
                            '<div class="hero-frame">'
                            f"{fig}"
                            '<div class="hero-cap">'
                            f"<strong>Held episode {ei} — {_e(heading)}</strong>"
                            f"{_e(errs[0].get('message', '') if errs else '')}"
                            "</div></div>"
                        )
        strip_html = (
            f'<div class="strip">{"".join(group_figs)}</div>'
            if group_figs
            else '<p class="muted" style="margin:6px 0 0;font-size:13px">No camera frames for these episodes in this audit (run the audit with --full-video to include every episode).</p>'
        )
        held_cards.append(
            '<div class="held">'
            '<div class="held-head">'
            f"<h3>{_e(heading)}</h3>"
            f'<span class="held-eps">{len(ep_ids_sorted)} ep: {_e(ep_list)}</span>'
            "</div>"
            f"<ul>{''.join(reasons[:8])}"
            f"{f'<li class=muted>...and {len(reasons) - 8} more in quarantine.json</li>' if len(reasons) > 8 else ''}</ul>"
            f"{strip_html}"
            "</div>"
        )

    # 2. Trim list (idle warnings) & Worth a look (other warnings)
    trim_items: list[tuple[int, float, str]] = []
    other_warns: list[str] = []
    for ei in w_ids:
        for f in ep_map.get(ei, []):
            if f.get("severity") != "warn":
                continue
            code = str(f.get("code") or "")
            msg = str(f.get("message") or code)
            if code in _TRIM_CODES:
                v = f.get("value")
                secs = float(v) if isinstance(v, (int, float)) else (_parse_seconds(msg) or 1.0)
                trim_items.append((ei, secs, msg))
            else:
                other_warns.append(f"<li><strong>Ep {ei}:</strong> {_e(msg)}</li>")
    trim_ep_count = len({ei for ei, _, _ in trim_items})
    max_sec = max((sec for _, sec, _ in trim_items), default=1.0) or 1.0
    trim_rows = []
    for ei, secs, msg in sorted(trim_items, key=lambda x: (-x[1], x[0]))[:15]:
        pct = min(100.0, max(8.0, 100.0 * secs / max_sec))
        trim_rows.append(
            '<div class="trim-row">'
            f'<span class="mono">Ep {ei}</span>'
            f'<div class="trim-bar"><span style="width:{pct:.0f}%"></span></div>'
            f'<span class="mono" style="text-align:right">{secs:.1f} s</span>'
            f'<div class="trim-detail">{_e(msg)}</div>'
            "</div>"
        )
    trim_html = "".join(trim_rows) if trim_rows else '<p class="muted" style="margin:0;font-size:13.5px">No episodes flagged for idle-end trimming.</p>'
    if len(trim_items) > 15:
        trim_html += f'<p class="muted" style="font-size:12.5px;margin:8px 0 0">+{len(trim_items) - 15} more in quarantine.json</p>'
    other_html = (
        f'<ul class="note-list">{"".join(other_warns[:12])}'
        f"{f'<li class=muted>...and {len(other_warns) - 12} more in quarantine.json</li>' if len(other_warns) > 12 else ''}</ul>"
        if other_warns
        else '<p class="muted" style="margin:0;font-size:13.5px">No other episode warnings.</p>'
    )

    # 3. Fix before training (dataset-level findings)
    fix_items = []
    for f in sorted(ds_findings, key=lambda x: x.get("severity") != "error"):
        sev = "err" if f.get("severity") == "error" else "warn"
        sev_label = "Error" if sev == "err" else "Warning"
        fix_items.append(
            f'<li><span class="sev {sev}">{sev_label}</span>'
            f'<span class="mono">{_e(f.get("code", ""))}</span> — {_e(f.get("message", ""))}</li>'
        )
    fix_html = (
        f'<ol class="fix">{"".join(fix_items)}</ol>'
        if fix_items
        else '<p class="muted" style="font-size:14px">No dataset-level fixes required.</p>'
    )

    # 4. Not checked & Checks run
    checks = s.get("checks") or {}
    not_run = [c.get("label") or k for k, c in checks.items() if not c.get("ran")]
    ran_items = []
    for k, c in checks.items():
        if c.get("ran"):
            lbl = c.get("label") or k
            ce = int(c.get("episodes_error") or 0)
            cw = int(c.get("episodes_warn") or 0)
            df = int(c.get("dataset_findings") or 0)
            ran_items.append(f"<li><strong>{_e(lbl)}</strong> — {ce} held, {cw} warned, {df} dataset-level</li>")

    not_checked_lis = [f"<li><strong>{_e(lbl)}</strong> — not checked in this run</li>" for lbl in not_run]
    if blind:
        which = ", ".join(str(i) for i in blind_kept[:40]) + (
            f" and {len(blind_kept) - 40} more" if len(blind_kept) > 40 else "")
        not_checked_lis.append(
            f"<li><strong>Camera video of {len(blind)} episodes</strong> — checked on {total - len(blind)} of {total} "
            f"episodes (run the audit with <code>--full-video</code> to check them all)."
            + (f" Accepted without a camera check: {which}" if which else "") + "</li>")
    if not doc.get("target"):
        not_checked_lis.append("<li><strong>Gripper convention against your model</strong> — "
                               "the audit was run without <code>--target</code></li>")
    not_checked_lis.extend(f"<li>{_e(item)}</li>" for item in _SCOPE_LIMITS)

    h = heading_level
    body = (
        f"<{h}>Hold back — {len(q_ids)} {'episode' if len(q_ids) == 1 else 'episodes'}</{h}>"
        + ("".join(held_cards) if held_cards else '<p class="muted" style="font-size:14px">No episodes held back.</p>')
        + f"<{h}>Trim and notes</{h}>"
        + '<div class="two">'
        + f'<div class="panel"><h3>Trim idle ends ({trim_ep_count})</h3>{trim_html}</div>'
        + f'<div class="panel"><h3>Worth a look ({len(other_warns)})</h3>{other_html}</div>'
        + "</div>"
        + f"<{h}>Fix before training ({len(ds_findings)})</{h}>"
        + fix_html
    )
    limits_html = (
        f"<{h}>Not checked</{h}>"
        '<div class="two">'
        f'<div class="panel limits"><h3>Not checked in this report</h3><ul>{"".join(not_checked_lis)}</ul></div>'
        f'<div class="panel"><h3>Checks run ({len(ran_items)})</h3>'
        + (f'<ul class="checks">{"".join(ran_items)}</ul>' if ran_items else '<p class="muted">None recorded.</p>')
        + "</div></div>"
    )
    return {
        "total": total,
        "kept": kept,
        "held": len(q_ids),
        "trim_eps": trim_ep_count,
        "fixes": len(ds_findings),
        "blocking": len(blocking),
        "blind": len(blind),
        "not_run": not_run + ([f"cameras of {len(blind)} episodes"] if blind else []),
        "hero_html": hero_html,
        "body_html": body,
        "limits_html": limits_html,
        "groups": groups,
    }


def render_single(
    doc: dict[str, Any],
    frames_by_ep: dict[int, list[str]],
    *,
    gpu_cost_per_hour: float | None = None,
    run_hours: float | None = None,
) -> str:
    if not (doc.get("summary") or {}).get("episodes_checked"):
        raise ValueError(NOTHING_READ + (f": {doc['error']}" if doc.get("error") else ""))
    sec = _render_dataset_sections(doc, frames_by_ep, heading_level="h2")
    total, kept, held = sec["total"], sec["kept"], sec["held"]
    source = str(doc.get("source") or "dataset")
    fmt = f"{doc.get('format') or ''} {doc.get('dataset_version') or ''}".strip() or "not recorded"
    fps = doc.get("fps")
    fps_str = f"{fps:g} fps" if isinstance(fps, (int, float)) else "not recorded"
    robot = str(doc.get("robot_type") or "not recorded")
    created = str(doc.get("created_utc") or datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    ver = str(doc.get("tool_version") or __version__)

    headline = _headline(total, held, sec["blocking"])

    lead_parts = []
    if sec["groups"]:
        top_reasons = "; ".join(f"{h.lower()} ({len(eps)})" for h, eps in sec["groups"][:3])
        lead_parts.append(f"Held back for: {top_reasons}.")
    else:
        lead_parts.append("No episode-level errors found in the checks that ran.")
    if sec["fixes"]:
        lead_parts.append(f"{sec['fixes']} dataset-level {'item' if sec['fixes'] == 1 else 'items'} to fix before training.")
    in_source = (doc.get("summary") or {}).get("episodes_in_source")
    if in_source and in_source > total:
        lead_parts.append(f"The source has {in_source} episodes; the other {in_source - total} were not checked.")
    if sec["blind"]:
        lead_parts.append(f"Camera video was checked on {total - sec['blind']} of {total} episodes.")

    cost_html = _render_cost_section(total, held, sec["trim_eps"], sec["fixes"], gpu_cost_per_hour, run_hours)

    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Acceptance Report · {_e(source)}</title>
<style>{CSS}</style></head><body><main>
<header class="top">
  <div class="brand">{WORDMARK_SVG}<span class="doc-kind">Acceptance report</span></div>
  <div class="doc-date">lampic {_e(ver)}<br>{_e(created)}</div>
</header>
<dl class="meta">
  <div><dt>Dataset</dt><dd class="mono">{_e(source)}</dd></div>
  <div><dt>Format &amp; rate</dt><dd>{_e(fmt)} · {_e(fps_str)}</dd></div>
  <div><dt>Robot</dt><dd>{_e(robot)}</dd></div>
  <div><dt>Episodes checked</dt><dd>{total}</dd></div>
  <div><dt>Checked against</dt><dd>{_e(_target_text(doc))}</dd></div>
</dl>
<section class="verdict">
  <div class="kicker">Verdict</div>
  <h1>{_e(headline)}</h1>
  <p class="lead">{_e(" ".join(lead_parts))}</p>
  <div class="figs">
    <div class="fig"><b>{kept}</b><span>Accept ({_fmt_pct(kept, total)})</span></div>
    <div class="fig"><b>{held}</b><span>Hold back ({_fmt_pct(held, total)})</span></div>
    <div class="fig"><b>{sec['trim_eps']}</b><span>Trim idle ends</span></div>
    <div class="fig"><b>{sec['fixes']}</b><span>Fix before training</span></div>
  </div>
  {_render_batch_bar(doc)}
  {sec['hero_html']}
</section>
{sec['body_html']}
{cost_html}
{sec['limits_html']}
<footer>Generated by lampic {_e(__version__)} from {_e(source)} · {_e(created)}.</footer>
</main></body></html>"""


def render_batch(
    summary: dict[str, Any],
    batch_dir: str,
    *,
    gpu_cost_per_hour: float | None = None,
    run_hours: float | None = None,
) -> str:
    rows = list(summary.get("datasets") or [])
    created = str(summary.get("created_utc") or datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    ver = str(summary.get("tool_version") or __version__)

    total_eps = 0
    total_kept = 0
    total_held = 0
    total_trim = 0
    total_fixes = 0
    total_blocking = 0
    total_blind = 0
    table_rows = []
    dataset_blocks = []

    for r in rows:
        slug = str(r.get("slug") or "dataset")
        src = str(r.get("source") or slug)
        rc = int(r.get("exit_code") or 0)
        # the folder may come from someone else: no file outside it may end up in the report
        q_path, a_path = (os.path.join(batch_dir, rel) if isinstance(rel, str) and stays_below(rel) else ""
                          for rel in (r.get("quarantine"), r.get("report")))

        cls = "pass" if rc == 0 else ("fail" if rc == 1 else "err")
        verdict = "ACCEPT" if rc == 0 else ("HOLD" if rc == 1 else "ERROR")

        if q_path and os.path.isfile(q_path):
            doc = json.loads(Path(q_path).read_text(encoding="utf-8"))
            frames = _extract_autopsy_frames(a_path) if a_path else {}
            sec = _render_dataset_sections(doc, frames, heading_level="h3")
            total_eps += sec["total"]
            total_kept += sec["kept"]
            total_held += sec["held"]
            total_trim += sec["trim_eps"]
            total_fixes += sec["fixes"]
            total_blocking += sec["blocking"]
            total_blind += sec["blind"]
            nc_txt = ", ".join(sec["not_run"]) if sec["not_run"] else "none"
            table_rows.append(
                f'<tr><td class="mono"><a href="#ds-{_e(slug)}">{_e(src)}</a></td>'
                f'<td><span class="badge {cls}">{verdict}</span></td>'
                f"<td>{sec['kept']}</td><td>{sec['held']}</td><td>{sec['trim_eps']}</td>"
                f"<td>{sec['fixes']}</td><td>{_e(nc_txt)}</td></tr>"
            )
            dataset_blocks.append(
                f'<section class="ds-block" id="ds-{_e(slug)}">'
                '<div class="ds-block-head">'
                f'<h2 style="margin:0;border:0;padding:0">{_e(src)}</h2>'
                f'<span class="badge {cls}">{sec["kept"]} accept · {sec["held"]} hold back</span>'
                "</div>"
                f'<p class="muted" style="margin:6px 0 0;font-size:13px">Checked against: {_e(_target_text(doc))}</p>'
                f"{_render_batch_bar(doc)}"
                f"{sec['body_html']}"
                f"{sec['limits_html']}"
                "</section>"
            )
        else:
            err_msg = str(r.get("error") or "could not be read")
            table_rows.append(
                f'<tr><td class="mono">{_e(src)}</td>'
                f'<td><span class="badge err">ERROR</span></td>'
                f'<td colspan="5" class="muted">{_e(err_msg)}</td></tr>'
            )

    n_ds = len(rows)
    n_read = len(dataset_blocks)
    if not total_eps:
        raise ValueError(NOTHING_READ)
    headline = _headline(total_eps, total_held, total_blocking, f" across {n_read} dataset{'s' if n_read != 1 else ''}")

    lead_parts = [f"{n_read} of {n_ds} datasets checked."]
    if n_read < n_ds:
        lead_parts.append(f"{n_ds - n_read} could not be read.")
    if total_blind:
        lead_parts.append(f"Camera video was checked on {total_eps - total_blind} of {total_eps} episodes.")

    cost_html = _render_cost_section(total_eps, total_held, total_trim, total_fixes, gpu_cost_per_hour, run_hours)

    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Batch Acceptance Report · {n_ds} datasets</title>
<style>{CSS}</style></head><body><main>
<header class="top">
  <div class="brand">{WORDMARK_SVG}<span class="doc-kind">Batch acceptance report</span></div>
  <div class="doc-date">lampic {_e(ver)}<br>{_e(created)}</div>
</header>
<dl class="meta">
  <div><dt>Batch folder</dt><dd class="mono">{_e(os.path.basename(os.path.abspath(batch_dir)) or batch_dir)}</dd></div>
  <div><dt>Datasets</dt><dd>{n_ds}</dd></div>
  <div><dt>Episodes checked</dt><dd>{total_eps}</dd></div>
  <div><dt>Worst status</dt><dd>{'PASS' if int(summary.get('exit_code') or 0) == 0 else ('HOLD' if int(summary.get('exit_code') or 0) == 1 else 'ERROR')}</dd></div>
</dl>
<section class="verdict">
  <div class="kicker">Batch verdict</div>
  <h1>{_e(headline)}</h1>
  <p class="lead">{_e(" ".join(lead_parts))}</p>
  <div class="figs">
    <div class="fig"><b>{total_kept}</b><span>Accept ({_fmt_pct(total_kept, total_eps)})</span></div>
    <div class="fig"><b>{total_held}</b><span>Hold back ({_fmt_pct(total_held, total_eps)})</span></div>
    <div class="fig"><b>{total_trim}</b><span>Trim idle ends</span></div>
    <div class="fig"><b>{total_fixes}</b><span>Fix before training</span></div>
  </div>
</section>
<h2>Datasets in this batch</h2>
<table class="batch-tbl">
  <thead><tr><th>Dataset</th><th>Verdict</th><th>Accept</th><th>Hold</th><th>Trim</th><th>Fixes</th><th>Not checked</th></tr></thead>
  <tbody>{''.join(table_rows)}</tbody>
</table>
{cost_html}
{''.join(dataset_blocks)}
<footer>Generated by lampic {_e(__version__)} from batch audit ({n_ds} datasets) · {_e(created)}.</footer>
</main></body></html>"""


def _newest_audit(folder: str) -> tuple[str, dict[str, Any]] | None:
    """The audit in FOLDER: one dataset's quarantine.json or a batch's summary.json. A folder that was used for both
    holds both files, and the newer one is meant."""
    docs = []
    for name in ("quarantine.json", "summary.json"):
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            doc = json.loads(Path(path).read_text(encoding="utf-8"))
            docs.append((str(doc.get("created_utc") or ""), os.path.getmtime(path), name, doc))
    return max(docs, key=lambda d: d[:2])[2:] if docs else None


def generate_report(
    audit_out_dir: str,
    out_path: str,
    *,
    gpu_cost_per_hour: float | None = None,
    run_hours: float | None = None,
) -> dict[str, Any]:
    """Read an audit output directory (single or batch) and write a buyer-facing HTML acceptance report."""
    if not os.path.isdir(audit_out_dir):
        raise FileNotFoundError(f"audit output folder does not exist: {audit_out_dir}")
    for name, v in (("--gpu-cost-per-hour", gpu_cost_per_hour), ("--run-hours", run_hours)):
        if v is not None and not (math.isfinite(v) and v >= 0):
            raise ValueError(f"{name} must be a number, 0 or more")

    found = _newest_audit(audit_out_dir)
    if found is None:
        raise FileNotFoundError(
            f"no quarantine.json or summary.json found in {audit_out_dir} "
            "(run `lampic audit` first)"
        )
    name, doc = found
    if name == "summary.json":
        html_out = render_batch(doc, audit_out_dir, gpu_cost_per_hour=gpu_cost_per_hour, run_hours=run_hours)
        totals = doc.get("totals") or {}
        meta = {"mode": "batch", "datasets": len(doc.get("datasets") or []), "kept": int(totals.get("kept") or 0),
                "held": int(totals.get("held") or 0), "out": out_path}
    else:
        frames = _extract_autopsy_frames(os.path.join(audit_out_dir, "autopsy.html"))
        html_out = render_single(doc, frames, gpu_cost_per_hour=gpu_cost_per_hour, run_hours=run_hours)
        held = len(_held_and_warned(doc)[0])
        meta = {"mode": "single", "source": str(doc.get("source") or ""),
                "kept": int(doc["summary"]["episodes_checked"]) - held, "held": held, "out": out_path}

    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html_out)
    return meta
