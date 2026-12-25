"""Single-file HTML Episode Autopsy: no external assets, images inlined as base64 JPEG."""

from __future__ import annotations

import base64
import html
import math

import numpy as np

from ..checks.integrity import filled_clock
from ..engine import CHECKS, AuditResult
from ..schema import ERROR, Finding

MAX_CARDS = 300
PALETTE = ["#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed", "#0891b2", "#db2777", "#4b5563"]

CSS = """
*{box-sizing:border-box}body{margin:0;font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
color:#111827;background:#f6f7f9}main{max-width:1180px;margin:0 auto;padding:28px 20px 60px}
h1{font-size:24px;margin:0 0 4px}h2{font-size:17px;margin:30px 0 10px}h3{font-size:15px;margin:0}
.muted{color:#6b7280}.mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12.5px}
.verdict{display:inline-block;padding:3px 10px;border-radius:999px;font-weight:600;font-size:13px}
.pass{background:#dcfce7;color:#166534}.fail{background:#fee2e2;color:#991b1b}.warnb{background:#fef3c7;color:#92400e}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:18px 0}
.kpi{background:#fff;border:1px solid #e5e7eb;border-radius:10px;padding:12px 14px}.kpi b{display:block;font-size:22px}
table{width:100%;border-collapse:collapse;background:#fff;border:1px solid #e5e7eb;border-radius:10px;overflow:hidden}
th,td{text-align:left;padding:7px 10px;border-bottom:1px solid #f0f1f3;vertical-align:top}th{background:#f9fafb;font-weight:600;font-size:13px}
.sev-error{color:#b91c1c;font-weight:600}.sev-warn{color:#b45309;font-weight:600}.sev-info{color:#6b7280}
.card{background:#fff;border:1px solid #e5e7eb;border-radius:12px;padding:14px 16px;margin:12px 0}
.card.q{border-left:4px solid #dc2626}.card.w{border-left:4px solid #d97706}
.card ul{margin:8px 0 6px;padding-left:18px}.thumbs{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0}
.thumbs figure{margin:0}.thumb-wrap{position:relative;display:inline-block;width:128px;height:96px}.thumbs img{width:128px;height:96px;border-radius:4px;border:1px solid #e5e7eb;display:block}.det-ov{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
.thumbs figcaption{font-size:11px;color:#6b7280}.legend span{margin-right:10px;font-size:12px}
details summary{cursor:pointer;color:#374151}svg text{font:10px sans-serif;fill:#6b7280}
.toc a{margin-right:8px}.hold-group{margin:22px 0 8px;padding-bottom:4px;border-bottom:1px solid #e5e7eb;font-size:15.5px}
"""


def _e(s) -> str:
    return html.escape(str(s))


def _det_index(detections: dict | None) -> dict[tuple[int, str], dict]:
    """Index ONLY flagged=True detector tracks by (episode, camera)."""
    idx: dict[tuple[int, str], dict] = {}
    if not isinstance(detections, dict):
        return idx
    for ep_scan in detections.get("episodes") or []:
        if not isinstance(ep_scan, dict):
            continue
        ei = ep_scan.get("episode")
        cam = ep_scan.get("camera")
        if ei is None or not cam:
            continue
        flagged = [t for t in (ep_scan.get("tracks") or []) if isinstance(t, dict) and t.get("flagged") is True]
        idx[(int(ei), str(cam))] = {
            "width": int(ep_scan.get("width") or 1),
            "height": int(ep_scan.get("height") or 1),
            "every": int(ep_scan.get("sampled_every") or 3),
            "tracks": flagged,
        }
    return idx


def _boxes_for_frame(scan: dict | None, frame: int | None) -> list[tuple[str, list[float]]]:
    if not scan or frame is None:
        return []
    tol = max(1, int(scan.get("every") or 3))
    out: list[tuple[str, list[float]]] = []
    for t in scan.get("tracks") or []:
        if not t.get("flagged"):
            continue
        frames = t.get("frames") or []
        boxes = t.get("boxes_xywh") or []
        if not frames or len(frames) != len(boxes):
            continue
        best_i = None
        best_d = tol + 1
        for k, fr in enumerate(frames):
            d = abs(int(fr) - int(frame))
            if d < best_d:
                best_d = d
                best_i = k
        if best_i is not None and best_d <= tol:
            out.append((str(t.get("label") or ""), [float(v) for v in boxes[best_i]]))
    return out


def _img(b: bytes, cap: str, scan: dict | None = None, frame: int | None = None) -> str:
    img_tag = f'<img alt="{_e(cap)}" src="data:image/jpeg;base64,{base64.b64encode(b).decode()}">'
    boxes = _boxes_for_frame(scan, frame)
    if boxes and scan:
        W, H = max(1, int(scan["width"])), max(1, int(scan["height"]))
        sw = max(2.0, min(W, H) * 0.008)
        fs = max(14.0, min(W, H) * 0.045)
        rects = []
        for lab, (x, y, w, h) in boxes:
            ty = max(fs + 2.0, y - 4.0)
            rects.append(
                f'<rect class="det-box" data-track-label="{_e(lab)}" x="{x:.1f}" y="{y:.1f}" '
                f'width="{w:.1f}" height="{h:.1f}" fill="none" stroke="#dc2626" stroke-width="{sw:.1f}"/>'
                f'<text x="{x:.1f}" y="{ty:.1f}" fill="#dc2626" font-size="{fs:.1f}" font-weight="700">{_e(lab)}</text>'
            )
        inner = (
            f'<div class="thumb-wrap">{img_tag}'
            f'<svg class="det-ov" viewBox="0 0 {W} {H}" preserveAspectRatio="none">{"".join(rects)}</svg></div>'
        )
    else:
        inner = img_tag
    return f"<figure>{inner}<figcaption>{_e(cap)}</figcaption></figure>"


def _plot(t: np.ndarray, series: list[tuple[str, np.ndarray, str, bool]], shade: list[tuple[float, float, str]],
          w: int = 520, h: int = 120) -> str:
    """Tiny SVG line chart. series = (name, y, colour, dashed)."""
    if not len(t):
        return ""
    step = max(1, len(t) // 400)
    tt = t[::step]
    ys = [np.asarray(y, dtype=float)[::step] for _, y, _, _ in series]
    allv = np.concatenate([y[np.isfinite(y)] for y in ys]) if ys else np.zeros(1)
    if not len(allv):
        allv = np.zeros(1)
    lo, hi = float(allv.min()), float(allv.max())
    if hi - lo < 1e-9:
        hi, lo = hi + 1, lo - 1
    t0, t1 = float(tt[0]), float(tt[-1]) if tt[-1] > tt[0] else float(tt[0]) + 1
    px = lambda x: 30 + (x - t0) / (t1 - t0) * (w - 36)  # noqa: E731
    py = lambda y: 6 + (hi - y) / (hi - lo) * (h - 20)  # noqa: E731
    parts = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}">']
    for a, b, col in shade:
        x0, x1 = px(a), max(px(b), px(a) + 2)
        parts.append(f'<rect x="{x0:.1f}" y="2" width="{x1 - x0:.1f}" height="{h - 14}" fill="{col}" opacity="0.18"/>')
    for (_name, _, col, dashed), y in zip(series, ys, strict=False):
        pts = []
        segs = []
        for x, v in zip(tt, y, strict=False):
            if math.isfinite(v):
                pts.append(f"{px(x):.1f},{py(v):.1f}")
            elif pts:
                segs.append(pts)
                pts = []
        if pts:
            segs.append(pts)
        for sg in segs:
            dash = ' stroke-dasharray="3 2"' if dashed else ""
            parts.append(f'<polyline fill="none" stroke="{col}" stroke-width="1.2"{dash} points="{" ".join(sg)}"/>')
    parts.append(f'<text x="2" y="12">{hi:.3g}</text><text x="2" y="{h - 14}">{lo:.3g}</text>')
    parts.append(f'<text x="30" y="{h - 2}">{t0:.1f}s</text><text x="{w - 34}" y="{h - 2}">{t1:.1f}s</text></svg>')
    return "".join(parts)


def _lag_chart(result: AuditResult) -> str:
    out = []
    cams = sorted({e.camera for e in result.lag})
    for cam in cams:
        es = [e for e in result.lag if e.camera == cam and e.lag_ms == e.lag_ms
              and e.corr >= result.thresholds.lag_min_corr]
        if not es:
            continue
        w, h = 900, 150
        lags = np.array([e.lag_ms for e in es])
        lo, hi = min(-100.0, lags.min() - 20), max(100.0, lags.max() + 20)
        n = len(es)
        med = float(np.median(lags))
        def py(v, _hi=hi, _lo=lo, _h=h):
            return 8 + (_hi - v) / (_hi - _lo) * (_h - 26)
        parts = [f'<div class="muted mono">{_e(cam)}: lag per episode (ms, positive = video late). Median {med:.0f} ms.</div>',
                 f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
                 f'<line x1="36" x2="{w}" y1="{py(0):.1f}" y2="{py(0):.1f}" stroke="#d1d5db"/>',
                 f'<line x1="36" x2="{w}" y1="{py(med):.1f}" y2="{py(med):.1f}" stroke="#2563eb" stroke-dasharray="4 3"/>',
                 f'<text x="2" y="{py(hi) + 8:.1f}">{hi:.0f}</text><text x="2" y="{py(lo):.1f}">{lo:.0f}</text>']
        lim = max(result.thresholds.lag_warn_ms, 1500.0 / result.dataset.fps)
        for k, e in enumerate(es):
            x = 40 + (k + 0.5) / n * (w - 46)
            col = "#dc2626" if abs(e.lag_ms - med) >= lim else "#6b7280"
            parts.append(f'<circle cx="{x:.1f}" cy="{py(e.lag_ms):.1f}" r="3" fill="{col}"><title>episode {e.episode}: {e.lag_ms:.0f} ms (r={e.corr:.2f})</title></circle>')
        parts.append("</svg>")
        out.append("".join(parts))
    return "".join(out)




# heading of a group of held episodes -> the findings that belong under it. A finding that isn't here goes under the
# name of its check, which says enough for a late camera.
_HEADINGS = {
    "Robot never moved": ("idle.dead_episode", "idle.command_ignored"),
    "Mostly waiting": ("idle.mostly_still",),
    "Something moved while robot was still": ("video.scene_change",),
    "Frames lost while recording": ("video.missing_frames", "video.dropped_frames"),
    "Torn camera frames": ("video.torn_frames",),
    "Broken or frozen camera video": ("video.black", "video.frozen", "video.decode_error", "video.no_frames",
                                      "video.timestamps_constant"),
    "Video doesn't match the episode": ("schema.video_overlap", "schema.video_span", "schema.missing_video_meta"),
    "Cameras swapped or misnamed": ("schema.camera_swap", "schema.camera_role_swap"),
    "Glitches and dropouts": ("spikes.glitch", "spikes.zero_dropout", "spikes.zero_frame"),
    "Missing or infinite values": ("integrity.nan_inf",),
    "Sensor stuck or dropped out": ("integrity.frozen_encoder", "integrity.hand_not_updating", "integrity.stuck_zero",
                                    "integrity.sensor_stuck"),
    "Joint readings froze, then jumped": ("integrity.froze_then_jumped",),
    "Picture and sensors drift apart": ("lag.slip", "lag.drift", "lag.timestamps"),
    "Hand tracking frozen or lost without a mark": ("integrity.hands_held", "integrity.hands_unmarked",
                                                    "integrity.pose_held"),
    "Sensor log empty or unreadable": ("integrity.sensor_empty", "integrity.sensor_unreadable"),
    "One arm's joints stopped updating while the arm moves or should move": ("integrity.arm_stopped_updating",),
    "One arm's joints stopped updating": ("integrity.arm_frozen",),
    "Copies of another episode": ("integrity.duplicate_episode",),
    "Inverted joint or gripper sign": ("sign.inverted", "gripper.polarity_flip"),
    "Commands recorded late": ("sign.command_lag",),
    "Mixed gripper scale": ("gripper.scale_mixed",),
    "Gripper needs a transform for this model": ("gripper.convention_mismatch",),
    "Joints swapped": ("schema.key_swap",),
    "Broken timestamps": ("schema.timestamp_invalid", "schema.timestamp_order", "schema.bad_fps"),
    "Missing or unreadable files": ("schema.missing_file", "schema.unreadable_file", "schema.unreadable_episode",
                                    "schema.shard_cut_off", "schema.bad_path"),
    "No commands or joint readings": ("schema.missing_signal",),
    "No commands or joint readings for part of the episode": ("schema.rows_before_command", "schema.topic_stops_early"),
    "Empty or very short": ("schema.no_rows", "schema.empty_episode", "schema.too_short", "schema.no_such_episode"),
    "Columns missing or of another shape": ("schema.missing_column", "schema.bad_column", "schema.shape_mismatch"),
    "Episode list doesn't match the data": ("schema.length_mismatch", "schema.index_range", "schema.frame_index",
                                            "schema.episode_count", "schema.duplicate_episode_meta"),
    "Activity labels that don't match the recording": ("schema.labels_stop_early", "schema.labels_past_end",
                                                       "schema.labels_order"),
    "Normalisation stats missing or broken": ("flat.missing_stats", "flat.nonfinite_stats"),
}
_HOLD_HEADINGS = {code: heading for heading, codes in _HEADINGS.items() for code in codes}

_CHECK_LABELS = dict(CHECKS)


# the same checks, named for video recordings from a person's camera (fmt "webdataset")
_WORN_LABELS = {"schema": "Broken files or mislabelled recordings", "lag": "Camera late vs gyroscope"}


def hold_heading(code: str, check: str = "", worn: bool = False) -> str:
    if code in _HOLD_HEADINGS:
        return _HOLD_HEADINGS[code]
    if worn and check in _WORN_LABELS:
        return _WORN_LABELS[check]
    if check in _CHECK_LABELS:
        return _CHECK_LABELS[check]
    return code or check or "Other issue"


def group_holds(
    quarantine_ids: list[int],
    findings_by_ep: dict[int, list[dict | Finding]],
    worn: bool = False,
) -> list[tuple[str, list[int]]]:
    """Group quarantined episodes by their primary hold reason heading. An episode's primary reason is a
    wrong-meaning fault when it has one, then a fault with a measured training cost; groups whose reason is a
    wrong-meaning fault come first, then the largest."""
    from ..cost import order_key

    def code_of(f):
        return str(f["code"] if isinstance(f, dict) else f.code)

    groups: dict[str, list[int]] = {}
    rank: dict[str, int] = {}
    for ei in quarantine_ids:
        fs = findings_by_ep.get(ei) or []
        errs = [
            f for f in fs
            if (f["severity"] if isinstance(f, dict) else f.severity) == "error"
        ] or fs
        if errs:
            f0 = min(errs, key=lambda f: order_key(code_of(f)))
            chk = f0["check"] if isinstance(f0, dict) else f0.check
            heading = hold_heading(code_of(f0), str(chk), worn)
            rank[heading] = min(rank.get(heading, 2), order_key(code_of(f0)))
        else:
            heading = "Could not be read"
        groups.setdefault(heading, []).append(ei)
    return sorted(groups.items(), key=lambda kv: (rank.get(kv[0], 2), -len(kv[1]), kv[1][0]))


def _finding_li(f: Finding) -> str:
    loc = []
    if f.frames is not None:
        loc.append(f"frames {f.frames[0]}–{f.frames[1]}")
    return (f'<li><span class="sev-{f.severity}">{f.severity.upper()}</span> '
            f'<span class="mono">{_e(f.code)}</span> {_e(f.message)}'
            f'{" <span class=muted>(" + _e(", ".join(loc)) + ")</span>" if loc else ""}</li>')


_VERDICT = {"quarantine": "keep out of training", "warn": "worth a look"}


def _episode_card(result: AuditResult, ei: int, fs: list[Finding], verdict: str, det_idx: dict[tuple[int, str], dict] | None = None) -> str:
    ds = result.dataset
    ep = next((e for e in ds.episodes if e.index == ei), None)
    label = ds.episode_labels.get(ei)
    if ep is None:  # listed in metadata, no data rows
        return (f'<div class="card q" id="ep{ei}"><h3>Episode {ei} <span class="verdict fail">{_VERDICT.get(verdict, verdict)}</span>'
                f' <span class="muted">no data rows</span></h3><ul>'
                + "".join(_finding_li(f) for f in fs) + "</ul></div>")
    head = (f'<div class="card {"q" if verdict == "quarantine" else "w"}" id="ep{ei}"><h3>Episode {ei}'
            f'{" · " + _e(label) if label else ""} <span class="verdict {"fail" if verdict == "quarantine" else "warnb"}">{_VERDICT.get(verdict, verdict)}</span>'
            f' <span class="muted">{ep.length} frames · {ep.length / ep.fps:.1f} s</span></h3>')
    body = ["<ul>" + "".join(_finding_li(f) for f in sorted(fs, key=lambda f: f.severity != ERROR)) + "</ul>"]
    # evidence thumbnails from findings
    th = []
    for f in fs:
        scan = (det_idx or {}).get((ei, f.camera)) if f.camera else None
        for fr, b in f.thumbs[:4]:
            th.append(_img(b, f"{(f.camera or '').split('.')[-1]} frame {fr} · {f.code.split('.')[-1]}", scan=scan, frame=fr))
    if th:
        body.append('<div class="thumbs">' + "".join(th[:12]) + "</div>")
    # joint plots for the joints named in findings (or all joints if the finding is episode-wide)
    joints = {f.joint for f in fs if f.joint}
    clock = filled_clock(ep.t, ep.fps)
    t = clock - clock[0] if ep.length else clock
    shade = []
    for f in fs:
        if f.frames is not None and ep.length:
            a, b = f.frames
            a, b = min(max(a, 0), ep.length - 1), min(max(b, 0), ep.length - 1)
            shade.append((float(t[a]), float(t[b]) + 1.0 / ep.fps, "#dc2626" if f.severity == ERROR else "#d97706"))
    S, A = ep.state, ep.action
    names = ep.names.get("observation.state") or ep.names.get("action") or []
    plot_j = [j for j, n in enumerate(names) if n in joints] or list(range(min(len(names), 8)))
    if (S is not None or A is not None) and plot_j:
        series = []
        for k, j in enumerate(plot_j[:8]):
            col = PALETTE[k % len(PALETTE)]
            if S is not None and j < S.shape[1]:
                series.append((names[j], S[:, j], col, False))
            if A is not None and j < A.shape[1]:
                series.append((names[j] + " cmd", A[:, j], col, True))
        legend = "".join(f'<span style="color:{PALETTE[k % len(PALETTE)]}">■ {_e(names[j])}</span>' for k, j in enumerate(plot_j[:8]))
        body.append(f'<div class="legend">{legend}<span class="muted">solid = measured, dashed = command</span></div>')
        body.append(_plot(t, series, shade, w=1000, h=150))
    # camera filmstrips
    for vf in result.videos.get(ei, []):
        if vf.strip:
            body.append(f'<details{" open" if not th else ""}><summary class="muted">' + _e(vf.camera) + " filmstrip</summary><div class=thumbs>"
                        + "".join(_img(b, f"frame {i}", scan=(det_idx or {}).get((ei, vf.camera)), frame=i) for i, b in vf.strip) + "</div></details>")
    lag = [e for e in result.lag if e.episode == ei and e.lag_ms == e.lag_ms]
    if lag:
        body.append('<div class="muted mono">lag: ' + " · ".join(
            f"{_e(e.camera.split('.')[-1])} {e.lag_ms:+.0f} ms (r={e.corr:.2f})" for e in lag) + "</div>")
    return head + "".join(body) + "</div>"


def export_hint(fmt: str, held: int, checked: int) -> tuple[str, str]:
    """(command, what to know about it) that writes the good episodes. Empty when there are none, or no joints to write."""
    if not held or held >= checked or fmt == "webdataset":
        return "", ""
    return "lampic export YOUR_DATASET --out clean", (
        "Add the audit's --fps, --gripper, --episodes, --max-episodes or topic options. --no-video leaves the cameras out")


def render(result: AuditResult, doc: dict, detections: dict | None = None) -> str:
    ds = result.dataset
    s = doc["summary"]
    passed = s["passed"]
    q, w = result.quarantined, result.warned
    worn = ds.fmt == "webdataset"
    checks = [(k, _WORN_LABELS.get(k, v) if worn else v) for k, v in CHECKS]
    against = "gyroscope" if worn else "joint"
    rows, quiet = [], []
    for key, label in checks:
        c = s["checks"][key]
        if not c["ran"]:
            why = "no robot data" if worn and key not in ("video", "lag") else "no video"
            rows.append(f"<tr><td>{_e(label)}</td><td colspan=3 class=muted>not run ({why})</td></tr>")
            continue
        if not (c["episodes_error"] or c["episodes_warn"] or c["dataset_findings"]):
            quiet.append(label)
            continue
        rows.append(f"<tr><td>{_e(label)}</td><td class='{'sev-error' if c['episodes_error'] else ''}'>{c['episodes_error']}</td>"
                    f"<td class='{'sev-warn' if c['episodes_warn'] else ''}'>{c['episodes_warn']}</td><td>{c['dataset_findings']}</td></tr>")
    ds_f = [f for f in result.findings if f.episode is None]
    ds_rows = "".join(_finding_li(f) for f in sorted(ds_f, key=lambda f: f.severity != ERROR) if f.severity != "info")
    notes = "".join(_finding_li(f) for f in ds_f if f.severity == "info")
    per_ep: dict[int, list[Finding]] = {}
    for f in result.findings:
        if f.episode is not None:
            per_ep.setdefault(f.episode, []).append(f)
    det_idx = _det_index(detections)
    cards = []
    shown = 0
    for heading, ep_ids in group_holds(q, per_ep, worn):
        if shown >= MAX_CARDS:
            break
        ep_list = ", ".join(str(i) for i in sorted(ep_ids))
        cards.append(f'<h3 class="hold-group">{_e(heading)}: {_e(ep_list)}</h3>')
        for ei in sorted(ep_ids):
            if shown >= MAX_CARDS:
                break
            cards.append(_episode_card(result, ei, per_ep.get(ei, []), "quarantine", det_idx=det_idx))
            shown += 1
    if w and shown < MAX_CARDS:
        cards.append(f'<h3 class="hold-group">Worth a look: {", ".join(str(i) for i in sorted(w[:MAX_CARDS - shown]))}</h3>')
        for ei in w:
            if shown >= MAX_CARDS:
                break
            cards.append(_episode_card(result, ei, per_ep.get(ei, []), "warn", det_idx=det_idx))
            shown += 1
    more = len(q) + len(w) - shown
    n = s["quarantined"]
    verdict = (("PASS: nothing to keep out of training" if not n else f"PASS, with {n} to keep out of training") if passed else
               f"FAIL: {n} episode{'s' if n != 1 else ''} to keep out of training" if n else "FAIL: see what was found below")
    command, know = export_hint(ds.fmt, n, s["episodes_checked"])
    next_step = ("" if not command else "<p>Next: look at the episodes below. Then write only the good ones with "
                 f'<span class="mono">{command}</span>. {know}. Or skip the episodes that quarantine.json lists.</p>')
    table = (f"<table><tr><th>Check</th><th>Keep out</th><th>Worth a look</th><th>In the whole dataset</th></tr>{''.join(rows)}</table>"
             if rows else "<p class=muted>Nothing.</p>")
    toc = " ".join(f'<a class="mono" href="#ep{i}">{i}</a>' for i in q[:400])
    checks_plain_footer = ", ".join(_e(label) for _, label in checks)
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Episode Autopsy · {_e(doc['source'])}</title>
<style>{CSS}</style></head><body><main>
<h1>Episode Autopsy</h1>
<div class="muted mono">{_e(doc['source'])} · {_e(ds.fmt)} {_e(ds.version)} ·{' ' + _e(ds.robot_type) + ' ·' if ds.robot_type else ''} {ds.fps:g} fps · lampic {_e(doc['tool_version'])} · {_e(doc['created_utc'])}</div>
<p><span class="verdict {'pass' if passed else 'fail'}">{verdict}</span></p>
<div class="kpis">
<div class="kpi"><b>{s['episodes_checked']}</b>episodes checked</div>
<div class="kpi"><b class="{'sev-error' if q else ''}">{s['quarantined']}</b>keep out of training ({s['quarantined_pct']}%)</div>
<div class="kpi"><b class="{'sev-warn' if w else ''}">{s['warned']}</b>worth a look, can still train on</div>
<div class="kpi"><b>{s['seconds']} s</b>run time</div></div>
{next_step}
<h2>What was found</h2>{table}
{f'<p class=muted>Nothing found: {_e(", ".join(x[0].lower() + x[1:] for x in quiet))}.</p>' if quiet else ''}
{'<h2>In the whole dataset</h2><ul>' + ds_rows + '</ul>' if ds_rows else ''}
<h2>Episodes</h2>
{'<p class="toc">Keep out of training: ' + toc + '</p>' if toc else '<p class=muted>No episode has to stay out of training.</p>'}
{''.join(cards)}
{f'<p class=muted>{more} more episodes are listed in quarantine.json.</p>' if more > 0 else ''}
<h2>Camera delay against the {against + 's' if against == 'joint' else against}</h2>{_lag_chart(result) or '<p class=muted>No camera whose delay could be measured.</p>'}
{'<h2>Good to know</h2><ul>' + notes + '</ul>' if notes else ''}
<div class="muted" style="margin-top:30px">
<p>An episode stays out of training when it has at least one error. The delay of a camera is estimated by comparing the motion
in the picture with the {against} speed; r says how well the two match, and a low r is a rough estimate. The thresholds are in quarantine.json.</p>
<p>Checks in lampic: {checks_plain_footer}.</p>
</div>
</main></body></html>"""


def write(result: AuditResult, doc: dict, path: str, detections: dict | None = None) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(render(result, doc, detections=detections))
