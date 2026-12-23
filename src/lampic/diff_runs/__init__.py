"""Compare two training/eval runs side by side ("What changed between these two runs?").

Writes a self-contained HTML report (report.html) and the same as JSON (diff.json). No torch import.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .. import _json
from . import lerobot, openvla
from .html import FOOTER_TEXT, render
from .row import DIFFERS, NOT_AVAILABLE, NOT_COMPARED, Row
from .runfile import read_run_file

__all__ = ["BANNED_WORDS", "FOOTER_TEXT", "diff_runs"]

# A difference is a lead. The report never says that one of them is what went wrong.
BANNED_WORDS = ("root cause", "because of", "why it failed", "responsible", "explains", "caused", "cause")

_NO_CAMERA = {"frames": [], "changing": None, "source_key": "?", "error": NOT_AVAILABLE}


def _headline(rows: list[Row]) -> tuple[str, int]:
    """What the comparison comes to, and the exit code: 0 nothing differs, 1 something does, 2 too little was read."""
    n = sum(r.status == DIFFERS for r in rows)
    judged = [r for r in rows if r.counts or r.compared]
    compared = sum(r.compared for r in judged)
    left_out = [r.setting for r in rows if r.status in (NOT_AVAILABLE, NOT_COMPARED)]
    skipped = f" (not compared: {', '.join(left_out)})" if left_out else ""
    if n:
        return ("1 setting differs" if n == 1 else f"{n} settings differ") + skipped, 1
    if 2 * compared <= len(judged):
        return (f"could not compare the two runs: only {compared} of {len(judged)} settings could be read for both, and "
                f"those are the same{skipped}"), 2
    return f"0 settings differ{skipped}", 0


def diff_runs(good_path: str, bad_path: str, out_dir: str) -> tuple[dict[str, Any], int]:
    """Compare two run files, write report.html and diff.json to OUT_DIR, and return (doc, exit code)."""
    files = read_run_file(good_path), read_run_file(bad_path)
    if files[0].stack != files[1].stack:
        raise ValueError(f"cannot compare different stacks: {files[0].stack!r} vs {files[1].stack!r}")
    bookkeeping: list[dict[str, str]] = []
    cameras: dict[str, dict[str, dict[str, Any]]] = {}
    if files[0].stack == "lerobot":
        good, bad = map(lerobot.resolve, files)
        rows, bookkeeping = lerobot.compare(good, bad)
        cameras = {s: {"good": good.camera_strips.get(s, _NO_CAMERA), "bad": bad.camera_strips.get(s, _NO_CAMERA)}
                   for s in sorted({*good.camera_strips, *bad.camera_strips})}
    else:
        good, bad = map(openvla.resolve, files)
        rows = openvla.compare(good, bad)

    def camera_doc(cam: dict[str, Any]) -> dict[str, Any]:      # the pictures are in the report only
        return {"source_key": cam["source_key"], "source_origin": cam.get("source_origin"), "changing": cam["changing"],
                "frame_count": len(cam["frames"]), **({"error": cam["error"]} if cam.get("error") else {})}

    headline, code = _headline(rows)
    differences = [r.setting for r in rows if r.status == DIFFERS]
    doc = {
        "stack": files[0].stack, "good_name": good.name, "bad_name": bad.name, "headline": headline,
        "differences_count": len(differences), "differences": differences, "rows": [r.doc() for r in rows],
        "notes": [n for f in files for n in f.notes], "bookkeeping_differences": bookkeeping,
        "cameras": {s: {side: camera_doc(cam) for side, cam in pair.items()} for s, pair in cameras.items()},
    }
    page = render(doc, cameras)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _json.write(doc, str(out / "diff.json"))
    (out / "report.html").write_text(page, encoding="utf-8")
    return doc, code
