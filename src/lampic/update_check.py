"""Tell people when a newer Lampic is on PyPI.

At most once a day, a background request (1 s timeout) reads the latest version from PyPI and
caches it. The notice prints on stderr after the command, so it never mixes into --json output.
Silent when stderr is not a terminal, in CI, offline, with --quiet, or with LAMPIC_NO_UPDATE_CHECK=1.
A run never waits for the check: a slow network just means the notice shows on a later run.
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
import urllib.request

from . import __version__

URL = "https://pypi.org/pypi/lampic/json"
DAY = 24 * 3600
CI_VARS = ("CI", "GITHUB_ACTIONS", "GITLAB_CI", "BUILDKITE", "JENKINS_URL", "TF_BUILD")


def _cache_path() -> str:
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "lampic", "update-check.json")


def _vtuple(v: str) -> tuple[int, ...] | None:
    m = re.match(r"^(\d+)\.(\d+)\.(\d+)$", (v or "").strip())
    return tuple(int(x) for x in m.groups()) if m else None


def newer(latest: str, current: str = __version__) -> bool:
    a, b = _vtuple(latest), _vtuple(current)
    return bool(a and b and a > b)


def enabled(argv: list[str] | None = None) -> bool:
    if os.environ.get("LAMPIC_NO_UPDATE_CHECK"):
        return False
    if any(os.environ.get(k) for k in CI_VARS):
        return False
    if argv and ("--quiet" in argv or "-q" in argv):
        return False
    try:
        return sys.stderr.isatty()
    except Exception:
        return False


def _read() -> dict:
    """What the last check noted: when, and the latest version. A note that can't be read counts as no check."""
    try:
        with open(_cache_path(), encoding="utf-8") as f:
            d = json.load(f)
        return {"checked": float(d["checked"]), "latest": str(d["latest"] or "")}
    except Exception:
        return {"checked": 0.0, "latest": ""}


def _fetch(timeout: float = 1.0) -> None:
    try:
        req = urllib.request.Request(URL, headers={"User-Agent": f"lampic/{__version__}",
                                                   "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            latest = str(json.load(r)["info"]["version"])
    except Exception:
        latest = None
    try:
        p = _cache_path()
        os.makedirs(os.path.dirname(p), exist_ok=True)
        old = _read()
        with open(p, "w", encoding="utf-8") as f:
            # a failed check still counts as checked, so an offline lab is not retried every run
            json.dump({"checked": time.time(), "latest": latest or old["latest"]}, f)
    except Exception:
        pass


class Check:
    def __init__(self, argv: list[str] | None = None):
        self.on = enabled(argv)
        self.thread = None
        if not self.on:
            return
        if abs(time.time() - _read()["checked"]) >= DAY:      # abs: a clock that was once set to the future
            self.thread = threading.Thread(target=_fetch, daemon=True)
            self.thread.start()

    def notice(self) -> str | None:
        if not self.on:
            return None
        if self.thread is not None:
            self.thread.join(timeout=0.05)  # never hold the run for the network
        latest = _read()["latest"]
        if newer(latest):
            return (f"Lampic {latest} is out (you have {__version__}). "
                    f'Run: pip install -U "lampic[video]"   (silence: LAMPIC_NO_UPDATE_CHECK=1)')
        return None

    def finish(self) -> None:
        try:
            msg = self.notice()
            if msg:
                print(msg, file=sys.stderr)
        except Exception:
            pass
