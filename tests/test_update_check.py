"""0.6.3: once-a-day notice when a newer Lampic is on PyPI."""

import json
import time

from lampic import __version__
from lampic import update_check as uc


def _tty(monkeypatch, on=True):
    for k in uc.CI_VARS + ("LAMPIC_NO_UPDATE_CHECK",):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(uc.sys.stderr, "isatty", lambda: on, raising=False)


def _cache(tmp_path, monkeypatch, latest, age=0.0):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    p = tmp_path / "lampic" / "update-check.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"checked": time.time() - age, "latest": latest}))
    return p


def test_newer():
    assert uc.newer("9.0.0", "0.6.3") and uc.newer("0.6.10", "0.6.9")
    assert not uc.newer("0.6.3", "0.6.3") and not uc.newer("0.6.2", "0.6.3")
    assert not uc.newer("0.7.0rc1", "0.6.3") and not uc.newer("", "0.6.3")


def test_notice_from_fresh_cache_without_network(tmp_path, monkeypatch):
    _tty(monkeypatch)
    _cache(tmp_path, monkeypatch, "99.0.0")
    monkeypatch.setattr(uc, "_fetch", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no fetch within a day")))
    msg = uc.Check([]).notice()
    assert "99.0.0" in msg and __version__ in msg and "pip install -U" in msg


def test_silent_when_current(tmp_path, monkeypatch):
    _tty(monkeypatch)
    _cache(tmp_path, monkeypatch, __version__)
    assert uc.Check([]).notice() is None


def test_silent_in_ci_optout_quiet_and_pipes(tmp_path, monkeypatch):
    _cache(tmp_path, monkeypatch, "99.0.0")
    _tty(monkeypatch)
    monkeypatch.setenv("CI", "true")
    assert uc.Check([]).notice() is None
    _tty(monkeypatch)
    monkeypatch.setenv("LAMPIC_NO_UPDATE_CHECK", "1")
    assert uc.Check([]).notice() is None
    _tty(monkeypatch)
    assert uc.Check(["audit", "x", "--quiet"]).notice() is None
    _tty(monkeypatch, on=False)
    assert uc.Check([]).notice() is None


def test_offline_check_marks_checked_and_stays_quiet(tmp_path, monkeypatch):
    _tty(monkeypatch)
    p = _cache(tmp_path, monkeypatch, None, age=2 * uc.DAY)

    def boom(*a, **k):
        raise OSError("offline")

    monkeypatch.setattr(uc.urllib.request, "urlopen", boom)
    c = uc.Check([])
    c.thread.join(5)
    assert c.notice() is None
    assert time.time() - json.loads(p.read_text())["checked"] < 60
