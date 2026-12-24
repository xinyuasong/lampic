"""Good videos on a computer with little memory: slower, or not checked, but never called bad."""

import multiprocessing
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
import synth  # noqa: E402

from lampic import engine, video_decode  # noqa: E402
from lampic.loaders import load  # noqa: E402


def _busy(folder):
    """How many jobs run right now, this one included."""
    mine = os.path.join(folder, f"{os.getpid()}.busy")
    open(mine, "w").close()
    return mine, sum(n.endswith(".busy") for n in os.listdir(folder))


def _needs_room(job):
    """Works when at most one other job runs beside it."""
    import time
    folder, i, how = job
    mine, n = _busy(folder)
    try:
        time.sleep(0.05)
        if n > 2:
            if how == "dies":
                os._exit(1)
            raise {"python": MemoryError(), "system": OSError(12, "Cannot allocate memory"),
                   "opencv": RuntimeError("OpenCV(4.10) error: (-4:Insufficient memory) Failed to allocate 9 bytes")}[how]
        return i
    finally:
        os.remove(mine)


@pytest.mark.parametrize("how", ["python", "system", "opencv"])
def test_a_job_that_ran_out_of_memory_beside_others_gets_another_try(tmp_path, how):
    got = list(engine._map_jobs(_needs_room, [(str(tmp_path), i, how) for i in range(24)], 6))
    assert got == [(i, None) for i in range(24)]


def _never_enough(job):
    if job == 3:
        raise MemoryError("no room")
    return job


@pytest.mark.parametrize("workers", [1, 4])
def test_a_job_that_never_has_enough_memory_says_so_and_the_others_go_on(workers):
    got = list(engine._map_jobs(_never_enough, list(range(8)), workers))
    assert [r for r, _ in got] == [0, 1, 2, None, 4, 5, 6, 7]
    assert isinstance(got[3][1], engine.OutOfMemory)


def _main_only(job=None):
    if multiprocessing.parent_process() is not None:
        os._exit(1)
    return job


def test_the_decoder_that_no_worker_can_load_is_used_in_this_process(monkeypatch):
    monkeypatch.setattr(engine, "_ready", _main_only)
    assert list(engine._map_jobs(_main_only, [1, 2, 3], 2)) == [(1, None), (2, None), (3, None)]


@pytest.mark.parametrize("error, held", [(MemoryError(), False), (OSError(12, "Cannot allocate memory"), False),
                                         (ValueError("corrupt packet"), True)])
@pytest.mark.parametrize("where", ["open", "decode"])
def test_a_video_is_bad_or_was_not_checked(tmp_path, monkeypatch, error, held, where):
    monkeypatch.setattr(synth, "FAULTS", {})
    synth.write_v21(str(tmp_path / "ds"), 3, 0, 150)
    if where == "open":
        monkeypatch.setattr(video_decode, "_open", lambda path: (_ for _ in ()).throw(error))
    else:
        monkeypatch.setattr(video_decode.cv2, "cvtColor", lambda *a: (_ for _ in ()).throw(error))
    res = engine.run_audit(load(str(tmp_path / "ds")), workers=1)
    codes = {(f.code, f.severity) for f in res.findings if f.check == "video" and f.episode is not None}
    if held:
        assert ("video.decode_error", "error") in codes
    else:
        assert codes == {("video.not_checked", "warn")}
        from lampic.report.quarantine import build
        doc = build(res, "x")
        assert not doc["quarantine_episodes"] and all("video" in doc["not_checked"][str(i)] for i in range(3))
