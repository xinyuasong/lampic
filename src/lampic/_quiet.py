"""Load the video libraries without macOS's duplicate-class noise.

PyAV and OpenCV each bundle their own FFmpeg (libavdevice). On macOS the Objective-C runtime prints
"Class AVFFrameReceiver is implemented in both ..." when the second one loads, once per process.
Lampic never uses the classes in question (camera capture), so the warning is harmless, but it reads
like a crash. Importing both once with stderr pointed at /dev/null hides it; real import errors still
raise later, at the normal import."""

from __future__ import annotations

import contextlib
import os
import sys

_done = False


@contextlib.contextmanager
def _stderr_off():
    try:
        saved = os.dup(2)
    except OSError:
        yield
        return
    null = os.open(os.devnull, os.O_WRONLY)
    try:
        sys.stderr.flush()
        os.dup2(null, 2)
        yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)
        os.close(null)


def load_video_libs() -> None:
    global _done
    if _done or sys.platform != "darwin":
        _done = True
        return
    _done = True
    with _stderr_off():
        for mod in ("av", "cv2"):
            with contextlib.suppress(Exception):
                __import__(mod)


load_video_libs()
