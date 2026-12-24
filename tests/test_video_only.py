"""LeRobot datasets with cameras and no joints: a stuck picture is named, and so is what can't be told."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_v056 import _ds, _ep  # noqa: E402

from lampic import engine  # noqa: E402
from lampic.schema import VideoRef  # noqa: E402

FPS = 30


def _pictures(seed, stuck=None, still=False):
    """JPEG pictures of a noisy scene in which a square moves. STUCK: (first, last) picture of a stretch that repeats."""
    import cv2
    rng = np.random.default_rng(seed)
    back = cv2.GaussianBlur(rng.integers(0, 255, (120, 160, 3), np.uint8), (0, 0), 4)
    back = cv2.normalize(back, None, 0, 255, cv2.NORM_MINMAX)
    out = []
    for i in range(300):
        im = back.copy()
        x = 0 if still else int(60 + 55 * np.sin(i / 9 + seed))
        im[40:80, x:x + 40] = 230
        out.append(cv2.imencode(".jpg", im)[1].tobytes())
    if stuck:
        out[stuck[0]:stuck[1]] = [out[stuck[0]]] * (stuck[1] - stuck[0])
    return [(i / FPS, b) for i, b in enumerate(out)]


def _audit(front, wrist=None, joints=False):
    eps = []
    for i in range(3):
        s = np.cumsum(np.random.default_rng(i).normal(0, 0.05, (300, 3)), axis=0)
        e = _ep(i, s, s, list("abc"), list("abc"))
        if not joints:
            e.signals.clear()
            e.names.clear()
        e.videos = [VideoRef(key="front", kind="frames", frames=front if i == 1 else _pictures(i))]
        if wrist is not None:
            e.videos.append(VideoRef(key="wrist", kind="frames", frames=wrist if i == 1 else _pictures(i + 10)))
        eps.append(e)
    return [f for f in engine.run_audit(_ds(eps), workers=1).findings if f.check == "video"]


@pytest.mark.parametrize("stuck, beside, named", [
    ((100, 170), None, True),              # 2.3 s
    ((100, 145), "moves", True),           # 1.5 s while another camera goes on
    ((100, 145), None, False),
    ((100, 145), "is stuck too", False),
    ((100, 115), "moves", False),
])
def test_a_stuck_picture_without_joints_is_worth_a_look(stuck, beside, named):
    wrist = {None: None, "moves": _pictures(5), "is stuck too": _pictures(5, stuck)}[beside]
    found = [f for f in _audit(_pictures(1, stuck), wrist) if f.code == "video.static_view"]
    assert [(f.episode, f.camera, f.severity) for f in found] == ([(1, "front", "warn")] if named else [])


def test_the_limit_is_said_once_and_only_without_joints():
    (note,) = [f for f in _audit(_pictures(1)) if f.code == "video.no_joints"]
    assert note.severity == "info" and note.episode is None
    assert not [f for f in _audit(_pictures(1), joints=True) if f.code == "video.no_joints"]

