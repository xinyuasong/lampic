"""0.5.7 proposal: false alarms found by labelling flags on the top public LeRobot datasets (Dec 19)."""

import numpy as np
from test_v056 import ARM, _ds, _ep

from lampic.checks import kinematics
from lampic.checks import video as video_checks
from lampic.config import Thresholds
from lampic.context import build_context
from lampic.schema import VideoFeatures

DELTA = ["x", "y", "z", "roll", "pitch", "yaw", "gripper"]


def _delta_ep(idx, n=120, pauses=()):
    """Bridge / RT-1 / DROID style: a step or velocity command around 0, exactly 0 while pausing."""
    rng = np.random.default_rng(idx)
    a = rng.normal(0, 0.02, (n, 7))
    for s in pauses:
        a[s, 0:3] = 0.0
    s = np.sin(np.linspace(0, 6, n))[:, None] * np.ones((1, 6))
    return _ep(idx, s, a, ARM, DELTA, fps=10.0)


def test_pose_zero_skips_delta_actions():
    # IPEC-COMMUNITY/fractal, kuka, bc_z, jesbu1/bridge_v2, droid: 2-frame zero = a pause, not lost tracking
    eps = [_delta_ep(i, pauses=[slice(0, 14)] if i == 0 else [slice(40, 42)]) for i in range(6)]
    ds = _ds(eps)
    out = kinematics.check_pose_targets(ds, build_context(ds))
    assert not [f for f in out if f.code == "spikes.pose_zero"], [f.message for f in out]


def test_black_check_skips_depth_streams():
    # behavior-1k/2025-challenge-demos: depth video is dark and flat by design
    ep = _ep(0, np.sin(np.linspace(0, 6, 50))[:, None] * np.ones((1, 6)),
             np.sin(np.linspace(0, 6, 50))[:, None] * np.ones((1, 6)), ARM, ARM, fps=10.0)
    ds = _ds([ep])
    ctx = build_context(ds)

    def vf(cam):
        return VideoFeatures(camera=cam, t=np.arange(50) / 10.0, luma=np.full(50, 3.0),
                             luma_std=np.full(50, 0.5), diff=np.full(50, 1.0), flow=np.full(50, 1.0),
                             kind="video", expected=None)

    out = video_checks.check_video(ds, ctx, {0: [vf("observation.images.depth.left_wrist"),
                                                 vf("observation.images.rgb.left_wrist")]},
                                   Thresholds(), {})
    black = [f for f in out if f.code == "video.black"]
    assert [f.camera for f in black] == ["observation.images.rgb.left_wrist"]
