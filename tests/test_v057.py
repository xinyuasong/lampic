"""0.5.7 proposal: false alarms found by labelling flags on the top public LeRobot datasets (Dec 19)."""

import numpy as np
from test_v056 import ARM, _ds, _ep, _vf

from lampic.checks import kinematics
from lampic.checks import video as video_checks
from lampic.config import Thresholds
from lampic.context import build_context
from lampic.schema import ERROR, INFO, VideoFeatures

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


def test_zero_skips_when_named_command_is_zero():
    # RoboCOIN Leju_Kuavo_4: 52 state channels vs 40 actions; a hand joint is commanded to 0 and reads 0
    from lampic.checks import integrity
    sn = ARM + ["hand_joint_1_rad", "imu_x"]
    an = ARM + ["hand_joint_1_rad"]
    eps = []
    for i in range(4):
        n = 90
        s = np.sin(np.linspace(0, 6, n) + i)[:, None] * np.ones((1, 8))
        hand = np.full(n, 1.75)
        if i < 2:
            hand[20:80] = 0.0            # hand opened all the way, as commanded
        s[:, 6] = hand
        a = s[:, :7].copy()
        eps.append(_ep(i, s, a, sn, an, fps=30.0))
    ds = _ds(eps)
    out = integrity.check_frozen_encoder(ds, build_context(ds))
    assert not [f for f in out if f.code in ("integrity.stuck_zero", "integrity.zero_episode")], \
        [f.message for f in out]


def test_zero_still_fires_when_named_command_moves():
    from lampic.checks import integrity
    sn = ARM + ["hand_joint_1_rad", "imu_x"]
    an = ARM + ["hand_joint_1_rad"]
    eps = []
    for i in range(4):
        n = 90
        s = np.sin(np.linspace(0, 6, n) + i)[:, None] * np.ones((1, 8))
        hand = np.full(n, 1.75)
        s[:, 6] = hand
        a = s[:, :7].copy()
        if i == 0:
            s[20:80, 6] = 0.0            # reading drops to 0 while the command stays at 1.75
        eps.append(_ep(i, s, a, sn, an, fps=30.0))
    ds = _ds(eps)
    out = integrity.check_frozen_encoder(ds, build_context(ds))
    assert [f for f in out if f.code == "integrity.stuck_zero"], [f.message for f in out]


def test_zero_skips_two_state_gripper():
    # IPEC-COMMUNITY/fmb, lerobot/berkeley_autolab_ur5: gripper stored as 0 (closed) or 1 (open)
    from lampic.checks import integrity
    sn = ARM + ["gripper"]
    eps = []
    for i in range(4):
        n = 90
        s = np.sin(np.linspace(0, 6, n) + i)[:, None] * np.ones((1, 7))
        s[:, 6] = 1.0
        if i < 2:
            s[20:80, 6] = 0.0
        a = s[:, :6].copy()                # no gripper command column
        eps.append(_ep(i, s, a, sn, ARM, fps=30.0))
    ds = _ds(eps)
    out = integrity.check_frozen_encoder(ds, build_context(ds))
    assert not [f for f in out if f.code in ("integrity.stuck_zero", "integrity.zero_episode")], \
        [f.message for f in out]


def test_lone_camera_role_mismatch_is_a_note():
    """0.5.7: a camera that behaves unlike its name, with no swap partner, is INFO (head cameras on
    humanoids and mobile bases, wrist cameras on a still arm). A real swap stays an ERROR."""
    lone = {i: [_vf("observation.images.wrist", 0.40), _vf("observation.images.top", 0.50)] for i in range(5)}
    _, out = video_checks.check_camera_roles(lone, parked={})
    roles = [f for f in out if f.code == "schema.camera_role"]
    assert roles and all(f.severity == INFO for f in roles), out
    swap = {i: [_vf("observation.images.wrist", 0.30), _vf("observation.images.top", 0.99)] for i in range(5)}
    _, out = video_checks.check_camera_roles(swap, parked={})
    assert any(f.code == "schema.camera_role_swap" and f.severity == ERROR for f in out), out


def _slow_freeze(action_moves: bool):
    """One wrist camera frozen for 3 s (frames 60-150) while the state says "moving slowly"."""
    n, fps = 300, 30.0
    rng = np.random.default_rng(0)
    state = np.cumsum(rng.normal(0, 0.01, (n, 6)), axis=0)
    action = state.copy() if action_moves else np.tile(state[:1], (n, 1))
    if not action_moves:
        action[:40] += np.linspace(0, 1, 40)[:, None]   # the command moves elsewhere, so it has a range
    eps = [_ep(i, state, action, ARM, ARM, fps=fps) for i in range(3)]
    ds = _ds(eps)
    ctx = build_context(ds)
    for e in eps:
        ctx.motion[e.index] = np.zeros(n)        # step-based motion reads "still"
        ctx.busy[e.index] = np.ones(n, bool)     # the state drifts: "moving slowly"
    diff = np.full(n, 5.0)
    diff[60:151] = 0.0
    vf = VideoFeatures(camera="observation.images.wrist", kind="mp4", t=np.arange(n) / fps,
                       luma=np.full(n, 100.0), luma_std=np.full(n, 40.0), diff=diff, flow=np.zeros(n),
                       expected=n)
    videos = {0: [vf]}
    return video_checks.check_video(ds, ctx, videos, Thresholds(), {"observation.images.wrist": True})


def test_frozen_during_slow_move_still_caught():
    out = _slow_freeze(action_moves=True)
    assert any(f.code == "video.frozen" and "slowly" in f.message for f in out), out


def test_frozen_while_command_holds_is_not_a_slow_move():
    """Behavior-1K ep 60: a constant action for 3 s while force/base channels wander. The wrist picture
    is still because the arm is still, not because the camera froze."""
    out = _slow_freeze(action_moves=False)
    assert not any(f.code == "video.frozen" for f in out), out
