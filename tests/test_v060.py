"""0.6.0: a gripper command flipped for part of an episode or for half the sessions, a gripper that
closes on something wide, and camera lag checked against the episode's other cameras."""

import numpy as np
from test_v056 import _ds, _ep

from lampic.checks import gripper, kinematics
from lampic.context import build_context

NAMES = ["shoulder.pos", "elbow.pos", "wrist.pos", "gripper.pos"]


def _arm_ep(idx, n=300, flip=None, seed=0, fps=30.0):
    """A follower that tracks its command with a 2-frame delay; the gripper opens and closes 3 times.
    flip: (start, end) rows where the gripper command runs backwards (lo + hi - a)."""
    rng = np.random.default_rng(seed + idx)
    t = np.linspace(0, 10, n)
    a = np.stack([np.sin(t + idx), np.cos(0.7 * t), np.sin(1.3 * t + 1),
                  30 + 30 * np.sin(1.9 * t + idx)], axis=1)
    s = np.vstack([a[:1], a[:1], a[:-2]]) + rng.normal(0, 0.01, a.shape)
    if flip is not None:
        lo, hi = 0.0, 60.0
        a[flip[0]:flip[1], 3] = lo + hi - a[flip[0]:flip[1], 3]
    return _ep(idx, s, a, NAMES, NAMES, fps=fps)


def _inverted(eps):
    ds = _ds(eps)
    return {f.episode for f in kinematics.check_sign(ds, build_context(ds)) if f.code == "sign.inverted"}


def test_flip_for_part_of_an_episode_is_held():
    eps = [_arm_ep(i) for i in range(12)]
    eps[3] = _arm_ep(3, flip=(150, 300))      # second half
    eps[7] = _arm_ep(7, flip=(100, 190))      # a 3 s stretch in the middle
    assert _inverted(eps) == {3, 7}


def test_many_sessions_flipped_are_held():
    # 0.5.8 judged against the dataset median, which sits near 0 when many episodes are flipped
    eps = [_arm_ep(i, flip=(0, 300) if i in (1, 3, 5, 7, 9) else None) for i in range(12)]
    assert _inverted(eps) == {1, 3, 5, 7, 9}


def test_even_split_is_a_dataset_warning_not_a_guess():
    # 6 of 12 each way: no way to tell which half is right, so no episode is held, the dataset is flagged
    eps = [_arm_ep(i, flip=(0, 300) if i % 2 else None) for i in range(12)]
    ds = _ds(eps)
    fs = kinematics.check_sign(ds, build_context(ds))
    assert not [f for f in fs if f.code == "sign.inverted"]
    assert [f for f in fs if f.code == "sign.dataset_inverted" and f.severity == "warn"], fs


def test_clean_episodes_at_low_fps_are_not_held():
    eps = [_arm_ep(i, n=100, fps=10.0) for i in range(12)]
    assert _inverted(eps) == set()


def test_clean_episodes_are_not_held():
    assert _inverted([_arm_ep(i) for i in range(12)]) == set()


def _grip_ep(idx, n=200, blocked=False, scale=1.0, state_scale=1.0):
    """Gripper (state 0 open .. 0.85 closed) closes once per episode; the command squeezes 0.1 past
    where it stops. blocked: a wide object stops it at 0.08 while the command goes to 0.33."""
    t = np.linspace(0, 1, n)
    close = np.clip((t - 0.3) * 5, 0, 1) * np.clip((0.9 - t) * 5, 0, 1)
    stop = 0.08 if blocked else 0.85
    meas = stop * close
    cmd = np.minimum(meas + 0.25 * close, 1.0) if blocked else np.minimum(meas + 0.1 * close, 1.0)
    arm = np.stack([np.sin(4 * t + idx), np.cos(3 * t)], axis=1)
    s = np.concatenate([arm, meas[:, None]], axis=1) * np.array([1, 1, scale * state_scale])
    a = np.concatenate([arm, cmd[:, None]], axis=1) * np.array([1, 1, scale])
    names = ["j1.pos", "j2.pos", "gripper"]
    return _ep(idx, s, a, names, names, fps=15.0)


def _gripper_codes(eps):
    ds = _ds(eps)
    return {(f.episode, f.code, f.severity) for f in gripper.check_gripper(ds, build_context(ds))
            if f.episode is not None}


def test_gripper_closed_on_wide_object_is_not_a_scale_error():
    eps = [_grip_ep(i) for i in range(10)]
    eps[4] = _grip_ep(4, blocked=True)
    codes = _gripper_codes(eps)
    assert (4, "gripper.scale_mixed", "error") not in codes, codes
    assert (4, "gripper.blocked", "info") in codes, codes


def test_real_unit_mixup_is_still_an_error():
    eps = [_grip_ep(i) for i in range(10)]
    eps[4] = _grip_ep(4, scale=0.01)    # gripper and command both logged 100x smaller
    codes = _gripper_codes(eps)
    assert (4, "gripper.scale_mixed", "error") in codes, codes


def test_state_only_unit_mixup_is_not_called_blocked():
    # the measured gripper logged 100x smaller while the command is fine: not a wide object
    for k in (0.01, 0.035, 0.05, 0.07, 0.09):
        eps = [_grip_ep(i) for i in range(10)]
        eps[4] = _grip_ep(4, state_scale=k)
        codes = _gripper_codes(eps)
        assert (4, "gripper.blocked", "info") not in codes, (k, codes)
        assert any(e == 4 and sev in ("warn", "error") for e, _, sev in codes), (k, codes)


def _vf(cam, flow, fps=15.0):
    from lampic.schema import VideoFeatures
    n = len(flow)
    return VideoFeatures(camera=cam, kind="mp4", t=np.arange(n) / fps, luma=np.full(n, 100.0),
                         luma_std=np.full(n, 30.0), diff=np.full(n, 2.0), flow=flow, expected=n)


def _lag_case(shift_frames, flagged=210.0, typical=(10.0, 5.0), sev="warn", video_fps=15.0):
    """Camera 'ext' flagged late vs joints (FLAGGED ms; dataset typical TYPICAL[0]); camera 'wrist'
    normal (5 ms; typical TYPICAL[1]). ext's picture motion is wrist's shifted by SHIFT_FRAMES."""
    from lampic.checks import sync
    from lampic.config import Thresholds
    from lampic.schema import Finding
    rng = np.random.default_rng(0)
    base = np.convolve(rng.random(400), np.ones(5) / 5, mode="same")
    ext = np.roll(base, shift_frames)
    ep = _ep(0, np.zeros((400, 2)), np.zeros((400, 2)), ["a.pos", "b.pos"], ["a.pos", "b.pos"], fps=15.0)
    videos = {0: [_vf("ext", ext, video_fps), _vf("wrist", base, video_fps)]}
    ests = [sync.LagEstimate(0, "ext", flagged, 0.8, np.zeros(1), np.zeros(1)),
            sync.LagEstimate(0, "wrist", 5.0, 0.8, np.zeros(1), np.zeros(1))]
    f = Finding("lag", "lag.desync", sev, f"ext: video lags joints by {flagged:.0f} ms", episode=0, camera="ext",
                value=flagged)
    out = sync._cross_check([f], ests, videos, {0: ep},
                            {"ext": (typical[0], 100.0), "wrist": (typical[1], 100.0)}, Thresholds())
    return out[0]


def test_lag_confirmed_by_second_camera():
    f = _lag_case(3)                       # 3 frames at 15 fps = 200 ms
    assert f.severity == "warn" and "confirms the shift" in f.message, f.message


def test_lag_not_seen_by_second_camera_is_a_note():
    f = _lag_case(0)
    assert f.severity == "info" and "not confirmed" in f.message, f.message


def test_cameras_with_different_usual_lags():
    # ext normally runs 2 frames (133 ms) behind wrist; flagged 200 ms more than that
    usual = dict(flagged=340.0, typical=(140.0, 5.0))
    f = _lag_case(2, **usual)              # pictures at their usual offset: the joint match was poor
    assert f.severity == "info" and "not confirmed" in f.message, f.message
    f = _lag_case(5, **usual)              # 5 frames = 333 ms: the shift is real
    assert f.severity == "warn" and "confirms the shift" in f.message, f.message


def test_error_drops_one_level_only():
    f = _lag_case(0, sev="error")
    assert f.severity == "warn" and "not confirmed" in f.message, f.message


def test_video_faster_than_joints():
    # 30 fps video, 15 Hz joints: 6 video frames = 200 ms
    f = _lag_case(6, video_fps=30.0)
    assert f.severity == "warn" and "confirms the shift" in f.message, f.message
    f = _lag_case(0, video_fps=30.0)
    assert f.severity == "info" and "not confirmed" in f.message, f.message
