"""0.5.5: long, mostly idle recordings (a VLM policy that thinks between moves) and cameras that
lose or tear frames while recording. Cases from a real reBot B601 dataset recorded on a Pi 5."""

import numpy as np

from lampic import video_decode as vd
from lampic.checks import gripper, stats
from lampic.checks.video import locate_slip
from lampic.context import build_context
from lampic.schema import Dataset, Episode

NAMES = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos",
         "gripper.pos", "shoulder_pan.vel", "gripper.vel"]


def _ep(idx, state, action):
    nm = {"observation.state": NAMES, "action": NAMES[:6]}
    return Episode(index=idx, fps=30.0, t=np.arange(len(state)) / 30.0,
                   signals={"observation.state": state, "action": action}, names=nm,
                   frame_index=np.arange(len(state)), videos=[])


def _waiting_episode(idx, n=9000, moves=((1000, 60), (4000, 90), (7000, 60)), grip=True, seed=0):
    """Mostly still, with short quantised moves; velocity columns sit at a constant offset."""
    rng = np.random.default_rng(seed)
    s = np.zeros((n, 8))
    s[:, 5] = -2.4
    s[:, 6:] = -0.42
    for a, L in moves:
        for j in range(5):
            s[a:a + L, j] += np.round(np.linspace(0, rng.uniform(3, 9), L), 2)
            s[a + L:, j] += s[a + L - 1, j] - s[a + L, j]
        s[a:a + 20, 6] = rng.normal(0, 20, 20)   # under 1% of frames: p1..p99 stays flat
        if grip:
            s[a:a + L, 5] = np.linspace(-2.4, -200, L)
            s[a + L:, 5] = -200 if (a // 1000) % 2 else -2.4
    act = s[:, :6].copy()
    return _ep(idx, s, act)


def test_waiting_episode_is_mostly_still_not_dead():
    eps = [_waiting_episode(i, seed=i) for i in range(4)]
    still = np.tile(eps[0].state[:1], (3000, 1))
    eps.append(_ep(9, still, still[:, :6].copy()))
    ds = Dataset(root="mem", fmt="lerobot", version="3.0", fps=30.0, episodes=eps)
    ctx = build_context(ds)
    out = stats.check_idle(ds, ctx)
    codes = {(f.code, f.episode) for f in out}
    for i in range(4):
        assert ("idle.mostly_still", i) in codes and ("idle.dead_episode", i) not in codes, codes
    assert ("idle.dead_episode", 9) in codes
    share = [f for f in out if f.code == "idle.share"][0]
    assert share.value > 0.9  # the motion signal sees the waiting (0.5.4 read ~5% here)


def test_rate_columns_do_not_count_as_dead():
    eps = [_waiting_episode(i, seed=i) for i in range(3)]
    ds = Dataset(root="mem", fmt="lerobot", version="3.0", fps=30.0, episodes=eps)
    out = stats.check_flat(ds, build_context(ds))
    by = {f.joint: f for f in out if f.code.startswith("flat.")}
    assert by["shoulder_pan.vel"].code == "flat.mostly_constant"


def test_unused_gripper_is_not_a_scale_mix_up():
    eps = [_waiting_episode(i, seed=i) for i in range(5)]
    e = _waiting_episode(7, grip=False, seed=7)
    e.signals["observation.state"][:, 5] = -2.42 + np.random.default_rng(1).normal(0, 0.01, e.length)
    eps.append(e)
    ds = Dataset(root="mem", fmt="lerobot", version="3.0", fps=30.0, episodes=eps)
    out = gripper.check_gripper(ds, build_context(ds))
    mine = [f for f in out if f.episode == 7]
    assert not any(f.code == "gripper.scale_mixed" and f.severity == "error" for f in mine), mine
    assert any(f.code == "gripper.unused" for f in mine), mine


def _starts_and_px(n=20000, slip_row=12000, miss=24, latency=2, seed=0):
    rng = np.random.default_rng(seed)
    starts = list(range(600, n - 300, 700))
    px = np.abs(rng.normal(0, 0.0005, n - miss))
    for j0 in starts:
        k = j0 + latency - (miss if j0 > slip_row else 0)
        px[k:k + 40] += 0.05
    return starts, px


def test_locate_slip_finds_the_step():
    starts, px = _starts_and_px()
    s = locate_slip(starts, px, 24, 30.0)
    assert s is not None
    assert s["last_ok"] <= 12000 < s["first_bad"]
    assert abs((s["before"] - s["after"]) - 24) <= 3


def test_locate_slip_declines_when_unclear():
    starts, px = _starts_and_px(miss=24)
    assert locate_slip(starts[:4], px, 24, 30.0) is None           # too few movement starts
    assert locate_slip(starts, px, 5, 30.0) is None                # too small to place


def test_torn_burst_found_and_real_change_not():
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (60, 80), dtype=np.uint8)
    frames = [base.copy() for _ in range(40)]
    torn = np.roll(base, 9, axis=0)
    frames[10] = torn
    frames[11] = torn            # the recorder repeated the torn frame once
    for i in range(25, 40):      # a lasting change (camera bumped, light on): not torn
        frames[i] = np.roll(base, 5, axis=1)
    dec = vd.Decoded(np.arange(40) / 30.0, [], frames, [])
    px, bursts = vd.frame_extras(dec)
    assert bursts == [(10, 2)]
