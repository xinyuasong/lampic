"""Late commands in some episodes are held back; a steady servo delay shared by all episodes is not."""

from types import SimpleNamespace

import numpy as np

from lampic.checks.kinematics import _lag_frames, check_command_lag

NAMES = ["waist", "shoulder", "elbow", "gripper"]


def _episode(i, rng, servo=3, late=0, n=400):
    t = np.arange(n)
    a = np.stack([np.sin(t / (20 + 7 * j) + rng.uniform(0, 6)) for j in range(len(NAMES))], 1)
    s = np.roll(a, servo, 0)          # measured follows the command by SERVO frames
    s[:servo] = a[0]
    if late:
        a = np.roll(a, late, 0)       # commands recorded LATE frames late
        a[:late] = a[late]
    return SimpleNamespace(index=i, state=s.astype(np.float32), action=a.astype(np.float32), length=n,
                           names={"observation.state": NAMES, "action": NAMES})


def _run(eps, fps=50):
    for e in eps:
        e.fps = fps
    ds = SimpleNamespace(episodes=eps, fps=fps)
    ctx = SimpleNamespace(scales={"observation.state": [SimpleNamespace(range=2.0)] * len(NAMES)}, fps=fps)
    return check_command_lag(ds, ctx)


def test_lag_frames_sign():
    rng = np.random.default_rng(0)
    e = _episode(0, rng, servo=4)
    k, c = _lag_frames(e.action[:, 0], e.state[:, 0], 30)
    assert k == 4 and c > 0.95


def test_late_episodes_found():
    rng = np.random.default_rng(1)
    eps = [_episode(i, rng, late=15 if i in (2, 7) else 0) for i in range(12)]
    f = _run(eps)
    assert sorted(x.episode for x in f) == [2, 7]
    assert all(x.code == "sign.command_lag" and x.severity == "error" and "late" in x.message for x in f)


def test_shared_servo_delay_passes():
    rng = np.random.default_rng(2)
    assert _run([_episode(i, rng, servo=10) for i in range(12)]) == []


def test_small_jitter_passes():
    rng = np.random.default_rng(3)
    assert _run([_episode(i, rng, servo=3 + (i % 3)) for i in range(12)]) == []
