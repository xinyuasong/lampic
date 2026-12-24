"""A hand whose readings stopped updating, seen in all 50 episodes of a public set: whole episodes at one number per finger,
while the command moves in every frame. Named fingers count as grippers, and those were not looked at."""
import numpy as np
from test_v075_false_alarms import _ds, _ep

from lampic.engine import run_audit

FPS = 30
FINGERS = [f"right_hand_{f}" for f in ("pinky", "ring", "middle", "index")]
NAMES = ["shoulder", "elbow", *FINGERS]
STUCK = "integrity.hand_not_updating"


def _hands(read, command=None, n=8, frames=300):
    """READ(i, rng, u) gives the finger readings of episode I for its commands U."""
    eps = []
    for i in range(n):
        rng = np.random.default_rng(i)
        t = np.arange(frames) / FPS
        arm = np.c_[np.sin(t + i), np.cos(0.7 * t + i)]
        u = np.stack([0.5 + 0.45 * np.sin(t * (1 + 0.1 * j) + i + j) + 0.001 * rng.normal(size=frames) for j in range(4)], 1)
        u = command(i, rng, u) if command else u
        s = np.c_[np.r_[arm[:2], arm[:-2]] + 1e-4 * rng.normal(size=arm.shape), read(i, rng, u)]
        eps.append(_ep(i, s, np.c_[arm, u], NAMES, NAMES))
    return _ds(eps)


def _once(i, rng, u):
    """One number per finger, which changes once in the episode."""
    x = np.repeat(rng.uniform(0, 65, (1, 4)), len(u), 0)
    x[rng.integers(50, 250):] = rng.uniform(0, 65, 4)
    return x


def _follows(i, rng, u):
    return np.r_[u[:2], u[:-2]] + 1e-3 * rng.normal(size=u.shape)


def _found(ds):
    return run_audit(ds, video=False).findings


def test_a_hand_that_stopped_updating_is_said_once_for_the_whole_set():
    found = _found(_hands(_once))
    (f,) = [f for f in found if f.code == STUCK]
    assert f.severity == "error" and f.episode is None
    assert "8 of 8 episodes" in f.message and all(name in f.message for name in FINGERS)
    # what those readings happen to do says nothing about swapped cables
    assert not [f for f in found if f.code == "schema.key_swap" and f.severity == "error"]


def test_a_hand_that_follows_is_fine():
    assert not [f for f in _found(_hands(_follows)) if f.code == STUCK]


def test_one_stuck_finger_is_named_alone():
    def read(i, rng, u):
        return np.c_[_follows(i, rng, u)[:, :3], _once(i, rng, u)[:, 3]]
    (f,) = [f for f in _found(_hands(read)) if f.code == STUCK]
    assert "right_hand_index" in f.message and "right_hand_ring" not in f.message


def test_a_finger_that_hardly_gets_an_order_goes_with_the_others():
    """The little finger is asked to move far in one episode only. Its reading is as dead as the rest."""
    def command(i, rng, u):
        if i:
            u[:, 0] = u[0, 0] + 0.02 * np.sin(np.arange(len(u)) / 20)
        return u
    (f,) = [f for f in _found(_hands(_once, command)) if f.code == STUCK]
    assert "right_hand_pinky" in f.message


def test_a_reading_that_says_only_open_or_closed_is_not_stuck():
    def read(i, rng, u):
        return (np.arange(len(u))[:, None] > rng.integers(50, 250, 4)).astype(float)
    assert not [f for f in _found(_hands(read)) if f.code == STUCK]


def test_a_hand_that_nobody_uses_is_not_stuck():
    """Its command only trembles, and its reading sits still or moves by a step."""
    def read(i, rng, u):
        return np.round(np.repeat(rng.uniform(0.4, 0.6, (1, 4)), len(u), 0), 3)
    noise = _hands(read, lambda i, rng, u: 0.5 + 0.001 * rng.normal(size=u.shape))
    assert not [f for f in _found(noise) if f.code == STUCK]


def test_a_reading_that_arrives_twice_a_second_is_not_stuck():
    def read(i, rng, u):
        return u[(np.arange(len(u)) // 15) * 15]
    assert not [f for f in _found(_hands(read)) if f.code == STUCK]


def test_a_hand_that_holds_one_thing_in_a_few_episodes_is_not_stuck():
    def read(i, rng, u):
        return _once(i, rng, u) if i < 2 else _follows(i, rng, u)
    assert not [f for f in _found(_hands(read)) if f.code == STUCK]
