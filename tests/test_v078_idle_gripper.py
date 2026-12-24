"""lerobot/aloha_static_battery, Dec 23: the left gripper closes at the start and never moves again. Its encoder noise
was read as "closes the other way in this episode", which held back a good episode. In aloha_static_towel the left
gripper stays closed in nearly all of 50 episodes and opens in episode 13, which was read as "this episode uses a
different scale"."""

import numpy as np
import pytest

from lampic.engine import run_audit
from lampic.schema import Dataset, Episode


def _dataset(used: bool, flipped: int | None = None):
    rng = np.random.default_rng(3)
    eps = []
    names = ["waist", "gripper"]
    for i in range(12):
        n = 300
        t = np.arange(n) / 50
        arm = np.sin(t + i / 5)
        tick = 0.0015                                        # one step of the encoder
        if used:                                             # squeezes an object at 0.3, later closes on nothing
            grip = np.select([(t > 2) & (t < 4), t > 5], [0.3, 0.05], 1.0) + rng.integers(0, 2, n) * tick
            cmd = np.select([(t > 2) & (t < 4), t > 5], [0.05, 0.05], 1.0)
        else:                                                # closes in the first half second, then only noise
            grip = -0.13 + 0.07 * np.exp(-t * 40) + (rng.random(n) < 0.03) * tick * (1 if i == 5 else -1)
            cmd = -0.16 + 0.02 * np.exp(-t * 40) - (rng.random(n) < 0.03) * tick * 2
        if flipped == i:
            grip, cmd = 1.3 - grip, 1.3 - cmd
        s, a = np.stack([arm, grip], 1), np.stack([np.roll(arm, -2), cmd], 1)
        eps.append(Episode(index=i, fps=50.0, t=t, frame_index=np.arange(n), signals={"observation.state": s, "action": a},
                           names={"observation.state": names, "action": names}, videos=[], expected_length=n))
    return Dataset(root="x", fmt="lerobot", version="v3.0", fps=50.0, episodes=eps, features={}, stats={})


def _flips(ds):
    return [f.episode for f in run_audit(ds, video=False).findings if f.code == "gripper.polarity_flip"]


def _direction(ds):
    return [f.code for f in run_audit(ds, video=False).findings if f.code in ("gripper.convention", "gripper.unknown")]


def test_an_idle_gripper_has_no_direction():
    ds = _dataset(used=False)
    assert _flips(ds) == []
    assert _direction(ds) == ["gripper.unknown"]


@pytest.mark.parametrize("bad", [None, 4])
def test_a_flipped_episode_of_a_used_gripper_is_still_found(bad):
    ds = _dataset(used=True, flipped=bad)
    assert _direction(ds) == ["gripper.convention"]
    assert _flips(ds) == ([] if bad is None else [bad])


@pytest.mark.parametrize("other", ["scaled", "glitch"])
def test_one_bad_episode_does_not_hide_a_flipped_one(other):
    ds = _dataset(used=True, flipped=4)
    if other == "scaled":
        ds.episodes[7].state[:, 1] *= 57.3
        ds.episodes[7].action[:, 1] *= 57.3
    else:
        ds.episodes[2].state[100, 1] = 1e4
    assert _flips(ds) == [4]
    assert _scales(ds) == ([7] if other == "scaled" else [])


def _scales(ds):
    return [f.episode for f in run_audit(ds, video=False).findings if f.code == "gripper.scale_mixed" and f.severity == "error"]


def test_a_gripper_used_in_one_episode_only_is_not_on_another_scale():
    ds = _dataset(used=False)
    for e in ds.episodes:                                    # rests at 0.05, as on the real robot
        e.state[:, 1] += 0.18
        e.action[:, 1] += 0.24
    e = ds.episodes[7]
    opens = np.where((e.t > 4) & (e.t < 5.5), 0.62, 0.0)
    e.state[:, 1] += opens
    e.action[:, 1] += opens * 0.9
    assert _scales(ds) == []


def test_an_episode_in_other_units_is_still_found():
    ds = _dataset(used=True)
    ds.episodes[7].state[:, 1] *= 57.3
    ds.episodes[7].action[:, 1] *= 57.3
    assert _scales(ds) == [7]


@pytest.mark.parametrize("offset", [5, 30, 300])
def test_other_units_are_found_far_from_zero(offset):
    ds = _dataset(used=True)
    for e in ds.episodes:
        e.state[:, 1] += offset
        e.action[:, 1] += offset
    ds.episodes[7].state[:, 1] *= 57.3
    ds.episodes[7].action[:, 1] *= 57.3
    assert _scales(ds) == [7]
