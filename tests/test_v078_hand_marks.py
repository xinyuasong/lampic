"""0.7.8: a lost hand that the recording marks right beside its points (x, y, z, confidence) is a good recording."""

import numpy as np
import pytest

from lampic.engine import run_audit
from lampic.schema import Dataset, Episode

T, FPS = 300, 30
GONE = slice(60, 96)                 # 1.2 s
KEY = "observation.left_hand_keypoints"
BOTH = "observation.hand_keypoints"


def _hand(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(T)[:, None, None] / FPS
    return rng.normal(size=(1, 21, 3)) * 0.05 + 0.1 * np.sin(t * [1.0, 1.3, 0.7] + seed) + rng.normal(size=(T, 21, 3)) * 0.001


def _lost(seed: int, keeps: bool) -> np.ndarray:
    P = _hand(seed)
    P[GONE] = P[59] if keeps else 0
    return P


def _score(seed: int, zero: bool = True) -> np.ndarray:
    """A confidence per point. Single points drop out now and then, all of them while the hand is gone."""
    rng = np.random.default_rng(seed)
    c = rng.uniform(0.6, 1, (T, 21))
    c[rng.random((T, 21)) < 0.05] = 0
    if zero:
        c[GONE] = 0
    return c


def _beside(P, c):
    return np.concatenate([P, c[..., None]], 2).reshape(T, -1)


def _names(word, side=""):
    return [f"{side}p{i}_{x}" for i in range(21) for x in ("x", "y", "z", word)]


def _audit(signals, names):
    ep = Episode(0, FPS, np.arange(T) / FPS, None, signals, names, [])
    return run_audit(Dataset(".", "lerobot", "v3.0", FPS, [ep], robot_type="human"), video=False)


def _bad(a):
    return sorted({f.code for f in a.episode_findings(0) if f.code in ("integrity.hands_unmarked", "integrity.hands_held")})


WORDS = ("conf", "confidence", "score", "valid", "visible", "visibility", "present", "detected", "tracked", "mask")


@pytest.mark.parametrize("word", WORDS)
@pytest.mark.parametrize("keeps", [False, True], ids=["zeros", "keeps the last pose"])
def test_one_mark_per_point(word, keeps):
    a = _audit({KEY: _beside(_lost(0, keeps), _score(0))}, {KEY: _names(word)})
    assert not a.quarantined and not _bad(a)


@pytest.mark.parametrize("word", WORDS)
@pytest.mark.parametrize("keeps", [False, True], ids=["zeros", "keeps the last pose"])
def test_one_mark_for_the_hand_after_its_points(word, keeps):
    c = _score(0).max(axis=1)
    a = _audit({KEY: np.c_[_lost(0, keeps).reshape(T, -1), c]}, {KEY: [f"p{i}_{x}" for i in range(21) for x in "xyz"] + [word]})
    assert not a.quarantined and not _bad(a)


@pytest.mark.parametrize("sides", [("left_", "right_"), ("a", "b")], ids=["named", "unnamed halves"])
@pytest.mark.parametrize("keeps", [False, True], ids=["zeros", "keeps the last pose"])
def test_two_hands_in_one_feature(sides, keeps):
    X = np.c_[_beside(_lost(0, keeps), _score(0)), _beside(_hand(1), _score(1, zero=False))]
    names = {BOTH: _names("conf", sides[0]) + _names("conf", sides[1])}
    a = _audit({BOTH: X}, names)
    assert not a.quarantined and not _bad(a)
    # the other hand's marks say nothing about this one
    X = np.c_[_beside(_lost(0, keeps), _score(0, zero=False)), _beside(_hand(1), _score(1))]
    a = _audit({BOTH: X}, names)
    assert a.quarantined == [0] and _bad(a)


@pytest.mark.parametrize("word", WORDS)
@pytest.mark.parametrize("sure", [True, False], ids=["always 1", "a lively score"])
@pytest.mark.parametrize("keeps", [False, True], ids=["zeros", "keeps the last pose"])
def test_marks_that_go_on_claiming_a_hand_excuse_nothing(word, sure, keeps):
    c = np.ones((T, 21)) if sure else _score(0, zero=False)
    a = _audit({KEY: _beside(_lost(0, keeps), c)}, {KEY: _names(word)})
    assert a.quarantined == [0] and _bad(a) == ["integrity.hands_held" if keeps else "integrity.hands_unmarked"]


def test_a_mark_in_a_feature_of_its_own_covers_a_kept_pose():
    a = _audit({KEY: _lost(0, True).reshape(T, -1), "observation.left_hand_confidence": _score(0).max(axis=1)[:, None]}, {})
    assert not a.quarantined and not _bad(a)


def test_only_the_marked_gap_is_excused():
    P, c = _lost(0, False), _score(0)
    P[200:240] = 0                    # nobody marks this one
    a = _audit({KEY: _beside(P, c)}, {KEY: _names("conf")})
    assert a.quarantined == [0] and _bad(a) == ["integrity.hands_unmarked"]


def test_points_called_tracked_are_still_points():
    names = [f"tracked_hand_p{i}_{x}" for i in range(21) for x in "xyz"]
    a = _audit({KEY: _lost(0, False).reshape(T, -1)}, {KEY: names})
    assert a.quarantined == [0] and _bad(a) == ["integrity.hands_unmarked"]


@pytest.mark.parametrize("digits", [2, 3, 4, None])
def test_an_idle_gripper_is_found_when_its_rotation_was_rounded(digits):
    rng = np.random.default_rng(0)
    t = np.arange(180) / 30
    for _ in range(20):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        q = q if digits is None else np.round(q, digits)
        ep = Episode(0, 30, t, None, {"observation.state": np.full((180, 1), 0.04),
                                      "observation.left_gripper_pose": np.tile(np.r_[0.3, 0, 0.1, q], (180, 1))},
                     {"observation.state": ["gripper"]}, [])
        a = run_audit(Dataset(".", "lerobot", "v3.0", 30, [ep], robot_type="human"), video=False)
        assert a.quarantined == [0]


@pytest.mark.parametrize("keeps", [False, True], ids=["zeros", "keeps the last pose"])
@pytest.mark.parametrize("names", [None, "numbers"])
def test_a_confidence_after_each_point_is_seen_without_names(keeps, names):
    one = _beside(_lost(0, keeps), _score(0))
    two = np.c_[one, _beside(_hand(1), _score(1, zero=False))]
    for key, X in ((KEY, one), (BOTH, two)):
        a = _audit({key: X}, {key: [f"kp_{j}" for j in range(X.shape[1])]} if names else {})
        assert not a.quarantined and not _bad(a)
    # it goes on claiming a hand
    a = _audit({KEY: _beside(_lost(0, keeps), _score(0, zero=False))}, {})
    assert a.quarantined == [0] and _bad(a)


def test_a_rotation_per_joint_is_no_confidence():
    Q = np.concatenate([_hand(0), np.ones((T, 21, 1))], 2)
    Q /= np.linalg.norm(Q, axis=2, keepdims=True)            # x, y, z, w with w above 0
    Q[GONE] = 0
    a = _audit({KEY: Q.reshape(T, -1)}, {})
    assert a.quarantined == [0] and _bad(a) == ["integrity.hands_unmarked"]


def test_two_hands_in_the_picture_are_84_columns_too():
    uv = np.concatenate([_hand(0), _hand(1)], 1)[..., :2]
    uv = (uv - uv.min()) / (uv.max() - uv.min()) * 0.8 + 0.1       # places in the picture, from 0 to 1
    uv[GONE] = 0
    a = _audit({BOTH: uv.reshape(T, -1)}, {})
    assert a.quarantined == [0] and _bad(a) == ["integrity.hands_unmarked"]
