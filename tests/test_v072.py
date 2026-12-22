"""0.7.2: stats.json percentiles far wider than the data, and hands a dataset marks as "not found"."""

import numpy as np
from test_v056 import _ds, _ep

from lampic.checks import integrity, kinematics, norm, stats
from lampic.context import build_context
from lampic.engine import run_audit
from lampic.schema import Episode

WIDE = "flat.quantiles_too_wide"


# ---- q01..q99 much wider than the data ----

def _rank(x, q):
    s = np.sort(x, axis=0)
    return s[int(np.ceil(q * len(x) - 1e-9)) - 1]


def _merged(eps, feat="action"):
    """What LeRobot writes: the lowest q01 and the highest q99 of any single episode."""
    x = [e.signals[feat] for e in eps]
    return {feat: {"q01": np.min([_rank(v, 0.01) for v in x], axis=0),
                   "q99": np.max([_rank(v, 0.99) for v in x], axis=0)}}


def _reach_eps(n_eps=120, odd=(5, ), n=200, scale=6.0):
    """Two joints. In the ODD episodes joint 'reach' travels SCALE times further than in the others."""
    eps = []
    for i in range(n_eps):
        t = np.linspace(0, 6 * np.pi, n) + i
        k = scale if i in odd else 1.0
        a = np.column_stack([k * 0.1 * np.sin(t), np.cos(t)])
        eps.append(_ep(i, a.copy(), a, ["reach", "lift"], ["reach", "lift"]))
    return eps


def _norm(eps, st, **ctx_kw):
    ds = _ds(eps, stats=st)
    ctx = build_context(ds)
    for k, v in ctx_kw.items():
        setattr(ctx, k, v)
    return [f for f in norm.check_norm(ds, ctx) if f.code == WIDE]


def test_merged_percentiles_much_wider_than_the_data_are_reported_with_the_cause():
    eps = _reach_eps()
    out = _norm(eps, _merged(eps))
    assert len(out) == 1, out
    f = out[0]
    assert f.severity == "warn" and f.episode is None
    assert "reach" in f.message and "lift" not in f.message
    assert "each episode's own" in f.message and "lampic export" in f.message
    assert 4 < f.value < 8


def test_wide_percentiles_from_elsewhere_do_not_blame_the_merge():
    eps = _reach_eps(odd=())
    out = _norm(eps, {"action": {"q01": [-0.5, -1.0], "q99": [0.5, 1.0]}})
    assert len(out) == 1 and "each episode's own" not in out[0].message, out


def test_normal_lerobot_merge_is_quiet():
    """Healthy public sets land at 1.0 to 1.5 times the real range: how LeRobot merges, not a fault."""
    eps = _reach_eps(scale=1.5)
    assert not _norm(eps, _merged(eps))


def test_exact_percentiles_are_quiet():
    eps = _reach_eps()
    X = np.concatenate([e.action for e in eps])
    assert not _norm(eps, {"action": {"q01": np.percentile(X, 1, axis=0), "q99": np.percentile(X, 99, axis=0)}})


def test_wide_percentiles_that_protect_a_rare_move_are_quiet():
    """A gripper that opens in 1 of 200 episodes: the real percentiles are 0..0.01, so recomputing them
    would throw the opening out to |y| ~ 200. The wide merged range is the right one here."""
    rng = np.random.default_rng(0)
    eps = []
    for i in range(200):
        g = rng.uniform(0, 0.01, 200)
        if i == 7:
            g[50:150] = 1.0
        a = np.column_stack([np.sin(np.linspace(0, 6, 200)), g])
        eps.append(_ep(i, a.copy(), a, ["arm", "grip"], ["arm", "grip"]))
    assert not _norm(eps, _merged(eps))


def test_parked_joint_noise_is_not_a_wide_range():
    """The arm that stays home reads sensor noise; its range is noise too, so 3x of it means nothing."""
    rng = np.random.default_rng(0)
    eps = []
    for i in range(20):
        t = np.linspace(0, 6, 300) + i
        still = -0.087 + 1e-4 * rng.normal(0, 1, 300) + (5e-4 if i == 3 else 0)
        a = np.column_stack([np.sin(t), np.cos(t), still])
        eps.append(_ep(i, a.copy(), a, ["a", "b", "parked"], ["a", "b", "parked"]))
    assert not _norm(eps, _merged(eps))


def test_a_subset_of_episodes_is_not_compared():
    eps = _reach_eps()
    assert not _norm(eps, _merged(eps), all_loaded=False)


# ---- hands the dataset says were not found ----

SIDE = ["x", "y", "z", "r1x", "r1y", "r1z", "pinch"]
HANDS = [f"left_{c}" for c in SIDE] + [f"right_{c}" for c in SIDE]


def _hand_ep(i, gone=(), lost=(), flag="observation.hands.valid", shift=1, n=150):
    """GONE: (hand, start, stop) stretches the dataset marks as not found and fills with zeros.
    LOST: the same zeros with nothing marking them. The action is the next frame's hand pose."""
    rng = np.random.default_rng(i)
    t = np.linspace(0, 5, n)[:, None] + i
    k = np.arange(1, 15)
    A = 0.4 + 0.1 * k + 0.1 * np.sin(t * (0.5 + 0.1 * k)) + rng.normal(0, 1e-3, (n, 14))
    V = np.ones((n, 2))
    for h, a, b in list(gone) + list(lost):
        A[a:b, 7 * h: 7 * h + 7] = 0.0
    for h, a, b in gone:
        V[a + shift: b + shift, h] = 0.0
    e = Episode(index=i, fps=15.0, t=np.arange(n) / 15.0, frame_index=np.arange(n),
                signals={"action": A}, names={"action": list(HANDS)}, videos=[])   # no robot state at all
    if flag:
        e.signals[flag] = V
        e.names[flag] = ["left", "right"]
    return e


GONE = {0: [(0, 0, 12)], 1: [(0, 40, 70), (1, 60, 80)], 2: [(1, 100, 150)], 3: [(1, 30, 32)],
        5: [(0, 20, 60), (1, 20, 60)]}


def _zero_findings(ds):
    ctx = build_context(ds)
    return [f for f in kinematics.check_spikes(ds, ctx) + kinematics.check_pose_targets(ds, ctx)
            if f.code.startswith("spikes.") and f.episode is not None]


def test_marked_missing_hands_are_not_faults():
    ds = _ds([_hand_ep(i, GONE.get(i, ())) for i in range(10)])
    assert not _zero_findings(ds), [(f.episode, f.code, f.message) for f in _zero_findings(ds)]


def test_flag_on_the_same_frame_works_too():
    ds = _ds([_hand_ep(i, GONE.get(i, ()), shift=0) for i in range(10)])
    assert not _zero_findings(ds)


def test_marked_missing_hands_are_said_once_for_the_dataset():
    ds = _ds([_hand_ep(i, GONE.get(i, ())) for i in range(10)])
    r = run_audit(ds, video=False)
    out = [f for f in r.findings if f.code == "integrity.marked_missing"]
    assert len(out) == 1 and out[0].episode is None and out[0].severity == "warn"
    assert "observation.hands.valid" in out[0].message and "action" in out[0].message
    assert not r.quarantined, [f.message for f in r.findings if f.severity == "error"]


def test_a_real_dropout_in_a_set_with_missing_hands_is_still_caught():
    """Zeros the flag does not explain are still a dropped message."""
    eps = [_hand_ep(i, GONE.get(i, ())) for i in range(10)]
    eps[8] = _hand_ep(8, lost=[(0, 50, 55), (1, 50, 55)])
    eps[9] = _hand_ep(9, lost=[(1, 90, 100)])
    got = {(f.episode, f.code) for f in _zero_findings(_ds(eps))}
    assert (8, "spikes.zero_frame") in got
    assert (9, "spikes.pose_zero") in got
    assert {e for e, _ in got} == {8, 9}


def test_without_a_flag_the_zeros_are_still_reported():
    ds = _ds([_hand_ep(i, GONE.get(i, ()), flag=None) for i in range(10)])
    got = {(f.episode, f.code) for f in _zero_findings(ds)}
    assert (5, "spikes.zero_frame") in got and (1, "spikes.pose_zero") in got


def test_a_flag_that_does_not_line_up_explains_nothing():
    """A 'valid' column that is about something else must not silence real dropouts."""
    eps = [_hand_ep(i, lost=GONE.get(i, ())) for i in range(10)]
    for e in eps:
        e.signals["observation.hands.valid"][5:9] = 0.0
    got = {f.code for f in _zero_findings(_ds(eps))}
    assert "spikes.zero_frame" in got and "spikes.pose_zero" in got
    assert not integrity.check_marked_missing(_ds(eps), build_context(_ds(eps)))


def test_a_missing_hand_is_not_a_still_robot():
    """Both hands out of view for 5 s: nothing was measured, so nobody was seen standing still."""
    ds = _ds([_hand_ep(i, [(0, 0, 75), (1, 0, 75)] if i == 4 else GONE.get(i, ())) for i in range(10)])
    out = [f for f in stats.check_idle(ds, build_context(ds)) if f.episode is not None]
    assert not out, [(f.episode, f.message) for f in out]


def test_a_robot_arm_flag_does_not_excuse_a_dead_encoder():
    """A robot's own 'state valid' column going to 0 next to zeros is a lost encoder, not a hand out of view."""
    ds = _ds([_hand_ep(i, GONE.get(i, ()), flag="observation.arm.valid") for i in range(10)])
    assert "spikes.zero_frame" in {f.code for f in _zero_findings(ds)}


def test_marked_missing_hands_in_the_state_are_not_dead_encoders():
    """The same hand pose stored as observation.state: long zero stretches are not a stuck encoder."""
    eps = [_hand_ep(i, GONE.get(i, ()), shift=0) for i in range(10)]
    for e in eps:
        e.signals["observation.state"], e.names["observation.state"] = e.signals.pop("action"), e.names.pop("action")
    ds = _ds(eps)
    assert not integrity.check_frozen_encoder(ds, build_context(ds))
    for e in eps:
        del e.signals["observation.hands.valid"]
    ds = _ds(eps)
    assert integrity.check_frozen_encoder(ds, build_context(ds)), "without the flag they are still reported"
