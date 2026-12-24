"""Recordings of an odd shape: a name without a column, no readings in some episodes, no rows at all. A check that
stops on one of them reports nothing about all the others."""
import numpy as np
import pytest

from lampic.engine import run_audit
from lampic.schema import Dataset, Episode, VideoRef

S, A = "observation.state", "action"


def episode(i, n, signals, names, videos=()):
    return Episode(i, 10.0, np.arange(n) / 10, np.arange(n), signals, names, list(videos))


def audit(eps, **k):
    found = run_audit(Dataset("mem", "mcap", "1", 10.0, eps), workers=1, **k).findings
    assert not [f.message for f in found if f.code.endswith("check_failed")]
    return found


def camera(times):
    cv2 = pytest.importorskip("cv2")
    png = cv2.imencode(".png", np.tile(np.arange(128, dtype=np.uint8), (96, 1)))[1].tobytes()
    return VideoRef("front", "frames", frames=[(float(t), png) for t in times])


def test_a_gripper_command_with_a_name_and_no_column():
    u = np.linspace(0, 1, 40)
    names = ["elbow", "gripper"]
    audit([episode(0, 40, {S: np.column_stack([u, 1 - u]), A: u[:, None]}, {S: names, A: names})])


def test_a_named_command_that_was_never_recorded():
    audit([episode(0, 40, {S: np.linspace(0, 1, 40)[:, None]}, {S: ["gripper"], A: ["gripper"]})])


def test_gripper_columns_that_only_some_episodes_have_still_give_the_direction():
    """The episodes that hold the command are read, whatever the others lack."""
    from lampic.checks.gripper import infer
    from lampic.context import build_context
    x = np.interp(np.arange(60), [0, 20, 40, 59], [1.0, 1.0, 0.2, 0.2])
    eps = [episode(i, 60, {S: x[:, None], **({A: x[:, None] * 0.98} if i else {})}, {S: ["gripper"], A: ["gripper"]})
           for i in range(4)]
    ds = Dataset("mem", "mcap", "1", 10.0, eps)
    assert infer(ds, build_context(ds), None)["gripper"]["action_joint"] == 0


def test_resting_grippers_whose_commands_are_all_missing():
    z, ramp = np.zeros(40), np.linspace(0, 1, 40)
    pairs = [(z, z * np.nan), (z, z * np.nan), (ramp, ramp), (z + 1, z + 1)]
    audit([episode(i, 40, {S: x[:, None], A: u[:, None]}, {S: ["gripper"], A: ["gripper"]}) for i, (x, u) in enumerate(pairs)])


def test_camera_delay_when_half_of_the_episodes_have_no_readings():
    u, eps = np.linspace(0, 1, 40), []
    for i in range(2):
        signals, names = {A: u[:, None]}, {A: ["elbow"]}
        if i == 0:
            signals[S], names[S] = np.column_stack([u, 1 - u]), ["elbow", "shoulder"]
        eps.append(episode(i, 40, signals, names, [camera(np.arange(40) / 10)]))
    audit(eps)


def test_the_split_when_half_of_the_episodes_have_no_readings():
    eps = []
    for i in range(12):
        q = ((np.arange(24) + i) / 40)[:, None]
        eps.append(episode(i, 24, {A: q, **({S: q.copy()} if i < 6 else {})}, {A: ["elbow"], S: ["elbow"]}, [camera([0])]))
    audit(eps)


@pytest.mark.parametrize("feat", [S, A])
def test_a_signal_without_any_column_is_no_signal(feat):
    audit([episode(0, 24, {feat: np.empty((24, 0))}, {})], grippers=["gripper"])
    q = np.linspace(0, 1, 24)[:, None]
    found = audit([episode(i, 24, {feat: q if i else np.empty((24, 0))}, {feat: ["elbow"]}) for i in range(4)])
    assert [(f.episode, f.severity) for f in found if f.code == "schema.missing_signal"] == [(0, "error")]


@pytest.mark.parametrize("feat", [S, A])
@pytest.mark.parametrize("rows, said", [(0, "0 rows"), (1, "1 row "), (2, "2 rows"), (99, "99 rows")])
def test_fewer_rows_than_times_is_an_error_of_that_episode(feat, rows, said):
    moves = [np.linspace(1, 2 + 0.3 * i, 100)[:, None] for i in range(4)]
    moves[3] = moves[3][:rows]
    found = audit([episode(i, 100, {feat: q}, {feat: ["elbow"]}) for i, q in enumerate(moves)])
    f, = [f for f in found if f.code == "schema.shape_mismatch"]
    assert (f.episode, f.severity) == (3, "error") and f"{feat} has {said}" in f.message and "100 timestamps" in f.message
    assert {f.episode for f in found if f.severity == "error"} == {3}      # and the others are still looked at


def test_every_mix_of_odd_shapes_gets_through_all_checks():
    pool = ["shoulder", "gripper", "left_gripper", "right_gripper", "base_vx", "left_j1", "torque_1", "x", "finger_1"]
    for seed in range(150):
        r = np.random.default_rng(seed)
        n, ws, wa = int(r.choice([1, 3, 20, 60])), int(r.choice([0, 1, 2, 7])), int(r.choice([0, 1, 2, 7]))
        names = {S: list(r.choice(pool, ws + r.integers(2))), A: list(r.choice(pool, wa + r.integers(2)))}
        eps = []
        for i in range(int(r.choice([1, 3, 8]))):
            signals = {}
            for feat, w in ((S, ws), (A, wa)):
                if r.random() < 0.85:
                    x = np.cumsum(r.normal(size=(n if r.random() < 0.9 else int(r.integers(3)), w)), axis=0)
                    x[r.random(x.shape) < r.choice([0, 0.3, 1])] = r.choice([np.nan, np.inf, 0.0])
                    signals[feat] = x
            eps.append(episode(i, n, signals, {k: list(map(str, v)) for k, v in names.items()}))
        audit(eps, grippers=[None, ["gripper"], ["5"]][r.integers(3)])


def test_one_empty_table_of_readings_does_not_hide_the_episodes_without_any():
    u = np.linspace(0, 1, 40)[:, None]
    eps = [episode(i, 40, {A: u * (1 + i / 50), **({S: u * (1 + i / 50)} if i < 5 else {S: u[:, :0]} if i == 5 else {})}, {S: ["elbow"], A: ["elbow"]})
           for i in range(10)]
    assert sorted(f.episode for f in audit(eps) if f.code == "schema.missing_signal") == [5, 6, 7, 8, 9]


def test_a_touch_sensor_without_a_column_is_named():
    u, touch = np.linspace(0, 1, 40)[:, None], "observation.tactile"
    eps = [episode(i, 40, {S: u * (1 + i / 50), A: u * (1 + i / 50), touch: np.ones((40, 8 * (i != 3))) * u}, {S: ["elbow"], A: ["elbow"]}) for i in range(6)]
    assert [(f.episode, "0 channels" in f.message) for f in audit(eps) if f.code == "schema.shape_mismatch"] == [(3, True)]


def test_one_broken_recording_does_not_speak_for_the_rest():
    """Seven good ones have an empty table of faults. The one with a fault in it broke off after two rows."""
    from lampic.engine import run_audit
    from lampic.schema import Dataset, Episode
    eps = []
    for i in range(8):
        t = np.arange(2 if i == 7 else 120) / 20
        x = np.sin(1.3 * t + i)[:, None]
        eps.append(Episode(i, 20.0, t, np.arange(len(t)), {"observation.state": x, "action": x, "debug.faults": np.zeros((len(t), int(i == 7)))},
                           {"observation.state": ["elbow"], "action": ["elbow"]}, []))
    assert run_audit(Dataset("mem", "lerobot", "v2.1", 20.0, eps), workers=1).quarantined == [7]
