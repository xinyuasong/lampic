"""All joint readings of an arm stop at once, and a second or more later they jump to where the arm is by then. A stop alone
is a pause and a jump alone is another fault, so most tests here are recordings that must stay out of it."""
import numpy as np
import pytest

from lampic.context import build_context
from lampic.engine import run_audit
from lampic.live.supervisor import LiveSupervisor, format_one_line
from lampic.report.html_report import hold_heading
from lampic.schema import Dataset, Episode

FPS = 15.0
CODE = "integrity.froze_then_jumped"
NAMES = [f"joint_{j}" for j in range(7)] + ["gripper"]
TWO = [f"{s}_{n}" for s in ("left", "right") for n in ("waist", "shoulder", "elbow", "wrist", "gripper")]
A, B = 120, 165       # the rows in which the readings stand still, 3 s


def _take(i, n=300, fps=FPS, noise=1e-5):
    """Seven joints in radians that follow their command two rows later, and a gripper that opens and closes."""
    t, rng = np.arange(n) / fps, np.random.default_rng(i)
    u = np.column_stack([.5 * np.sin(.7 * t + j + .1 * i) + .15 * np.sin(1.9 * t + 2 * j) + .2 * j - 1.2 for j in range(7)]
                        + [((np.arange(n) // 60) % 2).astype(float)])
    x = np.vstack([u[:1], u[:1], u[:-2]])
    x[:, :7] += rng.normal(0, noise, (n, 7))
    return x, u


def _pause(x, u, a, b):
    """The person stops here: everything after row A happens B - A rows later, and meanwhile nothing changes at all."""
    k = np.r_[np.arange(a), np.full(b - a, a), np.arange(a, len(x) - (b - a))]
    return x[k].copy(), u[k].copy()


def _freeze(x, a=A, b=B, cols=slice(0, 7)):
    x[a:b, cols] = x[a, cols]


def _ds(last, good=_take, names=NAMES, fps=FPS, anames=None, robot=None):
    takes = [good(i) for i in range(6)] + [last]
    eps = []
    for i, (x, u) in enumerate(takes):
        signals, called = {}, {}
        if x is not None:
            signals["observation.state"], called["observation.state"] = np.asarray(x, dtype=float), names
        if u is not None:
            signals["action"], called["action"] = np.asarray(u, dtype=float), anames or names
        n = len(next(iter(signals.values())))
        eps.append(Episode(i, fps, np.arange(n) / fps, np.arange(n), signals, called, []))
    ds = Dataset("mem", "mcap", "1", fps, eps)
    ds.robot_type = robot
    return ds


def _all(ds):
    return run_audit(ds, video=False, workers=1).findings


def _froze(ds):
    return [f for f in _all(ds) if f.code == CODE]


# ---- the fault

def test_readings_that_froze_while_the_arm_moved_on():
    x, u = _take(6)
    _freeze(x)
    (f,) = _froze(_ds((x, u)))
    far = np.degrees(np.abs(x[B, :7] - x[A, :7]).max())
    assert (f.episode, f.severity, f.frames) == (6, "error", (A, B - 1))
    assert f.message.startswith(f"all joint readings froze from 8.0 s to 11.0 s, then jumped {far:.0f} degrees")
    assert "lost" not in f.message and f.value == pytest.approx(3.0)


def test_an_arm_that_stands_after_the_jump_like_the_real_ones():
    """Stopped by its safety controller, the arm creeps on for a few degrees. The first new reading says so, and then it stands."""
    x, u = _take(6)
    _freeze(x)
    x[B:, :7] = x[A, :7] + np.array([-.1, .03, .08, 0, -.02, .05, 0]) + 1e-4 * np.arange(len(x) - B)[:, None]
    u[B:, :7] = u[B, :7]
    (f,) = _froze(_ds((x, u)))
    assert "jumped 6 degrees" in f.message and f.joint == "joint_0"


def test_what_the_arm_does_long_after_the_jump_says_nothing():
    """It stands for two seconds after the jump, exactly still, and then goes on at full speed."""
    x, u = _take(6)
    _freeze(x)
    x[B:, :7] += .1 - x[B, :7] + x[A, :7]
    x[B:B + 30], u[B:B + 30] = x[B], u[B]
    assert len(_froze(_ds((x, u)))) == 1


def test_a_command_that_is_worked_out_from_the_reading():
    """Some recorders store the reading plus a step as the command. It then jumps too, one row before the reading does."""
    def steps(i, stop=False):
        x, u = _take(i)
        if stop:
            _freeze(x)
        u[:-1, :7] = x[1:, :7] + .05 * np.sin(np.arange(299) / 7 + i)[:, None]
        return x, u
    assert len(_froze(_ds(steps(6, True), good=steps))) == 1


def test_the_gripper_may_go_on_meanwhile():
    x, u = _take(6)
    _freeze(x)
    x[A:B, 7] = np.linspace(0, 1, B - A)
    assert len(_froze(_ds((x, u)))) == 1


def test_two_freezes_are_one_finding():
    x, u = _take(6)
    _freeze(x)
    _freeze(x, 220, 242)
    (f,) = _froze(_ds((x, u)))
    assert "froze from 8.0 s to 11.0 s" in f.message and "Also from 14.7 s to 16.1 s" in f.message


def test_degrees_stay_degrees():
    x, u = _take(6)
    _freeze(x)
    turn = np.r_[np.full(7, 180 / np.pi), 1]
    ds = _ds((x * turn, u * turn), good=lambda i: tuple(y * turn for y in _take(i)), names=[f"joint_{j}_deg" for j in range(7)] + ["gripper"])
    (f,) = _froze(ds)
    assert f"jumped {np.degrees(np.abs(x[B, :7] - x[A, :7]).max()):.0f} degrees" in f.message


def test_no_degrees_for_numbers_of_another_unit():
    """Servo positions from -100 to 100, or metres: the message gives the numbers as they are."""
    x, u = _take(6)
    _freeze(x)
    names = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "a.pos", "b.pos", "gripper.pos"]
    (f,) = _froze(_ds((x * 40, u * 40), good=lambda i: tuple(40 * y for y in _take(i)), names=names))
    assert "degrees" not in f.message and "% of its range" in f.message


def _two(i, n=300):
    x, u = _take(i, n)
    y, v = _take(i + 50, n)
    pick = [0, 1, 2, 3, 7]
    return np.hstack([x[:, pick], y[:, pick]]), np.hstack([u[:, pick], v[:, pick]])


def test_one_arm_of_two_froze_and_jumped():
    x, u = _two(6)
    _freeze(x, cols=slice(5, 9))
    (f,) = _froze(_ds((x, u), good=_two, names=TWO))
    assert f.message.startswith("all right arm joint readings froze from 8.0 s to 11.0 s, then jumped")


def test_both_arms_at_once_are_one_finding():
    x, u = _two(6)
    _freeze(x, cols=[0, 1, 2, 3, 5, 6, 7, 8])
    (f,) = _froze(_ds((x, u), good=_two, names=TWO))
    assert f.message.startswith("all joint readings froze") and "Also" not in f.message


def test_a_command_of_another_kind():
    """The command is a speed of the hand. It says as well that somebody drove on."""
    def speeds(i):
        x, u = _take(i)
        return x, np.column_stack([np.gradient(u[:, j]) * FPS for j in range(6)] + [u[:, 7]])
    x, u = speeds(6)
    _freeze(x)
    vel = [f"ee_vel_{c}" for c in ("x", "y", "z", "rx", "ry", "rz")] + ["gripper"]
    assert len(_froze(_ds((x, u), good=speeds, anames=vel))) == 1


# ---- nothing is said twice

def test_the_same_seconds_are_reported_once():
    x, u = _take(6)
    _freeze(x, 100, 190)        # 6 s: long enough for the check of single joints, and a jump for check_spikes
    here = [f for f in _all(_ds((x, u))) if f.episode == 6 and f.frames and f.frames[0] <= 191 and f.frames[1] >= 100
            and f.severity != "info"]
    assert [f.code for f in here] == [CODE]


def test_a_single_dead_encoder_is_still_its_own_finding():
    x, u = _take(6)
    _freeze(x, 100, 190, cols=2)
    found = _all(_ds((x, u)))
    assert not [f for f in found if f.code == CODE]
    assert [f.joint for f in found if f.code == "integrity.frozen_encoder"] == ["joint_2"]


def test_a_dead_encoder_elsewhere_in_the_same_episode():
    x, u = _take(6)
    _freeze(x)
    _freeze(x, 200, 290, cols=2)
    codes = {f.code for f in _all(_ds((x, u))) if f.episode == 6 and f.severity == "error"}
    assert codes == {CODE, "integrity.frozen_encoder"}


# ---- what a good recording looks like

def test_a_pause():
    assert not _froze(_ds(_pause(*_take(6), A, B)))


def test_a_pause_in_which_the_hand_on_the_leader_arm_trembles():
    x, u = _pause(*_take(6), A, B)
    u[A:B, :7] += np.random.default_rng(1).normal(0, .004, (B - A, 7))
    assert not _froze(_ds((x, u)))


def test_a_pause_in_which_the_command_wanders_and_the_arm_goes_on_from_where_it_stood():
    x, u = _pause(*_take(6), A, B)
    u[A:B, :7] += .15 * np.sin(np.linspace(0, np.pi, B - A))[:, None]
    assert not _froze(_ds((x, u)))


def test_an_arm_that_slips_a_little():
    """The command creeps away, the arm sticks, and then it gives way by less than it goes in one brisk row."""
    x, u = _pause(*_take(6), A, B)
    u[A:, :7] += .15 * np.minimum(np.arange(300 - A) / 45, 1)[:, None]
    x[B:, :7] = x[A, :7] + .02
    u[B:, :7] = u[B - 1, :7]
    assert not _froze(_ds((x, u)))


@pytest.mark.parametrize("wanders", [False, True])
@pytest.mark.parametrize("fps", [15.0, 30.0, 50.0])
def test_a_robot_that_waits_and_then_starts_fast(fps, wanders):
    """The command leaves a little before the arm does, and the arm is at full speed in one row."""
    n = int(20 * fps)
    x, u = _take(6, n, fps)
    a, b, late = int(8 * fps), int(11 * fps), int(.2 * fps)
    x[a:b] = x[a]
    x[b:, :7] = x[a, :7] + .12 * 15 / fps * np.minimum(np.arange(1, n - b + 1), 6)[:, None]
    u[a:b - late] = x[a]
    u[b - late:, :7] = x[a, :7] + .12 * 15 / fps * np.minimum(np.arange(1, n - b + late + 1), 6)[:, None]
    if wanders:
        u[a:b, :7] += .1 * np.sin(np.linspace(0, np.pi, b - a))[:, None]
    assert not _froze(_ds((x, u), good=lambda i: _take(i, n, fps), fps=fps))


def test_a_simulated_arm_that_is_there_in_one_row():
    """The command rests, goes somewhere within a quarter of a second, and the arm stands there in the next row."""
    x, u = _take(6, 1000, 50.0)
    x[400:560], u[400:547] = x[400], x[400]
    u[547:560, :7] = x[400, :7] + .3 * np.linspace(0, 1, 13)[:, None]
    x[560:], u[560:] = u[559], u[559]
    assert not _froze(_ds((x, u), good=lambda i: _take(i, 1000, 50.0), fps=50.0))


@pytest.mark.parametrize("hold", [3, 4, 25, 50])
def test_a_reading_that_is_slower_than_the_rows(hold):
    """State at 15 Hz, or at 1 Hz, in rows at 50 Hz: every value is there HOLD times."""
    def slow(i):
        x, u = _take(i, 1000, 50.0)
        return x[np.arange(1000) // hold * hold], u
    for i in range(6, 12):
        assert not _froze(_ds(slow(i), good=slow, fps=50.0))


def test_a_slow_reading_of_an_arm_that_arrives():
    """One reading in 1.3 s. The last one of the move is a big step after a long stop, and then the arm is nearly there."""
    def slow(i, arrives=False):
        x, u = _take(i)
        if arrives:
            u[135:, :7] = u[135, :7] + .01 * np.sin(np.arange(165) / 9)[:, None]
            x[2:, :7] = u[:-2, :7]
        return x[np.arange(300) // 20 * 20], u
    for i in range(6, 12):
        assert not _froze(_ds(slow(i, True), good=slow))


def test_a_slow_reading_and_a_pause():
    def slow(i, stop=False):
        x, u = _take(i, 1000, 50.0)
        if stop:
            x, u = _pause(x, u, 400, 480)
            u[400:480, :7] += .1 * np.sin(np.linspace(0, np.pi, 80))[:, None]
        return x[np.arange(1000) // 10 * 10], u
    assert not _froze(_ds(slow(6, True), good=slow, fps=50.0))


@pytest.mark.parametrize("tick", [.01, .05, .2])
def test_rounded_readings(tick):
    """A coarse encoder on a slow arm stands still for seconds, and then goes one tick."""
    def coarse(i):
        x, u = _take(i, 900, 15.0)
        t = np.arange(900) / 15
        u[:, :7] = np.column_stack([.5 * np.sin(.06 * t + j) for j in range(7)])
        x[:, :7] = np.round(u[:, :7] / tick) * tick
        return x, u
    for i in range(6, 10):
        assert not _froze(_ds(coarse(i), good=coarse))


@pytest.mark.parametrize("hand", ["rests", "trembles", "drifts", "wanders"])
@pytest.mark.parametrize("rest", [0, 30])
def test_two_recordings_in_one_episode(rest, hand):
    """The first one ends with the arm at rest, the second one starts somewhere else, at rest too."""
    (x, u), (y, v) = _take(6), _take(31)
    x[A - rest - 1:A], u[A - rest - 1:A] = x[A - rest - 1], u[A - rest - 1]
    y[150:150 + rest], v[150:150 + rest] = y[150], v[150]
    if hand == "trembles":
        u[A - rest:A, :7] += np.random.default_rng(1).normal(0, .01, (rest, 7))
    elif hand == "drifts":
        u[A - rest:A, :7] += np.linspace(0, .003, rest)[:, None]
    elif hand == "wanders":
        u[A - rest:A, :7] += np.linspace(0, .08, rest)[:, None]
    assert not _froze(_ds((np.vstack([x[:A], y[150:]]), np.vstack([u[:A], v[150:]]))))


@pytest.mark.parametrize("trembles", [False, True])
def test_a_simulator_that_is_reset(trembles):
    """The arm is done and stands exactly still, then it is back at its starting pose in one row."""
    x, u = _take(6)
    x[A:B], u[A:B] = x[A], u[A]
    if trembles:                    # the policy talks on until the reset
        u[A:B, :7] += .1 * np.sin(np.linspace(0, 3, B - A))[:, None]
    x[B:], u[B:] = x[0], u[0]
    assert not _froze(_ds((x, u)))


def test_a_stop_at_the_very_start_or_end():
    x, u = _take(6)
    _freeze(x, 0, 45)
    assert not _froze(_ds((x, u)))
    x, u = _take(6)
    _freeze(x, 3, 45)               # a few old messages first
    assert not _froze(_ds((x, u)))
    x, u = _take(6)
    _freeze(x, 240, 300)
    assert not _froze(_ds((x, u)))
    x, u = _take(6)
    _freeze(x, 240, 299)            # only the last row is new
    assert not _froze(_ds((x, u)))


def test_grippers_that_snap():
    """The arm holds still while its gripper closes on something, and goes on."""
    x, u = _pause(*_take(6), A, B)
    x[A:140, 7], x[140:B, 7] = 1, 0
    u[A:135, 7], u[135:B, 7] = 1, 0
    assert not _froze(_ds((x, u)))


def test_channels_with_a_few_positions_are_no_joints():
    """Valves that open, half open and close, and only two joints."""
    names = ["joint_0", "joint_1", "valve_a", "valve_b", "valve_c"]

    def valves(i):
        x, u = _take(i)
        k = np.arange(300)
        s = np.column_stack([x[:, :2], (k // 45) % 3, (k // 30) % 3, (k // 60) % 3])
        return s, np.column_stack([u[:, :2], np.roll(s[:, 2:], -1, axis=0)])
    x, u = valves(6)
    _freeze(x, cols=slice(0, 2))
    x[A:B, 2:] = x[A, 2:]
    assert not _froze(_ds((x, u), good=valves, names=names))


@pytest.mark.parametrize("full", [2 * np.pi, 360.0])
def test_an_angle_that_wraps_after_a_pause(full):
    x, u = _pause(*_take(6), A, B)
    u[A:B, :7] += .1 * np.sin(np.linspace(0, np.pi, B - A))[:, None]
    turn = np.r_[np.full(7, full / (2 * np.pi)), 1]
    x, u = x * turn, u * turn
    for j in (4, 6):                # two joints that stood just under half a turn
        x[:, j] += full / 2 - x[A, j]
        x[B:, j] -= full
    assert not _froze(_ds((x, u), good=lambda i: tuple(y * turn for y in _take(i))))


def _hand(kind):
    """Where the hand is, and its rotation written in a way that has two forms for one rotation."""
    def take(i):
        x, u = _take(i)
        n = len(x)
        tilt = .3 * np.sin(np.arange(n) / 9 + i)
        if kind == "rotvec":                # a hand that points down: the turn is close to half a circle
            turn = np.column_stack([np.pi - .1 + .1 * tilt, tilt, .5 * tilt])
        elif kind == "euler":
            turn = np.column_stack([tilt, np.pi / 2 - .3 + .5 * tilt, 1.0 + tilt])
        else:
            q = np.column_stack([1 + 0 * tilt, tilt, .5 * tilt, .2 + tilt])
            turn = q / np.linalg.norm(q, axis=1, keepdims=True)
        return np.column_stack([x[:, :3], turn, x[:, 7]]), u[:, :7]
    return take


@pytest.mark.parametrize("kind", ["rotvec", "euler", "quaternion"])
def test_the_same_rotation_written_the_other_way_round(kind):
    take = _hand(kind)
    x, u = _pause(*take(6), A, B)
    u[A:B, :6] += .1 * np.sin(np.linspace(0, np.pi, B - A))[:, None]
    r = x[B:, 3:-1].copy()
    if kind == "rotvec":
        size = np.linalg.norm(r, axis=1, keepdims=True)
        x[B:, 3:6] = r * (size - 2 * np.pi) / size
    elif kind == "euler":
        x[B:, 3:6] = np.column_stack([r[:, 0] - np.pi, np.pi - r[:, 1], r[:, 2] - np.pi])
    else:
        x[B:, 3:7] = -r
    names = [f"observation.state[{j}]" for j in range(x.shape[1])]
    assert not _froze(_ds((x, u), good=take, names=names, anames=[f"action[{j}]" for j in range(7)]))


def test_a_parked_arm_beside_one_that_works():
    def parked(i):
        x, u = _two(i)
        x[:B, 5:9], u[:B, 5:9] = x[B, 5:9], u[B, 5:9]
        return x, u
    assert not _froze(_ds(parked(6), good=_two, names=TWO))
    x, u = _two(6)          # it waits in the middle, and its own command waits with it
    x[A:B, 5:9], u[A:B, 5:9] = x[A, 5:9], u[A, 5:9]
    x[B:, 5:9] += .3
    assert not _froze(_ds((x, u), good=_two, names=TWO))


def test_without_a_reading_or_without_a_command():
    x, u = _take(6)
    _freeze(u)
    assert not _froze(_ds((None, u), good=lambda i: (None, _take(i)[1])))
    x, u = _take(6)
    _freeze(x)
    assert not _froze(_ds((x, None), good=lambda i: (_take(i)[0], None)))


def test_missing_values():
    x, u = _pause(*_take(6), A, B)
    x[A:B, :7] = np.nan
    x[B + 1, 2] = np.nan
    assert not _froze(_ds((x, u)))
    x, u = _take(6)
    _freeze(x)
    x[B, 3] = np.nan                # one joint is missing in the row of the jump, the others tell
    assert len(_froze(_ds((x, u)))) == 1
    x[:, 4] = np.nan                # a joint that is never there
    assert len(_froze(_ds((x, u)))) == 1


def test_readings_that_fall_to_zero_are_a_dropout():
    x, u = _take(6)
    x[A:B] = 0
    codes = {f.code for f in _all(_ds((x, u))) if f.episode == 6 and f.severity == "error"}
    assert codes and CODE not in codes


@pytest.mark.parametrize("more", [["base_x.vel", "base_theta.vel"], ["base.x", "base.theta"], ["joint_0.current", "joint_1.torque"]])
def test_the_arm_waits_while_other_channels_go_on(more):
    names = [*NAMES[:7], *more]

    def drives(i, stop=False):
        x, u = _take(i)
        if stop:
            x, u = _pause(x, u, A, B)
        v = .3 * np.sin(np.arange(300) / 20)[:, None] * [1.0, .5]
        return np.hstack([x[:, :7], v]), np.hstack([u[:, :7], v])
    assert not _froze(_ds(drives(6, True), good=drives, names=names))
    x, u = drives(6)                # and with an arm that froze, they go on as well
    _freeze(x)
    assert len(_froze(_ds((x, u), good=drives, names=names))) == 1


def test_a_hole_in_the_clock_is_a_hole():
    """The rows of those seconds are gone, and check_schema says so."""
    x, u = _pause(*_take(6), A, B)
    u[A:B, :7] += .1 * np.sin(np.linspace(0, np.pi, B - A))[:, None]
    x[B:, :7] += .4
    ds = _ds((x, u))
    ds.episodes[-1].t[B:] += 2.0
    found = _all(ds)
    assert not [f for f in found if f.code == CODE] and any(f.code == "schema.timestamp_gap" for f in found)


def test_a_person_with_trackers_has_checks_of_their_own():
    x, u = _take(6)
    _freeze(x)
    assert not _froze(_ds((x, u), names=[f"left_wrist_{j}" for j in range(8)], robot="human"))


def test_a_robot_that_steps_and_waits():
    """3 rows a second: the arm stands while the next target is worked out, and is there one row after it comes."""
    def steps(i):
        rng = np.random.default_rng(i)
        goal = np.repeat(np.cumsum(rng.normal(0, .1, (20, 7)), axis=0), 12, axis=0)
        x = np.vstack([goal[:1], goal[:-1]])
        g = np.zeros((len(x), 1))
        return np.hstack([x, g]), np.hstack([goal, g])
    for i in range(6, 10):
        assert not _froze(_ds(steps(i), good=steps, fps=3.0))


# ---- where a person reads it

def test_the_report_and_the_live_line():
    x, u = _take(6)
    _freeze(x)
    (f,) = _froze(_ds((x, u)))
    assert format_one_line(f, FPS) == "joint readings froze 3.0 s, then jumped at 00:11"
    assert hold_heading(f.code) == "Joint readings froze, then jumped"


def test_it_is_said_while_recording():
    sup = LiveSupervisor("sim")
    x, u = _take(6)
    _freeze(x)
    ds = _ds((x, u))
    said = [sup.audit_episode(e) for e in ds.episodes]
    assert [s.verdict == "fail" for s in said] == [False] * 6 + [True]
    assert said[-1].reason.startswith("joint readings froze 3.0 s, then jumped")


def test_an_empty_or_odd_episode():
    build_context(_ds((np.zeros((0, 8)), np.zeros((0, 8)))))
    for last in ((np.zeros((0, 8)), np.zeros((0, 8))), (np.ones((5, 8)), np.ones((5, 8))), (np.ones((300, 8)), np.ones((300, 8)))):
        assert not [f for f in _all(_ds(last)) if f.code == CODE or f.code.endswith(".check_failed")]
