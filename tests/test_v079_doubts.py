"""Real faults that look like the harmless cases of test_v079_rests, _still_arm and _swap: each must still be reported."""
import cv2
import numpy as np
import pytest

from lampic.checks.gripper import check_gripper
from lampic.checks.integrity import _some, _told_to_move, check_frozen_encoder
from lampic.context import build_context
from lampic.engine import run_audit
from lampic.live.supervisor import LiveSupervisor
from lampic.schema import Dataset, Episode, VideoRef

STATE, ACTION = "observation.state", "action"


def _ds(eps, fps):
    return Dataset("mem", "mcap", "1", fps, eps)


def _ep(i, fps, q, names, action=None, anames=None, videos=()):
    t = np.arange(len(q)) / fps
    signals, called = {STATE: q}, {STATE: names}
    if action is not None:
        signals[ACTION], called[ACTION] = action, anames or names
    return Episode(i, fps, t, np.arange(len(q)), signals, called, list(videos))


def _film(key, pictures, fps=10.0, keep=None):
    return VideoRef(key, "frames", frames=[(k / fps, cv2.imencode(".png", p.astype(np.uint8))[1].tobytes())
                                           for k, p in enumerate(pictures) if keep is None or keep(k)])


# ---- swapped wrist cameras: the arm that works hardly moves, or both do

def _stripes(n, level, rows):
    """Stripes that slide in the upper ROWS of 96, on a background of LEVEL."""
    y, x = np.indices((96, 128))
    return [level + 32 * (((x + 4 * j * (y < rows)) // 16) % 2) for j in range(n)]


def _swapped(joints, names, rows=(16, 96), keys=("left_wrist", "right_wrist"), live=False):
    """Five episodes with the same work, and in the last one the two films change places. The episodes that are held."""
    eps, sup = [], LiveSupervisor("sim")
    for i in range(5):
        films = [_stripes(len(joints), 48 + i, rows[0]), _stripes(len(joints), 168 + i, rows[1])]
        eps.append(_ep(i, 10.0, joints + 0.001 * i, names, videos=map(_film, keys, films[::-1] if i == 4 else films)))
        if live:
            last = sup.audit_episode(eps[-1])
    found = last.findings if live else run_audit(_ds(eps, 10.0), workers=1).findings
    return {(4 if live else f.episode, f.camera) for f in found if f.code == "schema.camera_swap"}


T = np.arange(20) / 10
SMALL = {
    "the busy arm hardly moves": ([.12 * T, -.16 * T, .08 * T, 0 * T + .3, 0 * T + .4], ["left_a", "left_b", "left_c", "right_a", "right_b"]),
    "one large joint against many small ones": ([.03 * T, -.04 * T, .05 * T, .6 * T, 0 * T + .3], ["left_a", "left_b", "left_c", "right_a", "right_b"]),
    "degrees on one side and radians on the other": ([5 * T, .4 * T], ["left_pan_deg", "right_pan_rad"]),
    "two fingers of one hand": ([.15 * T, -.1 * T, .035 - .015 * T, 0 * T + .02], ["shoulder", "elbow", "left_finger", "right_finger"]),
}


@pytest.mark.parametrize("live", [False, True])
@pytest.mark.parametrize("what", SMALL)
def test_a_swap_is_found_whatever_the_joints_look_like(what, live):
    joints, names = SMALL[what]
    keys = ("left_wrist", "right_wrist")
    assert _swapped(np.column_stack(joints), names, live=live) == {(4, k) for k in keys}


def test_a_swap_of_cameras_that_do_not_ride_on_an_arm():
    keys = ("left_overview", "right_overview")
    assert _swapped(np.column_stack([.2 * T, 0 * T + .3]), ["left_slide", "right_slide"], keys=keys) == {(4, k) for k in keys}


# ---- exact zeros

def _zeros(ds, code="integrity.stuck_zero"):
    return [(f.episode, f.joint, f.frames) for f in check_frozen_encoder(ds, build_context(ds)) if f.code == code]


@pytest.mark.parametrize("fps", [5.0, 30.0, 100.0])
def test_a_reading_lost_near_0_beside_its_command(fps):
    k, eps = np.arange(300), []
    for i in range(4):
        u = np.interp(k, [0, 89, 210, 299], [.16, .014, .028 if i == 1 else .02, .16]) if i < 2 else np.linspace(.4, 1.6, 300)
        if i == 2:
            u = np.interp(k, [0, 89], [.16, .02])
            u[90:] = .4
        both = np.column_stack([u, .7 + .4 * np.sin(.03 * k + i)])
        q = both.copy()
        if i < 3:
            q[90:210 if i < 2 else 300, 0] = 0
        eps.append(_ep(i, fps, q, ["elbow", "shoulder"], both))
    ds = _ds(eps, fps)
    assert _zeros(ds) == [(0, "elbow", (90, 209)), (1, "elbow", (90, 209)), (2, "elbow", (90, 299))]
    assert run_audit(ds, video=False, workers=1).quarantined == [0, 1, 2]


@pytest.mark.parametrize("sweeps", [2, 3])
def test_a_joint_that_crosses_0_without_stopping_there_has_no_dead_band(sweeps):
    k, eps = np.arange(201), []
    for i in range(7):
        x = (k - 100) * (.01 if i % 2 == 0 else -.01) if i < sweeps else .14 + .02 * np.sin(k / 20 + i)
        q = np.column_stack([x, .5 + .2 * np.sin(k / 25 + i)])
        if i == 3:
            q[80:120, 0] = 0
        eps.append(_ep(i, 10.0, q, ["wrist", "shoulder"]))
    assert _zeros(_ds(eps, 10.0)) == [(3, "wrist", (80, 119))]


def test_rows_marked_as_missing_do_not_teach_a_dead_band():
    k, eps = np.arange(300), []
    for i, p in enumerate((.14, -.14, .15, .16, .21, None)):
        x = np.clip((k - 149.5) / 100, -1, 1) if p is None else p + .005 * np.sin(k / 20 + i)
        q, valid = np.column_stack([x, .3 + .01 * np.cos(k / 20), .5 + .01 * np.sin(k / 20)]), np.ones((300, 1))
        if i < 3:
            q[90:150] = valid[90:150] = 0
        if i == 3:
            q[90:150, 0] = 0
        ep = _ep(i, 30.0, q, ["palm_x", "palm_y", "palm_z"])
        ep.signals["observation.hand.valid"], ep.names["observation.hand.valid"] = valid, ["valid"]
        eps.append(ep)
    assert _zeros(Dataset("mem", "lerobot", "3.0", 30.0, eps, robot_type="human")) == [(3, "palm_x", (90, 149))]


def test_an_arm_that_reads_0_while_its_command_stands_elsewhere():
    k, eps = np.arange(200), []
    for i in range(9):
        u = np.minimum(k / (100 + 5 * i), 1.0) if i < 3 else np.linspace(.4, .7 + .015 * i, 200) if i < 7 else np.full(200, .65)
        both = np.column_stack([u, .5 + .2 * np.sin(k / 25 + i)])
        q = both.copy()
        if i >= 7:
            q[10 if i == 7 else 0:, 0] = 0
        eps.append(_ep(i, 10.0, q, ["elbow", "shoulder"], both))
    assert [e for e, _, _ in _zeros(_ds(eps, 10.0), "integrity.zero_episode")] == [7, 8]


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_a_missing_command_does_not_hide_a_lost_reading():
    u = np.linspace(.2, .4, 120)
    x0, x1, u1 = u.copy(), u.copy(), u.copy()
    x0[30:70] = x1[60] = 0
    u1[60] = np.nan
    ds = _ds([_ep(i, 30.0, x[:, None], ["elbow"], a[:, None]) for i, (x, a) in enumerate([(x0, u), (x1, u1)])], 30.0)
    assert (0, "elbow", (30, 69)) in _zeros(ds)


# ---- the direction of the jaws

def _jaws(pairs, fps=30.0, target=None):
    ds = _ds([_ep(i, fps, x[:, None], ["gripper"], u[:, None]) for i, (x, u) in enumerate(pairs)], fps)
    return check_gripper(ds, build_context(ds), target=target)


def _codes(found, code):
    return [f for f in found if f.code == code]


def _pick(width, hold, rest=35, top=.85):
    u = np.r_[np.ones(rest), np.linspace(1, .12, 17), np.full(hold, .12), np.linspace(.12, 1, 17), np.ones(rest)]
    return np.clip(u, width, top), u


def test_flipped_episodes_beside_jaws_that_rest_past_open():
    pairs = []
    for i in range(15):
        u = np.interp(np.arange(150), [12, 32, 47, 67], [.10, .98, .98, .03])
        x = np.minimum(u, .90)
        x[47:] = np.maximum(x[47:], .40 if i >= 12 else .10)
        pairs.append((1 - x, 1 - u) if i >= 12 else (x, u))
    found = _jaws(pairs)
    assert [f.episode for f in _codes(found, "gripper.polarity_flip")] == [12, 13, 14]
    assert [f.value for f in _codes(found, "gripper.convention")] == [1]


def test_slow_jaws_are_not_jaws_that_stand_still():
    x = np.r_[np.ones(100), np.linspace(1, .1, 150, endpoint=False), np.full(715, .1), np.linspace(.1, 1, 150, endpoint=False), np.ones(100)]
    u = np.r_[np.ones(100), np.zeros(865), np.ones(250)]
    assert _codes(_jaws([(x, u)] * 3, 100.0, "droid"), "gripper.convention_mismatch")


def test_a_set_that_closes_both_ways_stays_unknown():
    pairs = []
    for i in range(6):
        u = np.r_[np.ones(16), np.linspace(1, 0, 21), np.zeros(60)]
        x = np.clip(u, .20 if i < 3 else .65, .94)
        pairs.append((1 - x, 1 - u) if i < 3 else (x, u))
    found = _jaws(pairs, target="openvla")
    assert _codes(found, "gripper.unknown") and any(f.severity in ("warn", "error") for f in found)


def test_an_object_that_stops_the_jaws_at_the_same_place_every_time():
    pairs = [tuple(np.r_[a, b] for a, b in zip(_pick(.16, 530, 5), _pick(.50, 105, 5), strict=True))] * 3
    assert [f.value for f in _codes(_jaws(pairs), "gripper.overload")] == [1]


def test_one_short_grasp_of_another_object_is_no_flip():
    found = _jaws([_pick(.30, 195)] * 4 + [_pick(.16, 15)])
    assert [f.value for f in _codes(found, "gripper.convention")] == [1]
    assert not [f for f in found if f.severity == "error"]


def test_fingers_that_start_late():
    x, u = np.full(50, .24), np.ones(50)
    for stop, hold in ((.04, 40), (.05, 245), (.13, 40)):
        ramp = np.linspace(.24, stop, 21)[1:-1]
        x = np.r_[x, ramp, np.full(hold + 15, stop), ramp[::-1], np.full(50, .24)]
        u = np.r_[u, np.zeros(19 + hold), np.ones(84)]      # 150 ms until they move
    found = _jaws([(x, u)] * 3, 100.0, "openvla")
    assert [f.value for f in _codes(found, "gripper.convention")] == [1]
    assert not _codes(found, "gripper.convention_mismatch")


# ---- an arm whose readings never change, and what its wrist camera can tell

SIDES = [f"{s}_j{j}" for s in ("left", "right") for j in range(3)]
HELD = ("integrity.arm_frozen", "integrity.arm_stopped_updating")


def _still(i, n, videos, action=None, anames=None, rate=0.1):
    """The left arm reads the same six numbers all the time, the right one works."""
    q = np.tile([.2, .4, .6, .1, .2, .3], (n, 1))
    q[:, 3:] += .05 * i + np.arange(n)[:, None] / 10 * [rate, 1.5 * rate, 2 * rate]
    return _ep(i, 10.0, q, SIDES, action, anames, videos)


def _slide(n, i=0):
    x = np.indices((60, 80))[1]
    return [np.where((x + k + i) % 10 < 5, 50, 200) for k in range(n)]


def _about(res, i):
    return [f for f in res.findings if f.episode == i and f.code in HELD]


def test_on_a_base_that_drives_the_picture_says_nothing_about_the_arm():
    eps = []
    for i in range(2):
        ep = _still(i, 40, [_film("left_wrist", _slide(40, i))])
        q = ep.signals[STATE]
        if i == 0:
            q[:, :3] += np.arange(40)[:, None] / 100
        ep.signals[ACTION], ep.names[ACTION] = np.column_stack([q, np.full(40, .2)]), [*SIDES, "base_vx"]
        eps.append(ep)
    res = run_audit(_ds(eps, 10.0), video_episodes=1, workers=1)
    assert 1 not in res.videos and 1 not in res.quarantined


def _on_wheels(still, drive, told=False, film=True, off=0, name="base_vx", noise=.002, jump=None):
    """Five episodes of a robot with two arms on a base. In the one numbered STILL the left arm reads the same row throughout."""
    eps, k = [], np.arange(60)
    for i in range(5):
        r = np.random.default_rng(i)
        way = np.outer(np.where(k < 15, 0, np.sin((k - 15) / 9 + i) - np.sin(i)), [.5, .4, .3, .5, .4, .3]) + [.2, .4, .6, .1, .2, .3]
        q = way + r.normal(0, noise, way.shape)
        if i in still:
            q[:, :3] = [.2 + .01 * i, .4, .6]
            way[:, :3] = way[:, :3] if told else q[:, :3] + off
            if jump == "last row":
                way[-1, :3] = 0
            elif jump == "world":
                way[:, 0] += k / 60
        base = drive * (np.sin(k / 9) if np.ndim(drive) == 0 else 1) + (r.normal(0, 1e-3, 60) if np.ndim(drive) == 0 else 0)
        eps.append(_ep(i, 10.0, q, SIDES, np.column_stack([way, base]), [*SIDES, name],
                       [_film("left_wrist", _slide(60, i))] if film else []))
    return {(f.episode, f.code.split(".")[1], f.severity) for f in run_audit(_ds(eps, 10.0), workers=1).findings
            if f.code in ("integrity.arm_stopped_updating", "integrity.arm_frozen", "integrity.arm_parked")}


def test_a_base_that_only_has_noise_does_not_drive():
    assert _on_wheels([3], 0) == {(3, "arm_stopped_updating", "error")}


_K = np.arange(60)
_NOISE = np.random.default_rng(7).normal(0, 1, 60)


@pytest.mark.parametrize("name, column", [
    ("base_height", .7 + 0 * _K), ("base_x", 1.2 + 0 * _K), ("torso_pitch", .1 + .005 * _NOISE), ("waist_yaw", .01 * np.sin(_K / 9)),
    ("base_vx", .01 * _NOISE), ("lift_height", np.where(_K == 0, 0, .4)), ("lift_height", np.where(_K == 30, np.nan, .4)),
    ("base_yaw", np.pi * (-1.0) ** _K), ("lift_mm", 400 + .5 * _NOISE),
    ("base_timestamp", _K / 10), ("base_mode", _K // 30), ("waist_yaw.tau", 3 * _NOISE), ("base_imu_acc_x", _NOISE), ("baseline_progress", _K / 60)])
def test_noise_sag_and_columns_that_are_no_movement_carry_no_arm(name, column):
    found = _on_wheels([3], column, name=name)
    assert (3, "arm_stopped_updating", "error") in found and len(found) == 1


def test_a_noisy_command_is_no_order_to_move():
    """The other arm mostly holds, so the noise of a leader arm is as large as what its joints usually do."""
    r = np.random.default_rng(3)
    a = np.column_stack([.4 + r.normal(0, .0015, (60, 3)), np.sin(_K / 9), .3 + .0001 * _K, .2 + r.normal(0, .0015, 60)])
    ep = _ep(0, 10.0, np.column_stack([np.full((60, 3), .4), a[:, 3:]]), SIDES, a)
    assert not _told_to_move(ep, "left")


@pytest.mark.parametrize("name", ["base_vx", "chassis_vx", "lift_height", "torso_pitch", "cmd_vel.linear_x"])
def test_an_arm_that_is_told_to_move_and_reads_nothing_new_is_dead_also_on_a_robot_that_carries_it(name):
    assert _on_wheels([3], .3, told=True, name=name) == {(3, "arm_stopped_updating", "error")}
    assert _on_wheels([3], .3, told=True, name=name, film=False) == {(3, "arm_stopped_updating", "error")}


@pytest.mark.parametrize("name", ["base_vx", "chassis_vx", "lift_height", "torso_pitch", "cmd_vel.linear_x"])
def test_on_a_robot_that_carries_it_the_camera_of_a_still_arm_proves_nothing(name):
    """Both stand still, and the other arm flickers or the command says something else: a warning. As in a simulator: a note."""
    assert _on_wheels([3], .3, name=name) == {(3, "arm_frozen", "warn")}
    assert _on_wheels([3], .3, name=name, noise=0, off=.5) == {(3, "arm_frozen", "warn")}
    assert _on_wheels([3], .3, name=name, noise=0) == {(None, "arm_parked", "info")}
    assert _on_wheels([], .3, name=name) == set()


@pytest.mark.parametrize("jump", ["last row", "world"])
def test_a_command_that_jumps_once_or_in_one_channel_is_no_order_to_move(jump):
    assert _on_wheels([3], .3, jump=jump, film=False) == set()
    assert _on_wheels([3], .3, jump=jump) == {(3, "arm_frozen", "warn")}


def test_an_angle_at_rest_beside_pi_is_no_order_to_move():
    k = np.arange(60)
    ep = _ep(0, 10.0, np.ones((60, 6)), SIDES, np.column_stack([np.pi * (-1.0) ** k, 0 * k, 0 * k, *[np.sin(k / 9)] * 3]))
    assert not _told_to_move(ep, "left")


def test_the_list_of_parked_episodes_stays_short():
    assert _some([0, 1, 2, 5]) == "0-2, 5"
    assert _some(list(range(0, 1000, 2))) == ", ".join(map(str, range(0, 24, 2))) + ", ..."


@pytest.mark.parametrize("first", [0, 1])
def test_a_black_camera_beside_one_that_sees(first):
    cams = [_film("left_wrist_ir", [np.zeros((60, 80))] * 40), _film("left_wrist_rgb", _slide(40))]
    eps = [_still(i, 40, cams[::-1] if first else cams) for i in range(3)]
    res = run_audit(_ds(eps, 10.0), video_episodes=1, workers=1)
    assert 1 not in res.videos
    assert [f.camera for f in _about(res, 1)] == ["left_wrist_rgb"]


def test_an_arm_that_moves_in_step_with_the_quick_look():
    n, (y, x), eps = 40, np.indices((240, 320)), []
    stroke = np.sin(2 * np.pi * (np.arange(n) / 10 - .3))       # one stroke a second
    for i in range(4):
        if i == 3:
            film = [np.where(x < 160, 100, 120) + 4 * (-1) ** k * np.where((y // 20) % 2, 1, -1) for k in range(n)]
        else:
            film = [np.where(((x + round(42 * s)) // 40) % 2, 60, 180) + k // 5 for k, s in enumerate(stroke)]
        a = np.column_stack([.3 + (0 if i == 3 else .04) * stroke, .2 + np.arange(n) / 200])
        eps.append(_still(i, n, [_film("left_wrist", film)], a, ["left_target_x", "right_target_x"]))
    for sample in (1, None):
        res = run_audit(_ds(eps, 10.0), video_episodes=sample, workers=1)
        assert [i for i in range(4) if _about(res, i)] == [0, 1, 2]


def test_a_hole_in_the_film_while_the_arm_moves():
    x, n = np.indices((60, 80))[1], 80
    reach = .3 + .18 * np.sin(np.pi * np.clip((np.arange(n) / 10 - 1) / 5, 0, 1)) ** 2
    a = np.column_stack([reach, .15 + np.arange(n) / 250])
    film = _film("left_wrist", [np.where(x < 40, 50, 190) + k // 3 for k in range(n)], keep=lambda k: not 10 <= k < 70)
    eps = [_still(i, n, [film], a, ["left_target_x", "right_target_x"]) for i in range(3)]
    res = run_audit(_ds(eps, 10.0), video_episodes=1, workers=1)
    assert 1 not in res.videos and _about(res, 1)


def test_a_short_film_is_still_a_film():
    x, k = np.indices((60, 80))[1], np.arange(23)
    travel = k - np.clip(k - 6, 0, 10)          # the other arm waits a second, and its simulator repeats the same number
    eps = []
    for i in range(2):
        ep = _still(i, 23, [_film("left_wrist", [np.where(x < 40, 60, 180) + j for j in k])])
        q = ep.signals[STATE]
        q[:, 3:] = np.array([.1, .2, .3]) + .05 * i + travel[:, None] * [.01, .015, .02]
        ep.signals[ACTION], ep.names[ACTION] = q.copy(), SIDES
        eps.append(ep)
    res = run_audit(_ds(eps, 10.0), video_episodes=1, workers=1)
    assert 1 not in res.videos
    assert all(f.severity == "info" for f in res.findings if f.code == "integrity.arm_parked")


# ---- and what looked like proof, but was none

def _turns(left, right, names, rows=None, n=24):
    """Five episodes, the last one done by the other arm. LEFT and RIGHT: its joints when that arm works. ROWS: how much the
    camera on a working and on a resting arm sees move."""
    eps, (busy, idle) = [], rows or (96, 16)
    for i in range(5):
        works = i < 4
        q = np.column_stack([*left(works), *right(not works)]) + 0.002 * (i % 2)
        cams = [_film(f"{sd}_wrist", _stripes(n, 48 + i if w else 168 + i, busy if w else idle)) for sd, w in (("left", works), ("right", not works))]
        eps.append(_ep(i, 10.0, q, names, videos=cams))
    return eps


def _accused(eps):
    found = run_audit(_ds(eps, 10.0), workers=1).findings
    assert not [f for f in found if f.code.endswith("check_failed")]
    return sorted({f.episode for f in found if f.code == "schema.camera_swap"})


U = np.arange(24) / 23


def test_the_current_of_a_resting_motor_is_no_movement():
    def left(works):
        return .3 + .4 * U * works, .6 + .04 * np.sin(np.pi * np.arange(24) / 4)
    assert _accused(_turns(left, lambda works: [.2 + .4 * U * works], ["left_pan", "left_motor_current", "right_pan"])) == []


@pytest.mark.parametrize("scale", [1, 1000])
def test_centimetres_beside_degrees_are_no_noise(scale):
    # the left slide moves in all five episodes, so the left arm never rests, and the films of the last one are swapped
    eps = _turns(lambda works: (10 + 40 * U * works, (.05 + .18 * U) * scale), lambda works: [20 + 2 * U * works],
                 ["left_pan_deg", "left_slide", "right_pan_deg"])
    assert _accused(eps) == [4]


def test_a_joint_without_a_reading_does_not_stop_the_search_for_swaps():
    joints, names = [.2 + .4 * T, .3 + .5 * T], ["left_pan", "right_pan"]
    eps = []
    for i in range(6):
        q = np.column_stack(joints) + .01 * i
        if i == 2:
            q[:, 0] = np.nan
        films = [_stripes(20, 48 + i, 16), _stripes(20, 168 + i, 16)]
        eps.append(_ep(i, 10.0, q, names, videos=map(_film, ("front", "overhead"), films[::-1] if i == 5 else films)))
    assert _accused(eps) == [5]


def _pair(x, i):
    return np.column_stack([x, .4 + .1 * np.sin(np.arange(len(x)) / 17 + i)])


def test_a_slide_that_ends_at_0_rests_there():
    x = np.r_[np.arange(15, 0, -1), np.zeros(30), np.arange(1, 16)] * .001
    eps = [_ep(i, 10.0, _pair(x if i < 4 else 0 * x, i), ["left_slide", "shoulder"]) for i in range(5)]
    assert not _zeros(_ds(eps, 10.0), "integrity.zero_episode") and not _zeros(_ds(eps, 10.0))


def test_a_reading_that_is_lost_near_0_in_one_episode_after_the_other():
    # it never goes below 0 and stands still when the reading goes: nothing shows that the joint moved to 0
    eps = []
    for i in range(12):
        x = np.linspace(.3, 3, 300) if i < 4 else .2 + .01 * np.sin(np.arange(300) / 30 + i)
        if i >= 8:
            x[100:160] = 0
        eps.append(_ep(i, 30.0, _pair(x, i), ["elbow", "shoulder"]))
    ds = _ds(eps, 30.0)
    assert [e for e, _, _ in _zeros(ds)] == [8, 9, 10, 11]


@pytest.mark.parametrize("command", ["elbow.pos", "elbow.cmd", "elbow_goal"])
def test_a_command_under_another_name_says_where_the_joint_is(command):
    k, eps = np.arange(160), []
    for i in range(8):
        if i < 3:
            u = .002 * np.clip(k - 78 - i, -30, 30)
        elif i < 7:
            u = np.linspace(.006, .020 + .001 * (i - 3), 160)
        else:
            u = .006 + .044 * np.sin(np.pi * np.clip((k - 50) / 60, 0, 1)) ** 2
        x = np.where(np.abs(u) < .005, 0, u)
        if i == 7:
            x[50:111] = 0
        eps.append(_ep(i, 30.0, np.column_stack([x, np.gradient(u) * 30]), ["elbow.pos", "elbow.vel"], u[:, None], [command]))
    assert (7, "elbow.pos", (50, 110)) in _zeros(_ds(eps, 30.0))


@pytest.mark.parametrize("first", [0, 10, 11])
def test_a_sensor_that_dies_early_or_was_never_there(first):
    k, eps = np.arange(200), []
    for i in range(8):
        x = .002 * (k - 100 + i) if i < 3 else .134 + .002 * i + .0001 * k
        x = np.where(np.abs(x) < .005, 0, x)
        if i == 7:
            x[first:] = 0
        eps.append(_ep(i, 10.0, _pair(x, i), ["elbow", "shoulder"]))
    ds = _ds(eps, 10.0)
    assert (7, "elbow", (first, 199)) in _zeros(ds) + _zeros(ds, "integrity.zero_episode")


@pytest.mark.parametrize("packet", [False, True])
def test_one_lost_packet_does_not_hide_a_long_loss_elsewhere(packet):
    k, eps = np.arange(201), []
    for i in range(9):
        x = .01 * (k - 100 + i) if i < 3 else .13 + .0001 * k
        if i == 3 and packet:
            x[100] = 0
        if i == 8:
            x[80:120] = 0
        eps.append(_ep(i, 10.0, _pair(x, i), ["wrist", "shoulder"]))
    assert (8, "wrist", (80, 119)) in _zeros(_ds(eps, 10.0))


def _grasp(width, rest=100, hold=60, top=.94, close=0.0, back=True):
    r = np.linspace(1, close, 17)
    u = np.concatenate([np.ones(rest), r, np.full(hold, close), *((r[::-1], np.ones(rest)) if back else ())])
    return np.clip(u, width, top), u


def _says(pairs, fps=30.0, target="openvla"):
    found = _jaws(pairs, fps, target)
    return [f.value for f in _codes(found, "gripper.convention")], [f.episode for f in _codes(found, "gripper.polarity_flip")], found


def test_grasps_of_a_second_count():
    way, flips, _ = _says([_grasp(w, hold=33 if i < 12 else 60) for i, w in enumerate([.26, .36, .46] * 5)])
    assert way == [1] and not flips


def test_a_wide_object_held_gently_is_no_flip():
    pairs = [_grasp(w, 70, 45, back=False) for w in (.27, .33, .24, .30)] + [_grasp(w, 20, 60, back=False) for w in (.28, .29)]
    way, flips, _ = _says([*pairs, _grasp(.75, 45, 180, close=.735, back=False)])
    assert way == [1] and not flips


def test_open_ends_that_follow_the_command_are_no_grasps():
    pairs = []
    for top in (.96, .80, .88):
        r = np.linspace(top, .375, 19)
        u = np.r_[np.full(45, top), r, np.full(300, .375), r[::-1], np.full(45, top)]
        pairs.append((np.maximum(.40, .90 * u), u))
    way, _, found = _says(pairs)
    assert way == [1] and not _codes(found, "gripper.convention_mismatch")


def test_half_of_the_set_the_other_way_round_is_not_one_direction():
    pairs = [_grasp(w, hold=50) for w in (.26, .36, .46, .10, .12, .14)]
    way, flips, found = _says([(1 - x, 1 - u) if i >= 3 else (x, u) for i, (x, u) in enumerate(pairs)])
    assert not way and not flips and _codes(found, "gripper.unknown")


def test_very_slow_fingers_are_not_objects_of_many_widths():
    pairs = []
    for pause in (160, 120, 210):
        x = np.r_[np.full(1000, .2), np.linspace(.2, .7, 200, endpoint=False), np.full(pause, .7), np.linspace(.7, 1, 31)[1:], np.ones(60)]
        pairs.append((x, np.r_[np.full(1000, .15), np.ones(len(x) - 1000)]))
    way, _, found = _says(pairs, 100.0)
    assert way == [1] and not _codes(found, "gripper.overload")


def _held(eps, sample=1):
    res = run_audit(_ds(eps, 10.0), video_episodes=sample, workers=1)
    return [(f.episode, f.code.rsplit(".")[-1], f.camera) for f in res.findings if f.code in HELD], res


@pytest.mark.parametrize("name", ["left_wrist", "observation.images.left_wrist", "observation.images.l_wrist"])
def test_the_camera_of_the_still_arm_whatever_it_is_called(name):
    eps = [_still(i, 40, [_film(name, _slide(40))]) for i in range(2)]
    eps[0].signals[STATE][:, :3] += np.arange(40)[:, None] / 100
    found, res = _held(eps)
    assert 1 not in res.videos and found == [(1, "arm_stopped_updating", name)]


@pytest.mark.parametrize("joint", ["joint1", "base_joint"])
def test_the_base_joint_of_an_arm_is_no_wheel(joint):
    names = [f"{s}_{j}" for s in ("left", "right") for j in (joint, "shoulder", "elbow")]
    ep = _still(0, 40, [_film("left_wrist", _slide(40))])
    ep.names[STATE] = ep.names[ACTION] = names
    ep.signals[ACTION] = ep.signals[STATE].copy()
    assert _held([ep])[0] == [(0, "arm_stopped_updating", "left_wrist")]


def test_a_short_drive_is_a_drive_and_a_film_of_it_is_not_read():
    eps, before = [], np.r_[0, np.cumsum((np.arange(100) >= 48) & (np.arange(100) < 52))[:-1]]
    x = np.indices((96, 128))[1]
    for i in range(4):
        drive = np.ones(100) if i != 1 else ((np.arange(100) >= 48) & (np.arange(100) < 52)).astype(float)
        shift = before if i == 1 else np.arange(100)
        ep = _still(i, 100, [_film("left_wrist", [np.where((x + 4 * s) % 32 < 16, 50, 190) for s in shift])])
        ep.signals[STATE][:, 0] += .01 * i
        ep.signals[ACTION], ep.names[ACTION] = np.column_stack([ep.signals[STATE], .2 * drive]), [*SIDES, "base_vx"]
        eps.append(ep)
    assert not [f for f in run_audit(_ds(eps, 10.0), workers=1).findings if f.severity == "error" and "arm_" in f.code]


def test_a_hole_of_less_than_a_second_can_hide_a_reach():
    k, x = np.arange(120), np.indices((96, 128))[1]
    stroke, eps = np.sin(np.pi * np.clip((k - 40) / 24, 0, 1)) ** 2, []
    for i in range(3):
        film = [np.where((x + round(16 * s)) % 32 < 16, 50, 190) + j // 3 for j, s in enumerate(stroke)]
        q = np.tile([.2, .4, .6, .1, .2, .3], (120, 1))
        q[:, 3:] += i * .05 + k[:, None] * [.002, .003, .004]
        eps.append(_ep(i, 30.0, q, SIDES, np.column_stack([.3 + .06 * stroke, .15 + k / 600]), ["left_target_x", "right_target_x"],
                       [_film("left_wrist", film, 30.0, keep=lambda j, i=i: i != 1 or not 40 < j < 64)]))
    res = run_audit(_ds(eps, 30.0), video_episodes=1, workers=1)
    assert 1 not in res.videos and _about(res, 1)


def test_black_pictures_at_the_start_are_no_movement():
    x = np.indices((96, 128))[1]
    films = [[np.where(x < 64, 50, 190) * (j >= dark) + j % 5 for j in range(40)] for dark in (0, 4)]
    ep = _still(0, 40, [_film("left_wrist_rgb", films[0]), _film("left_wrist_ir", films[1])])
    ep.signals[ACTION], ep.names[ACTION] = ep.signals[STATE].copy(), SIDES
    assert _held([ep])[0] == []
