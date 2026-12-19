"""0.5.6: cases from robot teams' public datasets (a mobile base that drives while the arm waits, a
slow careful lift, a bimanual rig run one-handed, a VR teleop target that is not tracked yet,
telemetry columns next to the model inputs). Each test is the smallest synthetic copy of a case
that 0.5.5 got wrong on real data."""

import numpy as np

from lampic.checks import gripper, kinematics, norm, stats
from lampic.checks.video import arm_still, check_camera_roles, parked_cameras
from lampic.config import Thresholds
from lampic.context import base_columns, build_context
from lampic.schema import INFO, Dataset, Episode, VideoFeatures


def _ep(idx, state, action, snames, anames, fps=30.0, extra=None):
    sig = {"observation.state": state, "action": action}
    names = {"observation.state": snames, "action": anames}
    for k, (v, n) in (extra or {}).items():
        sig[k], names[k] = v, n
    return Episode(index=idx, fps=fps, t=np.arange(len(state)) / fps, frame_index=np.arange(len(state)),
                   signals=sig, names=names, videos=[])


def _ds(eps, **kw):
    return Dataset(root="mem", fmt="lerobot", version="3.0", fps=eps[0].fps, episodes=eps, **kw)


# --- mobile base: the arm waits while the robot drives -------------------------------------------

ARM = [f"joint{i}.pos" for i in range(1, 7)]
BASE = ["x.vel", "theta.vel"]


def _mobile_episode(idx, n=600, seed=0):
    rng = np.random.default_rng(seed)
    s = np.zeros((n, 6)) + rng.normal(0, 1e-4, (n, 6))
    s[300:400, :] += np.linspace(0, 1.0, 100)[:, None]       # arm moves at 10-13 s
    s[400:, :] += 1.0
    a = np.concatenate([s.copy(), np.zeros((n, 2))], axis=1)
    a[60:240, 6] = 0.2                                         # base drives forward 2-8 s
    a[240:280, 7] = 0.5                                        # and turns 8-9.3 s
    return _ep(idx, s, a, ARM, ARM + BASE)


def test_base_columns_by_name():
    assert base_columns(ARM + BASE) == [6, 7]
    assert base_columns(["base_vx", "base_vy", "base_wz", "left_x"]) == [0, 1, 2]
    assert base_columns(["shoulder_pan.vel", "gripper.pos"]) == []   # an arm joint velocity is not a base


def test_driving_base_is_not_a_still_arm():
    eps = [_mobile_episode(i, seed=i) for i in range(3)]
    ctx = build_context(_ds(eps))
    th = Thresholds()
    m, busy = ctx.motion[0], ctx.busy[0]
    old = arm_still(m, ctx.motion_peak[0], th)
    new = arm_still(m, ctx.motion_peak[0], th, busy)
    assert old[100:200].all()            # 0.5.5 read the drive as "arm still": a scene change there was flagged
    assert not new[100:200].any()        # 0.5.6: the base is moving, the camera is expected to see motion
    assert new[20:50].all()              # truly still before the drive stays still


def test_driving_base_is_not_an_idle_lead():
    eps = []
    for i in range(3):
        e = _mobile_episode(i, seed=i)
        e.signals["action"][:240, 6] = 0.2         # drives from the first frame for 8 s
        eps.append(e)
    ds = _ds(eps)
    out = stats.check_idle(ds, build_context(ds))
    assert not any(f.code == "idle.leading" for f in out), [f.message for f in out if f.code == "idle.leading"]


def test_parked_arm_jitter_is_not_drift():
    """A parked arm's joints span ~1e-4: sensor jitter must not mark every frame as 'arm moving'."""
    ds = _one_handed_ds()
    for e in ds.episodes:
        e.signals["observation.state"][150:250, 7:] = e.signals["observation.state"][150, 7:]   # right arm pauses 5 s
    ctx = build_context(ds)
    assert not ctx.busy[0][170:230].any()


def test_slow_lift_is_not_still():
    """A heavy object lifted slowly: each frame's step is tiny, but the joint travels 3% of its range per second."""
    n = 900
    eps = []
    for i in range(3):
        s = np.zeros((n, 6))
        s[100:160, :] = np.linspace(0, 1.0, 60)[:, None]       # a normal move sets the joint scale
        s[160:, :] = 1.0
        s[400:700, 1] += np.linspace(0, 0.3, 300)               # slow lift: 0.001 per frame, 1% of a normal step
        s[700:, 1] += 0.3
        eps.append(_ep(i, s, s.copy(), ARM, ARM))
    ctx = build_context(_ds(eps))
    th = Thresholds()
    assert arm_still(ctx.motion[0], ctx.motion_peak[0], th)[450:650].all()       # step-based: "still"
    assert not arm_still(ctx.motion[0], ctx.motion_peak[0], th, ctx.busy[0])[450:650].any()
    assert arm_still(ctx.motion[0], ctx.motion_peak[0], th, ctx.busy[0])[800:880].all()


# --- bimanual rig run one-handed -----------------------------------------------------------------

YAM = [f"left_joint{i}" for i in range(7)] + [f"right_joint{i}" for i in range(7)]


def _vf(cam, share):
    z = np.zeros(10)
    return VideoFeatures(camera=cam, kind="mp4", t=np.arange(10) / 30, luma=z, luma_std=z, diff=z, flow=z,
                         expected=10, changing=share)


def _one_handed_ds(n_eps=6):
    eps = []
    for i in range(n_eps):
        rng = np.random.default_rng(i)
        s = np.zeros((400, 14))
        s[:, :7] = 0.3 + rng.normal(0, 1e-3, (400, 7))          # left arm parked
        s[:, 7:] = np.sin(np.linspace(0, 6, 400))[:, None] * rng.uniform(0.5, 1.5, 7)
        eps.append(_ep(i, s, s.copy(), YAM, YAM, fps=20.0))
    return _ds(eps)


def test_parked_wrist_camera_is_not_a_swap():
    ds = _one_handed_ds()
    cams = ["observation.images.left_wrist", "observation.images.top", "observation.images.right_wrist"]
    parked = parked_cameras(ds, cams)
    assert parked == {"observation.images.left_wrist": "left"}
    videos = {i: [_vf(cams[0], 0.40), _vf(cams[1], 0.88), _vf(cams[2], 0.99)] for i in range(6)}
    _, old = check_camera_roles(videos)
    # 0.5.5 called this a swap (ERROR); the top camera at 88% is now believed to be fixed, which leaves
    # a WARN on the parked wrist camera unless its arm is known to be parked
    assert not any(f.code == "schema.camera_role_swap" for f in old)
    assert any(f.code == "schema.camera_role" for f in old)
    roles, new = check_camera_roles(videos, parked=parked)
    assert not any(f.code in ("schema.camera_role_swap", "schema.camera_role") for f in new), new
    assert any(f.code == "schema.parked_arm" and f.severity == INFO for f in new)
    assert roles[cams[0]] == "fixed" and roles[cams[1]] == "fixed" and roles[cams[2]] == "mounted"


def test_real_swap_still_caught():
    """The 0.5.5 swap case must survive: a wrist key at 30% next to a fixed key at 99%."""
    cams = ["observation.images.wrist", "observation.images.top"]
    videos = {i: [_vf(cams[0], 0.30), _vf(cams[1], 0.99)] for i in range(5)}
    _, out = check_camera_roles(videos, parked={})
    assert any(f.code == "schema.camera_role_swap" for f in out)


# --- gripper: a part-way grasp of a big object ---------------------------------------------------

def test_partway_grasp_is_not_overload():
    names = ["j0", "gripper"]
    eps = []
    for i in range(4):
        n = 300
        x = np.zeros((n, 2))
        u = np.zeros((n, 2))
        if i == 0:   # one episode uses the full travel 0..1 to set the range
            x[:, 1] = np.concatenate([np.linspace(0, 1, 100), np.ones(100), np.linspace(1, 0, 100)])
            u[:, 1] = x[:, 1]
        else:        # big object: jaws stop at 0.77, command at 0.53 (24% of full travel)
            x[:, 1] = np.concatenate([np.linspace(0.48, 0.77, 60), np.full(240, 0.77)])
            u[:, 1] = np.concatenate([np.linspace(0.48, 0.53, 60), np.full(240, 0.53)])
        x[:, 0] = np.sin(np.linspace(0, 3, n))
        u[:, 0] = x[:, 0]
        eps.append(_ep(i, x, u, names, names))
    ds = _ds(eps)
    out = gripper.check_gripper(ds, build_context(ds))
    assert not any(f.code == "gripper.overload" for f in out), [f.message for f in out if f.code == "gripper.overload"]


# --- telemetry columns are not model inputs ------------------------------------------------------

def test_telemetry_not_reported_as_dead_or_missing():
    eps = []
    for i in range(3):
        s = np.sin(np.linspace(0, 6, 200))[:, None] * np.ones((1, 6))
        eps.append(_ep(i, s, s.copy(), ARM, ARM, extra={
            "teleop.engaged": (np.ones((200, 1)), ["teleop.engaged"]),
            "debug.arm_present": (np.zeros((200, 2)), ["left", "right"]),
            "observation.extra": (np.zeros((200, 1)), ["dead_sensor"]),
        }))
    feats = {"observation.state": {"dtype": "float32"}, "action": {"dtype": "float32"},
             "teleop.engaged": {"dtype": "bool"}, "debug.arm_present": {"dtype": "float32"},
             "observation.extra": {"dtype": "float32"}}
    st = {k: {"mean": np.zeros(6), "std": np.ones(6), "q01": -np.ones(6), "q99": np.ones(6),
              "min": -np.ones(6), "max": np.ones(6)} for k in ("observation.state", "action")}
    ds = _ds(eps, features=feats, stats=st)
    ctx = build_context(ds)
    ctx.all_loaded = True
    out = stats.check_flat(ds, ctx) + stats.check_stats_file(ds, ctx)
    joints = {f.joint for f in out}
    assert not ({"teleop.engaged", "debug.arm_present", "left", "right"} & joints), joints
    assert "dead_sensor" in joints or "observation.extra" in joints   # a real model input still reported


def test_float32_std_is_not_stale_stats():
    """A joint at 1.54 rad that barely moves: LeRobot's float32 std is off by ~1e-3 from float64."""
    rng = np.random.default_rng(0)
    eps = []
    for i in range(3):
        s = np.column_stack([1.54 + rng.normal(0, 0.0015, 300), np.sin(np.linspace(0, 6, 300))])
        eps.append(_ep(i, s, s.copy(), ["joint6.pos", "joint1.pos"], ["joint6.pos", "joint1.pos"]))
    X = np.concatenate([e.state for e in eps])
    st = {f: {"mean": X.mean(0), "std": np.array([0.00277, X[:, 1].std()])} for f in ("observation.state", "action")}
    ds = _ds(eps, stats=st, features={"observation.state": {"dtype": "float32"}, "action": {"dtype": "float32"}})
    ctx = build_context(ds)
    ctx.all_loaded = True
    assert not any(f.code == "flat.stats_mismatch" for f in stats.check_stats_file(ds, ctx))
    st["observation.state"]["mean"] = X.mean(0) + np.array([0.0, 0.5])      # a real stale mean is still caught
    assert any(f.code == "flat.stats_mismatch" for f in stats.check_stats_file(ds, ctx))


# --- quantile normalisation: which q01/q99 each trainer uses -------------------------------------

def test_quantile_blowup_names_both_sources_and_no_negative_zero():
    rng = np.random.default_rng(0)
    eps = []
    for i in range(4):
        v = np.zeros(500)
        v[rng.choice(500, 6, replace=False)] = rng.uniform(-0.6, 0.6, 6)    # finger target mostly exactly 0
        s = np.column_stack([np.sin(np.linspace(0, 6, 500)), v])
        eps.append(_ep(i, s, s.copy(), ["j", "finger_target"], ["j", "finger_target"]))
    st = {"action": {"q01": np.array([-1.0, -0.0169]), "q99": np.array([1.0, 0.0271])}}
    ds = _ds(eps, stats=st)
    out = [f for f in norm.check_norm(ds, build_context(ds)) if f.code == "flat.quantile_blowup"
           and f.joint == "finger_target" and "action" in f.message]
    assert out, "OpenPI's own quantiles are 0..0 here: that overflow must still be reported"
    msg = out[0].message
    assert "stats.json (LeRobot)" in msg and "OpenPI" in msg
    assert "(width -0)" not in msg and norm._fmt(-0.0) == "0", msg


# --- VR teleop pose targets ----------------------------------------------------------------------

POSE = ["left_x", "left_y", "left_z", "left_qx", "left_qy", "left_qz", "left_qw",
        "right_x", "right_y", "right_z", "right_qx", "right_qy", "right_qz", "right_qw"]


def _pose_ep(idx, n=200, left_zero=None, right_zero=None, flip_at=None):
    t = np.linspace(0, 1, n)
    a = np.zeros((n, 14))
    a[:, 0:3] = np.column_stack([0.3 + 0.1 * t, 0.2 + 0 * t, 0.9 - 0.1 * t])
    a[:, 7:10] = np.column_stack([0.3 + 0.1 * t, -0.2 + 0 * t, 0.9 - 0.1 * t])
    ang = 0.3 * t
    q = np.column_stack([np.zeros(n), np.zeros(n), np.sin(ang / 2), np.cos(ang / 2)])
    a[:, 3:7] = q
    a[:, 10:14] = q
    if left_zero is not None:
        a[left_zero, 0:3] = 0
        a[left_zero, 3:7] = [0, 0, 0, 1]
    if right_zero is not None:
        a[right_zero, 7:10] = 0
    if flip_at is not None:
        a[flip_at, 10:14] *= -1
    s = np.sin(np.linspace(0, 6, n))[:, None] * np.ones((1, 6))
    return _ep(idx, s, a, ARM, POSE, fps=50.0)


def test_pose_targets_zero_and_quaternion_flip():
    eps = [_pose_ep(0), _pose_ep(1, left_zero=slice(0, 12)), _pose_ep(2, left_zero=slice(0, 200)),
           _pose_ep(3, right_zero=slice(16, 62)), _pose_ep(4, flip_at=66), _pose_ep(5)]
    ds = _ds(eps)
    ctx = build_context(ds)
    out = kinematics.check_pose_targets(ds, ctx)
    z = {f.episode: f for f in out if f.code == "spikes.pose_zero"}
    assert set(z) == {1, 2, 3}, {k: v.message for k, v in z.items()}
    assert "first 12 frames" in z[1].message
    assert "whole episode" in z[2].message
    assert "tracking lost" in z[3].message and z[3].frames == (16, 61)
    flips = [f for f in out if f.code == "spikes.quat_sign_flip"]
    assert [f.episode for f in flips] == [4]
    # the zero placeholders are not also reported as teleports
    steps = [f for f in kinematics.check_spikes(ds, ctx) if f.code == "spikes.step" and f.episode in (1, 3)]
    assert not steps, [f.message for f in steps]


def test_averaged_stats_json_quantiles_collapse_into_one_finding():
    """Older LeRobot merged per-episode quantiles by a frame-weighted mean: a finger that closes fully
    in 2 of 20 episodes gets q01 = -0.12 although 2% of all frames sit at -1."""
    rng = np.random.default_rng(0)
    eps = []
    for i in range(20):
        f = rng.normal(0, 0.01, 300)
        if i in (3, 7):
            f[100:160] = -1.0
        s = np.column_stack([np.sin(np.linspace(0, 6, 300)), f])
        eps.append(_ep(i, s, s.copy(), ["j", "finger"], ["j", "finger"]))
    n = np.array([300] * 20)
    q01 = np.array([[np.percentile(e.action[:, k], 1) for k in range(2)] for e in eps])
    q99 = np.array([[np.percentile(e.action[:, k], 99) for k in range(2)] for e in eps])
    st = {"action": {"q01": (q01 * n[:, None]).sum(0) / n.sum(), "q99": (q99 * n[:, None]).sum(0) / n.sum()}}
    ds = _ds(eps, stats=st)
    out = norm.check_norm(ds, build_context(ds))
    assert any(f.code == "flat.quantiles_averaged" for f in out), [(f.code, f.message) for f in out]
    assert not any(f.code == "flat.quantile_blowup" and f.joint == "finger" for f in out)
