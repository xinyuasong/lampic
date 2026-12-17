"""MCAP path: ROS 2 JointState (state + leader command) and CompressedImage, one file per episode."""

import os
import sys

import cv2
import numpy as np
from mcap_ros2.writer import Writer

sys.path.insert(0, os.path.dirname(__file__))
import synth  # noqa: E402

from lampic.engine import run_audit  # noqa: E402
from lampic.loaders import load  # noqa: E402

JOINT_STATE = """builtin_interfaces/Time stamp
================================================================================
MSG: std_msgs/Header
builtin_interfaces/Time stamp
string frame_id
================================================================================
MSG: builtin_interfaces/Time
int32 sec
uint32 nanosec"""

JS_DEF = """std_msgs/Header header
string[] name
float64[] position
float64[] velocity
float64[] effort
================================================================================
MSG: std_msgs/Header
builtin_interfaces/Time stamp
string frame_id
================================================================================
MSG: builtin_interfaces/Time
int32 sec
uint32 nanosec"""

IMG_DEF = """std_msgs/Header header
string format
uint8[] data
================================================================================
MSG: std_msgs/Header
builtin_interfaces/Time stamp
string frame_id
================================================================================
MSG: builtin_interfaces/Time
int32 sec
uint32 nanosec"""


def _write(path, action, state, frames, flip_gripper=False, drop_after=None):
    with open(path, "wb") as f:
        w = Writer(f)
        js = w.register_msgdef("sensor_msgs/msg/JointState", JS_DEF)
        im = w.register_msgdef("sensor_msgs/msg/CompressedImage", IMG_DEF)
        t0 = 1_700_000_000_000_000_000
        for i in range(len(state)):
            t = t0 + int(i * 1e9 / synth.FPS)
            hdr = {"stamp": {"sec": t // 10**9, "nanosec": t % 10**9}, "frame_id": ""}
            a = action[i].copy()
            if flip_gripper:
                a[5] = 60 - a[5]
            w.write_message("/follower/joint_states", js, {"header": hdr, "name": synth.NAMES,
                            "position": state[i].tolist(), "velocity": [], "effort": []}, log_time=t, publish_time=t)
            w.write_message("/leader/joint_states", js, {"header": hdr, "name": synth.NAMES,
                            "position": a.tolist(), "velocity": [], "effort": []}, log_time=t, publish_time=t)
            if drop_after is None or not (drop_after <= i < drop_after + 6):
                ok, buf = cv2.imencode(".jpg", cv2.cvtColor(frames[i], cv2.COLOR_RGB2BGR))
                w.write_message("/cam/front/compressed", im, {"header": hdr, "format": "jpeg", "data": buf.tobytes()},
                                log_time=t + 1000, publish_time=t + 1000)
        w.finish()


def test_mcap_roundtrip(tmp_path):
    rng = np.random.default_rng(3)
    for i in range(6):
        action, state, frames, _ = synth.make_episode(0, rng, 150)   # fault-free trajectories
        _write(str(tmp_path / f"ep{i:02d}.mcap"), action.astype(float), state.astype(float), frames,
               flip_gripper=(i == 2), drop_after=(60 if i == 4 else None))
    ds = load(str(tmp_path))
    assert ds.fmt == "mcap" and len(ds.episodes) == 6
    ep = ds.episodes[0]
    assert ep.state.shape == (150, 6) and ep.action.shape == (150, 6)
    assert abs(ep.fps - synth.FPS) < 0.5 and ep.videos and len(ep.videos[0].frames) == 150
    r = run_audit(ds, workers=1)
    codes = {(f.episode, f.code) for f in r.findings}
    assert (2, "sign.inverted") in codes, codes
    assert (4, "video.dropped_frames") in codes, codes
    assert not [f for f in r.findings if f.severity == "error" and f.episode in (0, 1, 3, 5)]
