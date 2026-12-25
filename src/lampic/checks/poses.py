"""Which columns belong to the pose of a hand, by their names."""

from __future__ import annotations

import re

import numpy as np

from ..context import is_gripper, is_rate

_POSE = re.compile(r"(?:^|[^a-z])(?:eef?|end_?effector|tcp|pose|cartesian)(?:[^a-z]|$)", re.I)
_PART = re.compile(r"(?:[._\s-]*(?:\[?\d+\]?|q?[xyzw]|[rw][xyz]|r[0-2][0-2]|roll|pitch|yaw|mm?|rad|deg|pos|position|orientation|orient|orn|ori|"
                   r"rot|rotation|rot_?vec|matrix|mat|site|angle|quat|quaternion|euler|rpy|xyz|trans|translation|axis_?angle|6d))+$", re.I)
_AXIS = re.compile(r"[._\s-](?:q?[xyzw]|r[xyz]|roll|pitch|yaw)$", re.I)
_NO_PLACE = re.compile(r"imu|acc|gyro|mag|time|stamp|mode|temp|flag|status|progress|torque|effort|volt", re.I)     # is_rate knows the electric current
FINGER = re.compile(r"thumb|index|middle|ring|pinky|little|palm|finger", re.I)
_BODY = re.compile(r"torso|waist|trunk|spine|lift|height|column|elevator|base|chassis|wheel|chest|pelvis|root|odom", re.I)
SWITCH = re.compile(r"(?:^|[^a-z])(?:mode|enabled?|active|clutch|engaged?|valid)(?:$|[^a-z])", re.I)
_FEATURE = re.compile(r"^.*?(?:^|\.)(?:observation\.state|action)\.(?=.)")


def pose_groups(names: list[str]) -> dict[str, list[int]]:
    """'left_ee' -> the columns left_ee_position_x to left_ee_orientation_w, for everything that looks like a pose."""
    out: dict[str, list[int]] = {}
    for j, n in enumerate(_FEATURE.sub("", str(n)) for n in names):     # left_ee_position.action.left_ee_position[0]
        # left_hand_pose_0 to _5 can be the motors of its fingers, left_hand_pose_x can not
        if _POSE.search(n) and (not is_gripper(n) or _AXIS.search(n)) and not is_rate(n) and "joint" not in n.lower() and not any(
                x.search(n) for x in (FINGER, _NO_PLACE)):
            key = _PART.sub("", n) or n
            out.setdefault(re.sub(r"(pose\w*)[._]pose$", r"\1", key, flags=re.I), []).append(j)       # end_effector_pose.pose_0
    return {k: c for k, c in out.items() if len(c) >= 3}


def _unturned(d: np.ndarray) -> np.ndarray:
    d = np.abs(np.nan_to_num(d))
    for turn in (2 * np.pi, 360.0):
        d = np.where(np.abs(d - turn) < 0.05 * turn, np.abs(d - turn), d)
    return d
