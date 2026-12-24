"""Checks for recordings of a person stored row by row (LeRobot, HDF5, ...): head cameras, gloves, hand-held grippers.

  integrity.hands_lost     a hand that was being tracked is marked as not found, for a long stretch or much of the episode
  integrity.hands_unmarked a tracked hand turns into zeros and no column says it was lost
  integrity.hands_held     a tracked hand repeats one exact pose: the tracker or the glove froze
  integrity.pose_held      a tracked head or hand-held gripper repeats one exact pose
  integrity.sensor_stuck   an accelerometer or gyroscope repeats one reading
  lag.slip, lag.*          the picture and the turn rate (gyroscope, or head pose) part ways during a recording

None of them needs a trained model, and none of them can see a hand: they read what the recording says about the hands.
A dataset of video alone gets nothing from the hand checks.
"""

from __future__ import annotations

import dataclasses
import re

import numpy as np

from ..config import Thresholds
from ..schema import ERROR, INFO, WARN, Dataset, Finding, VideoFeatures
from ._util import _runs, found_flags, named_person, named_robot, side_of
from .sync import LagEstimate, estimate_lag
from .video import _cam_rate

HELD_S = 1.0          # a live hand or a worn sensor never repeats one exact reading this long
LOST_S = 2.0          # a hand lost this long and then found again is worth a look
LOST_SHARE = 0.2      # ... or lost for this much of the episode
WINDOW_S = 10.0       # the delay is measured in windows this long, each half over the last
FAR_WINDOW_S = 20.0   # when part of a recording matches nothing: windows this long,
FAR_S = 4.0           # delays up to this many seconds,
FAR_MATCH = 0.6       # and a better match, because more delays are tried
MOVED = 0.01          # a hand or gripper that travels this far (m) in half a second is moving
MIN_MATCH = 0.5       # and a window counts only when picture and turn rate match this well

_HANDS = re.compile(r"keypoint|(?:^|[^a-z])kp|(?:^|[^a-z])mano(?:$|[^a-z])|hand_?joint|joints_(?:cam|world)|fingertip|skeleton", re.I)
_NOT_HAND = re.compile(r"^action|object|robot|humanoid|target|scene|goal", re.I)      # a command, or keypoints of something else
_HUMAN_HAND = re.compile(r"hand.*(?:keypoint|(?:^|[^a-z])kp)|keypoint.*hand|(?:^|[^a-z])mano(?:$|[^a-z])", re.I)
_TELLS = re.compile(r"(?:^|[^a-z])(?:is_?)?(?:valid|visible|visibility|detected|tracked|tracking|present|found|mask|conf|confidence|lost|missing|"
                    r"status|source|score|ok)(?:$|[^a-z])", re.I)
# columns beside the points that tell whether the hand, or one point of it, was found. "tracked_hand_x" is a point
_BESIDE = re.compile(r"score|valid|visible|present|conf|(?:^|[^a-z])(?:is_?)?(?:visibility|quality|detected|tracked|tracking|found|mask|"
                     r"lost|missing|status|ok)(?:[^a-z]*\d+[^a-z]*)?$", re.I)
_SCORE = re.compile(r"conf|score|visib|quality", re.I)       # the only marks that may take any value
_NOT_WORN = re.compile(r"object|robot|target|scene|goal|task|table|base|exo|extrin|third|world_?cam|static|^action", re.I)
_MIXED = ("observation.state", "action")     # everything glued together: the parts are looked at on their own
_SIDE_ONLY = re.compile(r"hand|finger|wrist|glove|tactile|arm|grip", re.I)
_FLAG_KEY = re.compile(r"valid|present|alive|status", re.I)
_NOT_HEAD = re.compile(r"depth|wrist|hand|grip|glove|finger|tactile|(?:^|[^a-z])aux", re.I)     # cameras that don't ride on the head
_GYRO = re.compile(r"gyro|angular_?vel|rotation_?rate|(?:^|[._])g[xyz]$", re.I)
_QUAT = re.compile(r"(?:^|[._])(?:q[wxyz0-3]|quat\w*[._]\d+|orientation_quat[._]?\d*)$", re.I)


def person_data(ds: Dataset) -> bool:
    """A recording of a person and not of a robot: robot_type says so, or it says nothing Lampic knows and the data
    carries keypoints of a hand. Joint encoders of a robot hand look just like a glove, so "hand_joints" is no proof."""
    if named_robot(ds):
        return False
    if named_person(ds):
        return True
    ep = next(iter(ds.episodes), None)
    return ep is not None and (any(_HUMAN_HAND.search(k) and not _NOT_HAND.search(k) for k in ep.signals)
                               or bool(found_flags(ds, any_name=False)))


def _timed(ds: Dataset) -> list:
    """The episodes that have a frame rate to count seconds with."""
    return [e for e in ds.episodes if np.isfinite(e.fps) and e.fps > 0]


def _held(same: np.ndarray, fps: float) -> list[tuple[int, int]]:
    """Runs of rows that repeat one reading for HELD_S or more. A sensor slower than the rows repeats between its
    readings, so a run also has to last five times as long as the usual wait for a new one."""
    fresh = np.nonzero(~same)[0]
    wait = float(np.median(np.diff(fresh))) if len(fresh) >= 5 else 1.0
    return [(max(a - 1, 0), b) for a, b in _runs(same) if b - a + 2 >= max(HELD_S * fps, 5 * wait) and b > a]


def _s(x: float) -> str:
    return f"{x:.1f} s" if x < 90 else f"{x / 60:.1f} min"


# ------------------------------------------------------------------ hands


def _sides(ep, key: str) -> dict[str, tuple[list[int], list[int]]]:
    """'left' / 'right' / ... -> (columns of the pose, columns beside them that tell whether it was found) in one feature."""
    X = ep.signals[key]
    names = [str(n) for n in ep.names.get(key) or []]
    cols: dict[str, list[int]] = {}
    for j in range(X.shape[1]):
        cols.setdefault((side_of(names[j]) if j < len(names) else None) or side_of(key) or "both", []).append(j)
    if list(cols) == ["both"] and X.shape[1] >= 60 and X.shape[1] % 2 == 0:
        h = X.shape[1] // 2
        cols = {"half 1": list(range(h)), "half 2": list(range(h, 2 * h))}
    tells = {j for j, n in enumerate(names[:X.shape[1]]) if _BESIDE.search(n)}
    if not tells and X.shape[1] in (84, 168) and len(X) and not any(re.search(r"[xyzw]$", n, re.I) for n in names):
        # 21 points of four numbers without names: x, y, z and a confidence from 0 to 1, unless the four are a rotation
        # or two places in the picture
        P = X.reshape(len(X), -1, 4)
        size = np.linalg.norm(P, axis=2)
        unit = (P >= 0) & (P <= 1)
        if unit[..., 3].all() and not unit[..., :3].all() and np.mean(np.abs(size[size > 0] - 1) < 0.01) < 0.5:
            tells = set(range(3, X.shape[1], 4))
    return {side: ([j for j in c if j not in tells], [j for j in c if j in tells]) for side, c in cols.items()}


def hand_columns(ep) -> dict[str, list[tuple[str, list[int]]]]:
    """'left' / 'right' -> [(feature, its columns)] that hold a tracked hand. When a feature names no side and is wide
    enough for two hands, its two halves are looked at apart ('half 1', 'half 2'): one glove can fail alone."""
    out: dict[str, list[tuple[str, list[int]]]] = {}
    for key, X in ep.signals.items():
        if key in _MIXED or not _HANDS.search(key) or _NOT_HAND.search(key) or X.ndim != 2 or X.shape[1] < 6 or \
                len(X) != ep.length:
            continue
        for side, (pose, _) in _sides(ep, key).items():
            if len(pose) >= 6:
                out.setdefault(side, []).append((key, pose))
    return out


def _beside(ep, key: str, side: str, gone: np.ndarray, live: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """The mark that sits in the feature of the pose itself, as (x, y, z, confidence) for each point or once for the
    hand. It keeps one value while the hand is GONE and hardly ever has it while the pose is LIVE. Marks of single
    points are read together: a point can be hidden while the hand is there."""
    if not gone.any() or not live.any():
        return []
    sides = _sides(ep, key)
    cols = sides.get(side, ([], []))[1]
    if side in ("left", "right"):
        cols = cols + sides.get("both", ([], []))[1]
    X = ep.signals[key]
    first = int(np.argmax(gone))
    for c in [[j] for j in cols] + ([cols] if len(cols) > 1 else []):
        off = np.all(X[:, c] == X[first, c], axis=1)
        if off[gone].mean() >= 0.98 and off[live].mean() <= 0.02:
            return [(key, off)]
    return []


def _marks(ep, side: str, flags: list[tuple[str, str, int]], gone: np.ndarray, pose: str = "") -> list[tuple[str, np.ndarray]]:
    """[(feature, frames it marks as lost)] for one hand: columns named as a "found" flag, and any other column that
    changes exactly when the hand is GONE. That one may hold any values: 0/255, a confidence, 1 for lost, a source."""
    out = [(k, ep.signals[k][:, c] == 0) for s, k, c in flags if s == side and k in ep.signals and ep.signals[k].shape[1] > c]
    if not out:
        out = [(k, ep.signals[k][:, c] == 0) for s, k, c in flags if s == "all" and k in ep.signals
               and ep.signals[k].shape[1] > c]
    if gone.any() and not gone.all():
        first = int(np.argmax(gone))
        for k, X in ep.signals.items():
            if X.ndim != 2 or len(X) != len(gone) or k == pose or any(k == o for o, _ in out):
                continue
            names = [str(n) for n in ep.names.get(k) or []]
            for c in range(X.shape[1]):
                n = names[c] if c < len(names) else ""
                # a lone column of that hand, or one whose name says that it tells whether the hand is there
                told = _TELLS.search(n) or (_TELLS.search(k) and k not in _MIXED)
                if not told and not (X.shape[1] == 1 and side_of(k) == side and k not in _MIXED):
                    continue
                its = side_of(n) or side_of(k)
                if (its and side in ("left", "right") and its != side) or _NOT_WORN.search(f"{k} {n}"):
                    continue
                # a force or a temperature that dropped out with the hand marks nothing: a mark has a few fixed values
                if not _SCORE.search(f"{k} {n}") and len(np.unique(X[:, c])) > 8:
                    continue
                off = X[:, c] == X[first, c]
                if (off & gone).sum() >= 0.98 * max(off.sum(), gone.sum()):
                    out.append((k, off))
                    break
    return [(k, g) for k, g in out if len(g) == ep.length]


def _held_s(runs: list[tuple[int, int]], fps: float) -> tuple[float, float, tuple[int, int]]:
    """(seconds in all runs, seconds of the longest, the longest)."""
    a, b = max(runs, key=lambda r: r[1] - r[0])
    return sum(y - x + 1 for x, y in runs) / fps, (b - a + 1) / fps, (a, b)


def _keep(worst: dict[str, Finding], f: Finding) -> None:
    """The longest of each kind."""
    if f.code not in worst or (f.value or 0) > (worst[f.code].value or 0):
        worst[f.code] = f


def check_hands(ds: Dataset) -> list[Finding]:
    """How long each tracked hand is lost, and whether the recording says so."""
    out: list[Finding] = []
    if not person_data(ds):
        return out
    flags = [f for f in found_flags(ds, any_name=False) if f[1] not in _MIXED]
    # one column per hand says whether it was found; thirteen say which sensors of a glove work
    flags = [f for f in flags if sum(g[:2] == f[:2] for g in flags) == 1]
    named = {s for s, _, _ in flags}
    lost_frames: dict[str, list[int]] = {}
    for ep in _timed(ds):
        hands = hand_columns(ep)
        for side in sorted(set(hands) | (named - {"all"} if named - {"all"} else named)):
            who = {"both": "hands", "all": "hands"}.get(side, f"{side} hand")
            marks: list[tuple[str, np.ndarray]] = _marks(ep, side, flags, np.zeros(ep.length, bool))
            worst: dict[str, Finding] = {}
            alive: list[tuple[str, np.ndarray]] = []      # [(feature, rows where it holds a pose)]
            for feat, cols in hands.get(side, []):
                X = ep.signals[feat][:, cols]
                # one number in every column is no pose: 0, or -1, or whatever the recorder fills in
                zero = np.all(X[:, :1] == X, axis=1) if len(X) else np.zeros(0, bool)
                if not len(X) or zero.all():
                    continue
                name = who
                if side.startswith("half"):
                    name = f"hand in columns {cols[0]} to {cols[-1]}"
                same = np.r_[False, np.all(np.diff(X, axis=0) == 0, axis=1)]
                live = ~zero & ~same
                alive.append((feat, live))
                # some trackers write zeros for a hand they lost, others keep its last pose
                kept = np.zeros(len(X), bool)
                for a, b in _held(same & ~zero, ep.fps):
                    kept[a + 1:b + 1] = True
                here = [m for g in (zero, kept) for m in _marks(ep, side, flags, g, feat) + _beside(ep, feat, side, g, live)]
                marks += [m for i, m in enumerate(here) if all(m[0] != k for k, _ in marks + here[:i])]
                told = np.any([g for _, g in here], axis=0) if here else np.zeros(len(X), bool)
                bare = [(a, b) for a, b in _runs(zero & ~told) if b - a + 1 >= max(3, int(round(0.1 * ep.fps)))]
                if bare:
                    n, longest, at = _held_s(bare, ep.fps)
                    _keep(worst, Finding("integrity", "integrity.hands_unmarked", ERROR if longest >= HELD_S else WARN,
                                         f"{name}: {feat} reads exactly {X[at[0], 0]:g} for {_s(n)} (longest {_s(longest)}) "
                                         f"and no column marks it, as far as Lampic can tell: a trainer takes that for a "
                                         f"real pose", episode=ep.index, frames=at, joint=feat, value=n))
                # a hand that rests can stay on the same pixels
                whole = bool(np.isfinite(X).all() and np.all(np.round(X) == X))
                held = [] if whole else _held(same & ~zero & ~told, ep.fps)
                if held:
                    n, longest, at = _held_s(held, ep.fps)
                    _keep(worst, Finding("integrity", "integrity.hands_held", ERROR,
                                         f"{name}: {feat} repeats one exact pose for {_s(n)} (longest {_s(longest)}): the "
                                         f"tracker or the glove froze", episode=ep.index, frames=at, joint=feat, value=n))
            out += worst.values()      # the same hand in another form (3-D, in the picture) says the same thing again
            if not marks:
                continue
            key, gone = marks[0]
            seen = np.nonzero(~gone)[0]
            # only the place of the hand is lost when the glove itself goes on reading
            still = next((f for f, on in alive if gone.any() and len(on) == len(gone) and on[gone].mean() > 0.5), None)
            if still is None:
                lost_frames.setdefault(who, []).extend((int(gone.sum()), len(gone)))
            if len(seen) < ep.fps:
                continue     # never really in view: a one-handed task, or a hand this task does not use
            inside = [(a, b) for a, b in _runs(gone) if a > seen[0] and b < seen[-1]]
            share = float(gone.mean())
            _, longest, at = _held_s(inside, ep.fps) if inside else (0.0, 0.0, None)
            if share < LOST_SHARE and longest < LOST_S:
                continue
            most = f", {_s(longest)} at the longest before it is found again" if inside else ""
            text = f"{who} not found in {share:.0%} of the episode{most} ({key} says so)" if still is None else \
                f"{who}: {key} is 0 in {share:.0%} of the episode{most}. {still} goes on reading, so only what {key} speaks for is lost"
            out.append(Finding("integrity", "integrity.hands_lost", WARN, text, episode=ep.index,
                               frames=at, joint=key, value=share))
    if lost_frames:
        parts = [f"{who} {sum(v[::2]) / max(sum(v[1::2]), 1):.0%}" for who, v in sorted(lost_frames.items())]
        out.append(Finding("integrity", "integrity.hands_share", INFO,
                           f"share of all frames where the recording says it did not find a hand: {', '.join(parts)}"))
    return out


def _poses(ep) -> list[tuple[str, np.ndarray]]:
    """[(feature, its values)] of every tracked pose: a position and a quaternion, for a head, a hand or a gripper."""
    return [(k, X) for k, X in ep.signals.items() if k not in _MIXED and X.ndim == 2 and X.shape[1] == 7 and len(X) >= 5
            and re.search(r"pose", k, re.I) and not _NOT_WORN.search(k)]


def carried(ep) -> np.ndarray | None:
    """Rows in which a hand or a gripper that a person carries is moving, from its pose. None without such a pose."""
    k = max(1, int(round(0.5 * ep.fps)))
    out = None
    for key, X in _poses(ep):
        if not _SIDE_ONLY.search(key) or len(X) != ep.length:
            continue
        i = np.arange(len(X))
        a, b = X[np.maximum(i - k // 2, 0)], X[np.minimum(i + k - k // 2, len(X) - 1)]
        with np.errstate(invalid="ignore"):
            far = np.linalg.norm(b[:, :3] - a[:, :3], axis=1) > MOVED
            size = [np.linalg.norm(q[:, 3:], axis=1) for q in (a, b)]
            turned = np.abs(np.sum(a[:, 3:] * b[:, 3:], axis=1)) < 0.9995 * size[0] * size[1]      # about 4 degrees
            real = np.all([np.abs(n - 1) < 0.05 for n in size], axis=0)      # zeros are no pose
        far, turned = far & real, turned & real
        out = (far | turned) if out is None else out | far | turned
    return out


def check_worn_poses(ds: Dataset) -> list[Finding]:
    """A tracked head or hand-held gripper that repeats one exact pose: the tracker lost it and kept the last one. A
    head is never that still. A gripper can lie on the table, so that is a warning."""
    out: list[Finding] = []
    if not person_data(ds):
        return out
    # a pose that never changes in any episode belongs to a fixed camera, or was never filled in
    moves = {k for ep in ds.episodes for k, X in _poses(ep) if np.any(X[0] != X)}
    for ep in _timed(ds):
        for key, X in _poses(ep):
            if key not in moves:
                continue
            if not np.isfinite(X).all() or not np.any(X):
                continue
            held = _held(np.r_[False, np.all(np.diff(X, axis=0) == 0, axis=1)] & np.any(X != 0, axis=1), ep.fps)
            if not held:
                continue
            n, longest, at = _held_s(held, ep.fps)
            head = bool(re.search(r"head|camera", key, re.I)) and not _SIDE_ONLY.search(key)
            share = n * ep.fps / len(X)
            why = "tracking froze" if head else "tracking froze, or it was lying still"
            out.append(Finding("integrity", "integrity.pose_held", ERROR if head and longest >= LOST_S and share < 0.98 else WARN,
                               f"{key} repeats one exact pose for {_s(n)} ({share:.0%} of the episode, longest {_s(longest)}): "
                               f"{why}", episode=ep.index, frames=at, joint=key, value=n))
    return out


# ------------------------------------------------------------------ motion sensors


def _motion_triples(ep) -> list[tuple[str, str, list[int]]]:
    """[(feature, 'gyroscope' or 'accelerometer' or 'motion sensor', its columns)] of every motion sensor in the rows."""
    out = []
    for key, X in ep.signals.items():
        if key in _MIXED or key.startswith("action") or X.ndim != 2 or len(X) != ep.length:
            continue
        names = [str(n) for n in ep.names.get(key) or []]
        axes: dict[str, list[int]] = {}
        for j, n in enumerate(names[:X.shape[1]]):
            m = re.match(r"^(.*?)[_.]?[xyz]$", n, re.I)
            if m and re.search(r"gyro|acc|angular_?vel|(?:^|[._])[ag]$", m.group(1), re.I):
                axes.setdefault(m.group(1), []).append(j)
        for c in axes.values():
            if len(c) == 3:
                out.append((key, "gyroscope" if _GYRO.search(names[c[0]]) else "accelerometer", c))
        if not axes and re.search(r"(?:^|[._])imu$", key, re.I) and X.shape[1] == 6:
            out.append((key, "motion sensor", list(range(6))))
        elif not axes and X.shape[1] == 3 and re.search(r"(?:^|[._])(?:gyro\w*|accel\w*|angular_?vel\w*)$", key, re.I):
            out.append((key, "gyroscope" if _GYRO.search(key) else "accelerometer", [0, 1, 2]))
    return out


def check_worn_sensors(ds: Dataset) -> list[Finding]:
    """A motion sensor worn by a person is never still: one reading repeated for a second is a frozen sensor or logger."""
    out: list[Finding] = []
    if not person_data(ds):
        return out
    for ep in _timed(ds):
        done = set()
        for key, what, cols in _motion_triples(ep):
            X = ep.signals[key][:, cols]
            same = np.r_[False, np.all(np.diff(X, axis=0) == 0, axis=1)] if len(X) else np.zeros(0, bool)
            held = _held(same, ep.fps)
            if not held:
                continue
            first = str((ep.names.get(key) or [""] * (cols[0] + 1))[cols[0]])
            unit = first.split(".")[0] if "." in first and not first.startswith(key) else ""    # H0 of H0.gyro_x
            if (key, unit) in done:
                continue
            done.add((key, unit))
            n, _, at = _held_s(held, ep.fps)
            whole = "for the whole episode" if n * ep.fps >= 0.98 * len(X) else f"for {_s(n)}"
            # a glove with a dead sensor that says so: the recording follows its own rule
            told = any(str(m) == unit and _FLAG_KEY.search(k) and np.mean(ep.signals[k][at[0]:at[1] + 1, j] == 0) > 0.9
                       for k in ep.signals if ep.signals[k].ndim == 2
                       for j, m in enumerate((ep.names.get(k) or [])[:ep.signals[k].shape[1]])) if unit else False
            if not np.any(X):
                out.append(Finding("integrity", "integrity.sensor_stuck", WARN,
                                   f"{key}{' ' + unit if unit else ''}: the {what} reads only 0 for the whole episode: it was "
                                   f"not fitted, not switched on, or not recorded", episode=ep.index, joint=key, value=n))
                continue
            out.append(Finding("integrity", "integrity.sensor_stuck", WARN if told else ERROR,
                               f"{key}{' ' + unit if unit else ''}: the {what} repeats one reading {whole}: "
                               + ("a dead sensor, and the recording marks it as such" if told else
                                  "the sensor or the logger froze"), episode=ep.index, frames=at, joint=key, value=n))
    return out


def turn_rate(ep) -> tuple[np.ndarray, np.ndarray, str] | None:
    """(seconds, turn rate, where it comes from) of the head or camera, from its gyroscope, else from its pose.
    Sensors on a hand, a glove or a gripper say nothing about where the head camera points and are left out."""
    if ep.length < 60 or not (np.isfinite(ep.fps) and ep.fps > 0 and np.isfinite(ep.t).all()):
        return None
    t = np.asarray(ep.t, float) - float(ep.t[0])
    for key, what, cols in _motion_triples(ep):
        names = [str(n) for n in ep.names.get(key) or []]
        if what == "accelerometer" or _SIDE_ONLY.search(key) or any(_SIDE_ONLY.search(names[j]) for j in cols if j < len(names)):
            continue
        X = ep.signals[key][:, cols]
        if len(cols) == 6:     # no names: the half that holds gravity is the accelerometer
            pull = [float(np.nanmedian(np.linalg.norm(X[:, s:s + 3], axis=1))) for s in (0, 3)]
            X = X[:, 3:] if pull[0] >= pull[1] else X[:, :3]
        w = np.linalg.norm(X, axis=1)
        if np.isfinite(w).mean() > 0.9 and np.nanstd(w) > 1e-6:
            return t, np.nan_to_num(w), "gyroscope"
    for key, X in ep.signals.items():
        if key in _MIXED or not re.search(r"head|camera", key, re.I) or \
                not re.search(r"pose|quat|rot", key, re.I) or X.ndim != 2 or len(X) != ep.length:
            continue
        names = [str(n) for n in ep.names.get(key) or []]
        q = [j for j, n in enumerate(names[:X.shape[1]]) if _QUAT.search(n)]
        if len(q) != 4:
            continue
        Q = X[:, q]
        size = np.linalg.norm(Q, axis=1)
        if not (np.isfinite(size).all() and np.median(np.abs(size - 1)) < 0.05):
            continue
        Q = Q / np.maximum(size, 1e-9)[:, None]
        # a pose written less often than the rows repeats: measure the turn between fresh poses
        new = np.r_[True, np.any(np.diff(Q, axis=0) != 0, axis=1)]
        k = np.nonzero(new)[0]
        if len(k) < 60 or len(k) < 0.3 * len(Q):
            continue
        ang = 2 * np.arccos(np.clip(np.abs(np.sum(Q[k[1:]] * Q[k[:-1]], axis=1)), 0, 1))
        w = ang / np.maximum(np.diff(t[k]), 1e-6)
        return t, np.interp(t, (t[k[1:]] + t[k[:-1]]) / 2, np.minimum(w, 20.0)), "head pose"
    return None


# ------------------------------------------------------------------ one clock


def find_slip(t: np.ndarray, w: np.ndarray, vf: VideoFeatures, rate: float, th: Thresholds
              ) -> tuple[tuple[float, float, float, bool] | None, float]:
    """((delay before in ms, delay after, seconds where it changes, whether it crept there) or None, share of the
    recording that could be timed), for a delay between picture and turn rate that does not stay put. The delay is measured in short windows. Both sides need two good windows that agree with each other."""
    found, matched = _slip(t, w, vf, rate, th, WINDOW_S, th.lag_window_s, MIN_MATCH)
    if found is None and matched < 0.8:
        # part of the recording matches nothing within half a second: look further away, in longer windows
        found, _ = _slip(t, w, vf, rate, th, FAR_WINDOW_S, FAR_S, FAR_MATCH)
    return found, matched


def _starts(t: np.ndarray, window: float, step: float) -> np.ndarray:
    """Where the windows begin, STEP seconds apart. Only windows that can hold 60 rows are named: one wrong timestamp
    (a Unix time, nanoseconds) can make a recording look as if it lasted 50 years."""
    bins, rows = np.unique(np.floor((t - t[0]) / step), return_counts=True)
    k = int(np.ceil(window / step))
    first = np.unique((bins[:, None] - np.arange(k)).ravel())
    upto = np.r_[0, np.cumsum(rows)]
    held = upto[np.searchsorted(bins, first + k)] - upto[np.searchsorted(bins, first)]
    first = first[(held >= 60) & (first >= 0)] * step + t[0]
    return first[first < t[-1] - window * 0.9]


def _slip(t, w, vf, rate, th, window: float, reach: float, match: float) -> tuple[tuple | None, float]:
    """(what find_slip returns, share of the windows that matched), for one window length and one longest delay."""
    at, lags, tried = [], [], 0
    for a in _starts(t, window, WINDOW_S / 2):
        s = (t >= a) & (t < a + window)
        if s.sum() < 60:
            continue
        tried += 1
        lag, r, *_ = estimate_lag(t[s], w[s], vf, rate, reach)
        if np.isfinite(lag) and r >= match:
            at.append(a + window / 2)
            lags.append(lag)
    share = len(lags) / tried if tried else 1.0
    if share < 0.5:
        return None, share      # mostly no match: this camera does not ride with the sensor, or the head hardly moves
    best = None
    x = np.array(lags)
    for k in range(2, len(x) - 1):
        a, b = float(np.median(x[:k])), float(np.median(x[k:]))
        wob = max(float(np.median(np.abs(x[:k] - a))), float(np.median(np.abs(x[k:] - b))))
        jump = abs(b - a)
        # each window must look like its own side: a delay that wanders between the two is noise, not a slip
        astray = [int(np.sum(np.abs(x[:k] - b) < np.abs(x[:k] - a))), int(np.sum(np.abs(x[k:] - a) < np.abs(x[k:] - b)))]
        if astray[0] > k // 10 or astray[1] > (len(x) - k) // 10:
            continue
        # of all places to cut, the one that leaves the least unexplained is when it slipped
        rest = float(np.abs(x[:k] - a).sum() + np.abs(x[k:] - b).sum())
        if jump >= max(th.lag_warn_ms, 1500 / _cam_rate(vf, rate)[0]) and wob <= jump / 3 and (best is None or rest < best[0]):
            best = (rest, a, b, (at[k - 1] + at[k]) / 2)
    if best is None:
        return None, share
    # a straight line through the delays that fits better than a step: the clocks run at different speeds
    crept = float(np.abs(x - np.polyval(np.polyfit(at, x, 1), at)).sum()) < best[0] if len(x) >= 5 else False
    if crept:
        ends = np.polyval(np.polyfit(at, x, 1), [t[0], t[-1]])
        return (float(ends[0]), float(ends[1]), best[3], True), share
    return (*best[1:], False), share


def other_camera(name: str) -> bool:
    """A camera that does not ride on the head, by its name."""
    return bool(_NOT_HEAD.search(name))


def not_on_head(videos: dict[int, list[VideoFeatures]], ests: list[LagEstimate]) -> dict[int, list[VideoFeatures]]:
    """The videos of cameras that check_clock could not time, by name or because the picture never followed the head."""
    timed = {e.camera for e in ests if np.isfinite(e.lag_ms) and e.corr >= MIN_MATCH}
    return {i: [v for v in vfs if v.camera not in timed] for i, vfs in videos.items()}


def check_clock(ds: Dataset, videos: dict[int, list[VideoFeatures]], th: Thresholds
                ) -> tuple[list[Finding], list[LagEstimate]]:
    """Does the picture turn when the head turns, and does the delay between them stay the same all the way through?
    Only cameras that ride with the sensor can be judged: a wrist camera does not match the head and is left out."""
    out: list[Finding] = []
    ests: dict[str, list[LagEstimate]] = {}
    eps = {e.index: e for e in ds.episodes}
    source = "gyroscope"
    tried = 0
    slipped = set()
    partly = 0
    for ei, vfs in videos.items():
        got = turn_rate(eps[ei])
        if got is None:
            continue
        _, w, source = got
        for vf in vfs:
            t = got[0]
            if len(vf.t) < 60 or other_camera(vf.camera):
                continue
            tried += 1
            mid = dataclasses.replace(vf, t=vf.t - 0.5 * _cam_rate(vf, eps[ei].fps)[1])
            lag, r, lx, cy = estimate_lag(t, w, mid, eps[ei].fps, th.lag_window_s)
            # timestamps that run at another speed than the pictures: do the two match row by row instead?
            row = np.arange(len(t)) / eps[ei].fps
            apart = float(t[-1] - row[-1])
            if abs(apart) * 1000 >= th.lag_error_ms and r < MIN_MATCH:
                lag2, r2, lx2, cy2 = estimate_lag(row, w, mid, eps[ei].fps, th.lag_window_s)
                if np.isfinite(lag2) and r2 >= MIN_MATCH:
                    out.append(Finding("lag", "lag.timestamps", ERROR,
                                       f"{vf.camera}: the timestamps do not fit the picture. Row by row the picture follows "
                                       f"the {source} (match r={r2:.2f}, picture {_when(lag2)}), by the timestamp column it "
                                       f"does not (r={max(r, 0):.2f}): the timestamps span {abs(apart):.1f} s "
                                       f"{'more' if apart > 0 else 'less'} than the rows do at {eps[ei].fps:g} fps, so a loader that looks "
                                       f"frames up by time takes the wrong ones", episode=ei, camera=vf.camera,
                                       value=apart * 1000))
                    t, lag, r, lx, cy = row, lag2, r2, lx2, cy2
            ests.setdefault(vf.camera, []).append(LagEstimate(ei, vf.camera, lag, r, lx, cy))
            slip, matched = find_slip(t, w, mid, eps[ei].fps, th)
            partly += slip is None and r >= MIN_MATCH and matched < 0.8
            if slip:
                a, b, when, crept = slip
                how = f"{_when(a)} at the start and drifts to {_when(b)} at the end" if crept else \
                    f"{_when(a)} until about {when:.0f} s and {_when(b)} after it"
                slipped.add((ei, vf.camera))
                out.append(Finding("lag", "lag.slip", ERROR if abs(b - a) >= th.lag_error_ms else WARN,
                                   f"{vf.camera}: the picture and the {source} do not stay together: the picture is {how}",
                                   episode=ei,
                                   camera=vf.camera, value=b - a))
    for cam, es in ests.items():
        good = [e for e in es if np.isfinite(e.lag_ms) and e.corr >= MIN_MATCH and (e.episode, cam) not in slipped]
        if len(good) < 3 and len(good) < len(es):
            continue
        if not good:
            continue
        lags = np.array([e.lag_ms for e in good])
        med = float(np.median(lags))
        spread = float(np.median(np.abs(lags - med))) * 1.4826
        out.append(Finding("lag", "lag.typical", WARN if abs(med) >= th.lag_abs_warn_ms else INFO,
                           f"{cam}: the picture is {_when(med)} against the {source} (median of {len(good)} recordings, "
                           f"one frame = {1000 / ds.fps:.0f} ms)", camera=cam, value=med))
        limit = max(th.lag_warn_ms, 1500 / ds.fps, 3 * spread)
        for e in good:
            dev = e.lag_ms - med
            if len(good) >= 3 and abs(dev) >= limit:
                sure = len(good) >= 8 and abs(dev) >= max(th.lag_error_ms, 5 * spread)
                out.append(Finding("lag", "lag.desync", ERROR if sure else WARN,
                                   f"{cam}: the picture is {_when(e.lag_ms)} against the {source} in this recording, and "
                                   f"{_when(med)} in the others (match r={e.corr:.2f})", episode=e.episode, camera=cam,
                                   value=e.lag_ms))
    ok = sum(1 for es in ests.values() for e in es if np.isfinite(e.lag_ms) and e.corr >= MIN_MATCH)
    if tried and not ok and not slipped:
        out.append(Finding("lag", "lag.unmeasured", INFO,
                           f"within {th.lag_window_s:g} s the picture never followed the {source} well enough to time it "
                           f"({tried} videos tried)"))
    if partly:
        out.append(Finding("lag", "lag.partly", INFO,
                           f"in {partly} of {tried} videos the picture followed the {source} only part of the time: a change of "
                           f"the delay in the rest would not be seen"))
    return out, [e for es in ests.values() for e in es]


def _when(ms: float) -> str:
    return "on time" if abs(ms) < 5 else f"{abs(ms):.0f} ms {'late' if ms > 0 else 'early'}"
