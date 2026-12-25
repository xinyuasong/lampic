"""Check 5 (velocity/jerk spikes, zero dropouts) and check 8 (gripper/joint sign inversion,
leader-follower calibration drift)."""

from __future__ import annotations

import dataclasses
import itertools
import re

import numpy as np

from ..context import Context, is_gripper, is_rate
from ..schema import ERROR, INFO, WARN, Dataset, Finding
from ._util import (
    _ROLE,
    DELTA_NAME,
    GUESS,
    _corr,
    _runs,
    _strip,
    action_is_delta,
    discrete_channel,
    explained_rows,
    gripper_like_channels,
    marked_missing,
    named_person,
    orientation_channels,
    paired_spaces,
    quaternion_groups,
)


def _zero_action_convention(ds: Dataset) -> tuple[bool, int, float]:
    """All-zero action rows in most episodes (not a rare event) are a convention: a 'no-op' / hold
    command, as in many delta-action datasets (the reason OpenVLA filters 'no_noops'). Returns
    (is_convention, episodes with zero rows, share of frames)."""
    n_eps = n_hit = 0
    zeros = total = 0
    for e in ds.episodes:
        A = e.signals.get("action")
        if A is None or len(A) < 4:
            continue
        z = int(np.all(A == 0, axis=1).sum())
        n_eps += 1
        n_hit += z > 0
        zeros += z
        total += len(A)
    share = zeros / total if total else 0.0
    return (n_eps >= 3 and n_hit >= 0.5 * n_eps and share >= 0.01), n_hit, share


def _moving_step_p99(ds: Dataset, ctx: Context, moving: float = 0.3, min_frames: int = 200) -> dict[str, np.ndarray]:
    """Per feature and joint: the 99th percentile of |frame-to-frame change| over the frames where the
    robot moves. Only when there are enough moving frames, and only matters when the robot is still
    for much of the time (else it is about the same as the all-frames p99)."""
    out: dict[str, np.ndarray] = {}
    for feat in ("observation.state", "action"):
        parts = []
        for ep in ds.episodes:
            X = ep.signals.get(feat)
            m = ctx.motion.get(ep.index)
            if X is None or m is None or len(X) < 4 or len(m) != len(X):
                continue
            mv = (m[1:] > moving) | (m[:-1] > moving)
            if mv.any():
                parts.append(np.abs(np.diff(X, axis=0))[mv])
        if parts:
            D = np.concatenate(parts)
            if len(D) >= min_frames:
                with np.errstate(all="ignore"):
                    out[feat] = np.nan_to_num(np.nanpercentile(D, 99, axis=0))
    return out


_XYZ = re.compile(r"^(.*?)[._]?([xyz])$", re.I)
_QUAT = re.compile(r"^(.*?)[._]?q([xyzw])$", re.I)


def _groups(names: list[str], rx: re.Pattern, parts: str) -> dict[str, list[int]]:
    """prefix -> column indexes in PARTS order, for names like 'left_target_x'..'_z' (or ..._qx.._qw)."""
    found: dict[str, dict[str, int]] = {}
    for j, n in enumerate(names):
        m = rx.match(str(n))
        if m and not (rx is _XYZ and m.group(1).lower().rstrip("_.").endswith(("_q", ".q", "quat")) or
                      rx is _XYZ and m.group(1).lower().endswith("q")):
            found.setdefault(m.group(1), {})[m.group(2).lower()] = j
    return {p: [d[c] for c in parts] for p, d in found.items() if all(c in d for c in parts)}


def _looks_like_delta(ds: Dataset, feat: str, cols: list[int]) -> bool:
    """x/y/z that swing both ways around 0 on at least two axes are a step or velocity command
    (Bridge, RT-1, DROID conversions), not a position: there exactly 0 is a normal pause. A real
    position in the robot's base frame sits on one side of 0 on most axes (x ahead, z above)."""
    both = 0
    for c in cols:
        vals = [e.signals[feat][:, c] for e in ds.episodes
                if e.signals.get(feat) is not None and e.signals[feat].shape[1] > c]
        if not vals:
            return False
        v = np.concatenate(vals)
        v = v[np.isfinite(v) & (v != 0)]
        if len(v) < 20:
            return False
        pos = float(np.mean(v > 0))
        if 0.2 <= pos <= 0.8:
            both += 1
    return both >= 2


def _pose_zero_runs(ds: Dataset, feat: str) -> dict[int, list[tuple[str, int, int, int]]]:
    """Episode -> [(group, first, last, length)] where a 3-D position (x, y, z) reads exactly 0.0 on
    all three axes. A real position is never exactly (0, 0, 0) frame after frame: it is a tracker or
    teleop target that is not engaged yet, or lost. Only for groups that are non-zero in most frames."""
    names = next((e.names.get(feat) for e in ds.episodes if e.names.get(feat)), None) or []
    groups = _groups(names, _XYZ, "xyz")
    if not groups:
        return {}
    zero_share = {}
    for g, cols in groups.items():
        z = n = 0
        for e in ds.episodes:
            X = e.signals.get(feat)
            if X is None or X.shape[1] <= max(cols):
                continue
            zz = np.all(X[:, cols] == 0, axis=1)
            z += int(zz.sum())
            n += len(zz)
        zero_share[g] = z / n if n else 1.0
    delta = {g: _looks_like_delta(ds, feat, cols) for g, cols in groups.items()}
    marked = marked_missing(ds, feat)[0]   # zeros the dataset itself explains: that hand was not found
    out: dict[int, list] = {}
    for e in ds.episodes:
        X = e.signals.get(feat)
        if X is None:
            continue
        for g, cols in groups.items():
            if zero_share[g] > 0.5 or delta[g] or X.shape[1] <= max(cols):
                continue  # mostly zero: an unused group (dead-joint checks cover it); or a delta /
                # velocity command, where (0, 0, 0) just means "hold still this step"
            z = np.all(X[:, cols] == 0, axis=1)
            if e.index in marked:
                z &= ~np.all(marked[e.index][:, cols], axis=1)
            for a, b in _runs(z):
                if b - a + 1 >= 2 or a == 0:
                    out.setdefault(e.index, []).append((g, a, b, len(X)))
    return out


def check_pose_targets(ds: Dataset, ctx: Context) -> list[Finding]:
    """Position targets stuck at exactly (0, 0, 0), and quaternion sign flips (q -> -q)."""
    out: list[Finding] = []
    for feat in ("action", "observation.state"):
        for ei, runs in _pose_zero_runs(ds, feat).items():
            ep = next(e for e in ds.episodes if e.index == ei)
            fps = ep.fps or ctx.fps or 30
            for g, a, b, n in runs:
                k = b - a + 1
                label = g.rstrip("_.") or "xyz"
                if a == 0 and b == n - 1:
                    msg = (f"{feat} '{label}' x/y/z is exactly 0 for the whole episode ({n} frames) while other "
                           f"episodes have real values: that side was not tracked/engaged here, so the policy "
                           f"learns (0, 0, 0) as a target. Drop the episode or mask that side")
                elif a == 0:
                    msg = (f"{feat} '{label}' x/y/z is exactly 0 for the first {k} frames ({k / fps:.2f} s), then jumps to a "
                           f"real position: the tracker/teleop target was not initialised yet. Trim those frames")
                else:
                    msg = (f"{feat} '{label}' x/y/z drops to exactly 0 for {k} frames ({k / fps:.2f} s, "
                           f"{a / fps:.2f}-{b / fps:.2f} s) and comes back: tracking lost mid-episode")
                out.append(Finding("spikes", "spikes.pose_zero", WARN, msg, episode=ei, frames=(int(a), int(b)),
                                   joint=label, value=float(k)))
        names = next((e.names.get(feat) for e in ds.episodes if e.names.get(feat)), None) or []
        for g, cols in {**quaternion_groups(names), **_groups(names, _QUAT, "xyzw")}.items():
            for e in ds.episodes:
                X = e.signals.get(feat)
                if X is None or X.shape[1] <= max(cols) or len(X) < 2:
                    continue
                q = X[:, cols].astype(np.float64)
                nrm = np.linalg.norm(q, axis=1)
                ok = (np.abs(nrm - 1) < 0.05)
                d = np.sum(q[1:] * q[:-1], axis=1)
                flips = np.nonzero((d < -0.5) & ok[1:] & ok[:-1])[0]
                if len(flips):
                    i = int(flips[0])
                    turn = float(np.degrees(2 * np.arccos(np.clip(abs(d[i]), 0, 1))))
                    out.append(Finding("spikes", "spikes.quat_sign_flip", WARN,
                                       f"{feat} '{g.rstrip('_.') or 'q'}' quaternion flips sign in {len(flips)} frame(s) "
                                       f"(first at frame {i + 1}: q -> -q"
                                       + (f" plus a {turn:.0f} degree turn" if turn >= 10 else "") +
                                       "). q and -q are the same rotation, but a policy regressing the four numbers sees "
                                       "a jump of up to 2 per component: make the sign consistent (e.g. qw >= 0, or "
                                       "keep the dot product with the previous frame positive)",
                                       episode=e.index, frames=(i, i + 1), joint=g, value=float(len(flips))))
    return out


def _stick_commands(ds: Dataset, min_frames: int = 200) -> dict[int, tuple[float, float]]:
    """{action channel: (edge, step)} for commands that rest at exactly 0, like a stick that drives a base.
    EDGE is where the stick's dead zone ends: near it the command hops between 0 and that value without a message
    being lost. STEP is a large change per frame while the stick is held (0 if that is too rare)."""
    mats = [(e.fps, e.action) for e in ds.episodes if e.action is not None and e.action.ndim == 2 and len(e.action)]
    out = {}
    for j in range(min((a.shape[1] for _, a in mats), default=0)):
        x = np.concatenate([a[:, j] for _, a in mats])
        size = np.abs(x[np.isfinite(x) & (x != 0)])
        rests = sum(b - a + 1 for fps, m in mats for a, b in _runs(m[:, j] == 0) if b - a + 1 >= fps)
        if len(size) and rests >= 0.2 * len(x):
            held = np.concatenate([np.abs(np.diff(m[:, j]))[(m[1:, j] != 0) | (m[:-1, j] != 0)] for _, m in mats])
            held = held[np.isfinite(held)]
            out[j] = float(np.percentile(size, 1)), float(np.percentile(held, 95)) if len(held) >= min_frames else 0.0
    return out


_ROTVEC = re.compile(r"^(.*?)[._]?r([xyz])$", re.I)


def _turned_over(a: np.ndarray, b: np.ndarray) -> bool:
    """Rotation vectors A and B lie a full turn apart and are the same rotation, to within 9 degrees."""
    def quat(v):
        turn = np.linalg.norm(v)
        return np.r_[np.cos(turn / 2), v / max(turn, 1e-12) * np.sin(turn / 2)]
    return bool(np.linalg.norm(b - a) > np.pi and abs(quat(a) @ quat(b)) > np.cos(0.075))


def _jump_reason(ep, ctx: Context, feat: str, j: int, i: int, wrap: bool) -> str:
    """What a jump of channel J of FEAT between frame I and I + 1, that does not come back, most likely is."""
    if wrap:
        return "an angle wrapping around a full turn (unwrap it, e.g. np.unwrap, if a policy predicts it)"
    x = ep.signals[feat]
    for cols in _groups(ep.names[feat], _ROTVEC, "xyz").values():
        if j in cols and max(cols) < x.shape[1] and _turned_over(x[i, cols], x[i + 1, cols]):
            return ("the same rotation written the other way round (a rotation vector that changes by a full turn), so nothing "
                    "moved. A policy that predicts these three numbers still sees a jump")
    ref = "observation.state" if ep.state is not None else feat
    s, sc = ep.signals[ref], ctx.scales.get(ref, [])
    w = min(s.shape[1], len(sc), len(ep.names[ref]))
    cols = [c for c in range(w) if sc[c].range > 1e-9 and not is_rate(str(ep.names[ref][c]))]
    # does the robot itself jump here, one frame of delay either way?
    near = np.abs(np.diff(s[max(i - 1, 0): i + 3, :w], axis=0))[:, cols]
    limit = np.array([max(6 * sc[c].dabs_p99, 0.05 * sc[c].range) for c in cols])
    if len(cols) >= 3 and (near > limit).any(axis=0).mean() >= 0.5:
        return ("most joints jump here at once, so the recording skips: it was cut, rows are missing, or the readings had "
                "stood still before")
    other = "observation.state" if feat == "action" else "action"
    own = _ROLE.sub("", _strip(str(ep.names[feat][j])))
    y, sy = ep.signals.get(other), ctx.scales.get(other, [])
    for c, n in enumerate(ep.names.get(other) or []):
        if y is None or c >= min(y.shape[1], len(sy)) or _ROLE.sub("", _strip(str(n))) != own or sy[c].range <= 1e-9:
            continue
        if np.abs(np.diff(y[max(i - 1, 0): i + 3, c])).max(initial=0) > max(6 * sy[c].dabs_p99, 0.05 * sy[c].range):
            return ("the command and the reading of this joint jump together, faster than it ever moves: lost rows, or a zero "
                    "point that was set again")
    if abs(x[i + 1, j] - x[i, j]) >= 0.95 * ctx.scales[feat][j].range:
        return ("from one end of its range to the other: an angle or a counter that wraps around, a switch, or lost rows")
    if feat == "action" and ep.state is None:
        return "the command jumps: a new target far away, a switch between two controllers, or lost commands"
    if feat == "action":
        return ("the command jumps, not the robot: a new target far away, a switch between two controllers, or lost commands. "
                "The robot can't follow it in one frame")
    return ("this reading jumps on its own, faster than it ever moves: a sensor or tracker that lost its place, or a setting "
            "that switches")


_PLACE_NAME = re.compile(r"position|height|angle|(?:^|[^a-z])q?pos(?:$|[^a-z])", re.I)     # a stick says how fast, not where


def _no_joint(ds: Dataset) -> set[int]:
    """Command channels, by name, of which no joint reading tells where they ended up: a walking speed, a trigger. Without
    names nobody can say, so then there are none."""
    ep = next((e for e in ds.episodes if e.action is not None and e.names.get("action")), None)
    if ep is None or ep.state is None:
        return set()
    plain = lambda n: _ROLE.sub("", _strip(str(n)))  # noqa: E731
    read = {plain(n) for n in ep.names.get("observation.state") or []}
    if any(n.startswith("[") for n in read):
        return set()
    told = [plain(n) for n in ep.names["action"]]
    if sum(n in read for n in told) < 3:       # the two sides use other names, so a missing one means nothing
        return set()
    return {j for j, n in enumerate(told) if not n.startswith("[") and n not in read
            and not _PLACE_NAME.search(str(ep.names["action"][j]))}


def _lost_for_a_while(x: np.ndarray, i: int, fps: float) -> bool:
    """The step from row I to I + 1 is the start or the end of a stretch of zeros, up to a second long, between two
    values that are about the same."""
    at = i + 1 if x[i + 1] == 0 else i
    a = b = at
    while a > 0 and x[a - 1] == 0:
        a -= 1
    while b < len(x) - 1 and x[b + 1] == 0:
        b += 1
    if a == 0 or b == len(x) - 1 or b - a + 1 > fps:
        return False
    return abs(x[b + 1] - x[a - 1]) <= 0.25 * abs(x[a - 1])


def _only_gripper(ds: Dataset, feat: str, inferred: set[int]) -> bool:
    """Does nothing but a gripper, or a switch with a few positions, move in FEAT? All zeros is then one of its positions."""
    mats = [(e.signals[feat], e.names.get(feat) or []) for e in ds.episodes if len(e.signals.get(feat, ()))]
    if not mats or len({x.shape[1] for x, _ in mats}) > 1:
        return False
    X, nm = np.concatenate([x for x, _ in mats]), mats[0][1]
    # two that are at 0 together have lost a message when one of them works far away from 0
    far = [len(np.unique(v)) > 10 and np.abs(v).min() > 0.25 * np.ptp(v) for x in X.T if (x != x[0]).any()
           for v in [x[np.isfinite(x) & (x != 0)]]]
    if len(far) >= 2 and any(far):
        return False
    # a lost message leaves a few zeros in a joint that holds still, a switch is often at 0
    return all(j in inferred or (j < len(nm) and is_gripper(str(nm[j]))) or (np.mean(x == 0) >= 0.05 and len(np.unique(x)) <= 3)
               for j, x in enumerate(X.T) if (x != x[0]).any())


def check_spikes(ds: Dataset, ctx: Context) -> list[Finding]:
    out = []
    guess = named_person(ds)
    sticks = _stick_commands(ds)
    free = _no_joint(ds) & set(sticks)
    # frames where a pose target sits at exactly (0, 0, 0): check_pose_targets explains them, so the
    # jump onto or off that placeholder is not also called a teleport
    zero_runs = {feat: _pose_zero_runs(ds, feat) for feat in ("action", "observation.state")}
    noop, n_noop, noop_share = _zero_action_convention(ds)
    if noop:
        out.append(Finding("spikes", "spikes.noop_actions", INFO,
                           f"{noop_share:.0%} of action frames are all zeros, in {n_noop} episodes: a 'no-op' / hold "
                           f"command, not dropped messages. Some recipes drop these frames before training "
                           f"(OpenVLA's no_noops) so the policy doesn't learn to stand still", value=noop_share))
    inferred_grip = {f: gripper_like_channels(ds, f) for f in ("observation.state", "action")}
    only_grip = {f: _only_gripper(ds, f, inferred_grip[f]) for f in ("observation.state", "action")}
    moving_p99 = _moving_step_p99(ds, ctx)
    marked = {f: marked_missing(ds, f)[0] for f in ("observation.state", "action")}
    for ep in ds.episodes:
        for feat in ("observation.state", "action"):
            X = ep.signals.get(feat)
            sc = ctx.scales.get(feat)
            if X is None or sc is None or len(X) < 4:
                continue
            nm = ep.names[feat]
            # whole frame of exact zeros between non-zero frames: a dropped message
            # (not for velocity commands, where all zeros just means "hold still")
            allzero = np.all(X == 0, axis=1)
            if feat == "action" and (noop or action_is_delta(ds)):
                allzero[:] = False
            if feat == "action" and nm and sum(bool(DELTA_NAME.search(n)) for n in nm) >= len(nm) / 2:
                allzero[:] = False
            if only_grip[feat]:         # 0 is open or closed
                allzero[:] = False
            gone = marked[feat].get(ep.index)
            allzero &= ~explained_rows(X, gone)
            step = float(np.nanmedian(np.linalg.norm(np.diff(X, axis=0), axis=1))) if len(X) > 2 else 0.0
            for a, b in _runs(allzero):
                # a dropped message is a big jump to zero and back; a step/velocity command at zero
                # ("hold still") is the same size as its normal frame-to-frame changes
                if (a > 0 and b < len(X) - 1 and np.any(X[a - 1] != 0) and np.any(X[b + 1] != 0)
                        and min(np.linalg.norm(X[a - 1]), np.linalg.norm(X[b + 1])) > 10 * step):
                    out.append(Finding("spikes", "spikes.zero_frame", ERROR,
                                       f"{feat}: every joint reads exactly 0.0 for {b - a + 1} frame(s) between normal readings (dropped message)",
                                       episode=ep.index, frames=(a, b)))
            orient = orientation_channels(X, nm)
            mp99 = moving_p99.get(feat)
            for j in range(min(X.shape[1], len(sc))):
                x = X[:, j]
                s = sc[j]
                if s.range <= 1e-9 or j in orient or discrete_channel(x) or (j < len(nm) and guess and GUESS.search(str(nm[j]))):
                    continue
                # a normal step is judged while the robot moves: a robot that waits between moves
                # (a policy thinking, an operator pausing) would otherwise make every move look like a spike
                p99 = max(s.dabs_p99, float(mp99[j])) if mp99 is not None and j < len(mp99) else s.dabs_p99
                edge, held = sticks.get(j, (0.0, 0.0)) if feat == "action" else (0.0, 0.0)
                p99 = max(p99, held)
                rate_like = is_rate(str(nm[j])) if j < len(nm) else False
                d = np.diff(x)
                missing = gone[:, j] if gone is not None else np.zeros(len(x), dtype=bool)
                d[missing[1:] | missing[:-1]] = 0.0   # onto or off a "not found" zero: nothing moved
                # one or two encoder ticks on a joint that is otherwise still is sensor noise,
                # not a glitch: never call a jump smaller than a few quantisation steps a spike
                nz = np.abs(d[np.abs(d) > 0])
                tick = float(nz.min()) if len(nz) else 0.0
                grip = is_gripper(nm[j]) or (j in inferred_grip.get(feat, ()))
                # grippers snap open/shut in a frame or two by design (often binary commands)
                thr = max(6.0 * p99, (0.25 if grip else 0.08) * s.range, 3.0 * tick)
                big = np.nonzero(np.abs(d) > thr)[0]
                reported = set()
                # short runs of exactly 0.0 between readings that are clearly away from zero
                # (and on the same side of it): a dropped encoder read written as 0.0
                away = max(3.0 * p99, 0.05 * s.range)
                for a, b in _runs((x == 0.0) & ~missing):
                    if b - a + 1 > 3 or a == 0 or b == len(x) - 1:
                        continue
                    l, r = x[a - 1], x[b + 1]
                    if min(abs(l), abs(r)) > max(away, 2 * edge) and np.sign(l) == np.sign(r):
                        out.append(Finding("spikes", "spikes.zero_dropout", ERROR,
                                           f"{feat} '{nm[j]}' reads exactly 0.0 for {b - a + 1} frame(s) between {l:.3g} and {r:.3g}: dropped encoder read",
                                           episode=ep.index, frames=(int(a), int(b)), joint=nm[j], value=float(l)))
                        reported.update(range(a - 1, b + 1))
                for i in big:
                    if i in reported or allzero[i + 1]:
                        continue
                    # look for the jump back within 3 frames: an impulse (glitch), not real motion
                    for k in range(1, 4):
                        if i + k >= len(d):
                            break
                        if np.abs(d[i + k]) > thr and np.sign(d[i + k]) != np.sign(d[i]):
                            before, after = x[i], x[i + k + 1]
                            if abs(after - before) < 0.25 * min(abs(d[i]), abs(d[i + k])) + (k + 1) * p99:
                                peak = x[i + 1: i + k + 1]
                                zero = bool(np.all(peak == 0.0))
                                if zero and min(abs(before), abs(after)) <= 2 * edge:
                                    continue
                                code = "spikes.zero_dropout" if zero else "spikes.glitch"
                                what = "drops to exactly 0.0" if zero else f"jumps by {d[i]:+.3g}"
                                out.append(Finding("spikes", code, ERROR,
                                                   f"{feat} '{nm[j]}' {what} for {k} frame(s) and returns "
                                                   + (f"({abs(d[i]) / p99:.0f}x its normal p99 step while moving)"
                                                      if p99 > 0.01 * s.range else
                                                      f"({abs(d[i]) / s.range * 100:.0f}% of its range; it is usually still)"),
                                                   episode=ep.index, frames=(int(i + 1), int(i + k)), joint=nm[j],
                                                   value=float(d[i])))
                                reported.update(range(i, i + k + 1))
                                break
                    else:
                        pass
                # sustained step discontinuities (no return): teleports or wrap-arounds
                # torque, velocity and current jump when a move starts or something is touched: that is
                # physics, not a teleport
                zr = zero_runs.get(feat, {}).get(ep.index, [])
                skip = set()
                for _g, a, b, _n in zr:
                    skip.update((a - 1, b))   # the jump onto the placeholder (frame a-1 -> a) and off it (b -> b+1)
                steps = [] if (grip or rate_like) else [i for i in big if i not in reported and i not in skip
                                                         and abs(d[i]) > max(10 * p99, 0.3 * s.range)]
                if feat == "action" and j in free:
                    # a stick or a trigger that is let go falls to exactly 0 at once, and is pushed as fast. A command
                    # that is back where it was within a second was lost
                    steps = [i for i in steps if x[i] != 0 and x[i + 1] != 0 or _lost_for_a_while(x, i, ep.fps)]
                if steps:
                    i = steps[0]
                    wrap = abs(abs(d[i]) - 2 * np.pi) < 0.3 or abs(abs(d[i]) - 360) < 15
                    # Velocity/delta action channels are centred on zero and jump legitimately between commands
                    vel_like = False
                    if feat == "action" and not wrap and s.range > 0:
                        fin = x[np.isfinite(x)]
                        if len(fin) >= 10:
                            q05, med, q95 = np.percentile(fin, [5, 50, 95])
                            vel_like = (
                                abs(float(med)) <= 0.1 * s.range
                                and float(q05) < -0.05 * s.range
                                and float(q95) > 0.05 * s.range
                            )
                    if not vel_like:
                        why = _jump_reason(ep, ctx, feat, j, i, wrap)
                        out.append(Finding("spikes", "spikes.step", WARN,
                                           f"{feat} '{nm[j]}' jumps {d[i]:+.3g} in one frame ({len(steps)}x in episode; {abs(d[i]) / s.range * 100:.0f}% of its range) without returning: {why}",
                                           episode=ep.index, frames=(int(i), int(i + 1)), joint=nm[j], value=float(d[i])))
    return out


def _same_side(q: np.ndarray) -> np.ndarray:
    """Quaternions (T, 4) with the sign that keeps each next to the row before: q and -q are one rotation. Of the two
    signs it takes the one that most rows already have, so one odd row at the start doesn't turn the rest over."""
    turn = np.where(np.sum(q[1:] * q[:-1], axis=1) < 0, -1.0, 1.0)
    way = np.concatenate([[1.0], np.cumprod(turn)])
    return q * (way if way.sum() >= 0 else -way)[:, None]


def _one_sided_quaternions(eps: list, sn: list[str], an: list[str]) -> list:
    """The episodes with the sign changes in each named quaternion taken out, in the reading and in the command. A
    quaternion that changes its sign (check_pose_targets says so) is no command that runs backwards. The two are not
    compared here, because a rotation and its inverse can look alike when only the signs are."""
    groups = [(k, c) for k, names in ((0, sn), (1, an)) for c in {**quaternion_groups(names), **_groups(names, _QUAT, "xyzw")}.values()]
    if not groups:
        return eps
    out = []
    for e in eps:
        S, A = np.array(e.state, dtype=np.float64), np.array(e.action, dtype=np.float64)
        for k, c in groups:
            X = (S, A)[k]
            if max(c) < X.shape[1] and np.isfinite(X[:, c]).all():
                X[:, c] = _same_side(X[:, c])
        out.append(dataclasses.replace(e, signals={**e.signals, "observation.state": S, "action": A}))
    return out


def _turns(eps: list) -> dict[int, tuple[int, ...]]:
    """column -> the six columns of the rotation it belongs to: two directions of length 1 at a right angle, which is how
    many arms write the pose of the hand. Found by the values, and only where the command usually is where the hand is."""
    fits: list[tuple[float, list[int]]] = []
    some = eps[:: max(1, len(eps) // 20)]
    S, A = (np.concatenate([x[:: max(1, len(x) // 200)] for x in xs]) for xs in ([e.state for e in some], [e.action for e in some]))
    ok = np.isfinite(S).all(axis=1) & np.isfinite(A).all(axis=1)
    S, A = S[ok], A[ok]
    for k in range(S.shape[1] - 5 if len(S) else 0):
        for u, v in (((k, k + 1, k + 2), (k + 3, k + 4, k + 5)), ((k, k + 2, k + 4), (k + 1, k + 3, k + 5))):
            U, V, six = S[:, list(u)], S[:, list(v)], [*u, *v]
            off = float(max(np.abs((U * U).sum(axis=1) - 1).max(), np.abs((V * V).sum(axis=1) - 1).max(), np.abs((U * V).sum(axis=1)).max()))
            if off < 0.02 and np.median(np.linalg.norm(A[:, six] - S[:, six], axis=1)) < 0.1:
                fits.append((off, six))
    out: dict[int, tuple[int, ...]] = {}
    for _, six in sorted(fits):         # beside a level hand, a height near 0 and five of the six numbers fit nearly as well
        if not out.keys() & set(six):
            out.update(dict.fromkeys(six, tuple(six)))
    return out


def _only_behind(e, j: int, six: tuple[int, ...], a0: int, a1: int, delay: int) -> bool:
    """A hand that turns slower than its command is still on the way while the command turns back, so the two run against each
    other for a moment. A sign that is wrong gives itself away: with the sign put right, the command lies on the reading."""
    A, S = e.action[a0:a1 - delay if a1 == e.length else a1, list(six)], e.state[a0 + delay:a1 + delay, list(six)]
    if np.nanmax(np.abs((A[:, :3] * A[:, 3:]).sum(axis=1)), initial=0) > 0.02:
        return False        # one wrong sign in it, and the command is no rotation any more
    c = six.index(j)
    # only where this number is away from where it mostly is: a hand that is level nearly all the time shows its sign when it tilts
    out = np.maximum(*(np.abs(x[:, c] - np.nanmedian(x[:, c])) for x in (A, S)))
    far = out >= 0.5 * np.nanmax(out)
    A, S = A[far], S[far]
    # an angle with the wrong sign, or a mirrored frame, turns several of the six at once, and the command is a rotation still
    wrong = (np.array(m) for m in itertools.product((1, -1), repeat=6) if m[c] < 0)

    def apart(signs) -> float:
        return float(np.nanmedian(np.linalg.norm(A * signs - S, axis=1)))

    return min(map(apart, wrong)) > apart(1) / 4


def check_sign(ds: Dataset, ctx: Context) -> list[Finding]:
    out = []
    eps = [e for e in ds.episodes if e.state is not None and e.action is not None
           and e.state.shape[1] == e.action.shape[1] and e.length > 10]
    if not eps:
        return out
    D = eps[0].state.shape[1]
    sn = eps[0].names["observation.state"]
    if not paired_spaces(sn, eps[0].names["action"]):
        return out
    eps = _one_sided_quaternions(eps, sn, eps[0].names["action"])
    steps = action_is_delta(ds)     # a speed or a step is not a place, so "command minus reading" means nothing
    sc = ctx.scales.get("observation.state", [])
    corr = np.full((len(eps), D), np.nan)
    offs = np.full((len(eps), D), np.nan)
    wins: list[list[list[tuple[int, int, float]]]] = [[[] for _ in range(D)] for _ in eps]
    turns = {} if steps else _turns(eps)
    delays: dict[int, float] = {}
    for r, e in enumerate(eps):
        for j in range(D):
            a, s = e.action[:, j], e.state[:, j]
            if j < len(sc) and np.nanstd(s) > 0.05 * sc[j].range and np.nanstd(a) > 0.05 * sc[j].range:
                corr[r, j] = _corr(a, s)
            offs[r, j] = np.nanmedian(a - s)
    for j in range(min(D, len(sc))):
        vel = [(_velocity(e.action[:, j]), _velocity(e.state[:, j])) for e in eps]
        delay_s = delays[j] = _follow_delay(vel, [e.fps or ctx.fps or 30.0 for e in eps])
        for r, e in enumerate(eps):
            fps = e.fps or ctx.fps or 30.0
            wins[r][j] = _window_corr(e.action[:, j], e.state[:, j], fps, sc[j].range,
                                      int(round(delay_s * fps)), vel=vel[r])
    for j in range(D):
        col = corr[:, j]
        ok = np.isfinite(col)
        label = "gripper" if is_gripper(sn[j]) else "joint"
        # every 2 s stretch where both the command and the measured position move: on a joint that
        # tracks its command, their changes correlate strongly (0.09 at worst over 110 clean SO-100,
        # SO-101 and ALOHA episodes, every joint, Dec 19; a flipped stretch reads about -0.96).
        # A stretch at -0.5 or below is a command that runs backwards there.
        allw = [c for r in range(len(eps)) for _, _, c in wins[r][j]]
        wmed = float(np.median(allw)) if len(allw) >= 6 else float("nan")
        # share of stretches that agree: robust to a dataset where some episodes are partly flipped
        wagree = float(np.mean(np.asarray(allw) > 0.5)) if len(allw) >= 6 else 0.0
        if ok.sum() >= 3 and float(np.median(col[ok])) < -0.5 and not (wmed > 0.5):
            med = float(np.median(col[ok]))
            out.append(Finding("sign", "sign.dataset_inverted", WARN,
                               f"{label} '{sn[j]}': command and measured position move in opposite directions in most episodes (median r={med:.2f}): check the sign convention",
                               joint=sn[j], value=med))
            continue
        pos = int((col[ok] > 0.5).sum())
        neg = int((col[ok] < -0.5).sum())
        # a joint follows its command if most 2 s stretches agree, or most episodes do, or the episodes
        # split into two clear groups (a whole session recorded with the command flipped) where at least
        # as many agree: a command running against the measured position is the wrong one
        split = pos >= 3 and neg >= 3 and pos + neg >= 0.8 * ok.sum()
        if split and pos <= neg:
            # as many episodes (or more) run one way as the other: which group is right is a question
            # for whoever recorded it, not something to hold back half the data for
            out.append(Finding("sign", "sign.dataset_inverted", WARN,
                               f"{label} '{sn[j]}': command and measured position move together in {pos} episodes and "
                               f"in opposite directions in {neg} (of {int(ok.sum())}): part of the data was recorded "
                               f"with the command flipped. Check which convention is right",
                               joint=sn[j], value=float(neg)))
            continue
        tracks = (wagree >= SIGN_TRACKS or (ok.sum() >= 3 and float(np.median(col[ok])) > 0.5)
                  or (split and pos > neg))
        if tracks:
            for r in range(len(eps)):
                e = eps[r]
                fps = e.fps or ctx.fps or 30.0
                mine, whole = wins[r][j], bool(ok[r] and col[r] < -0.5)
                if j in turns:
                    late = int(round(delays.get(j, 0.0) * fps))
                    mine = [w for w in mine if w[2] > -0.5 or not _only_behind(e, j, turns[j], w[0], w[1], late)]
                    whole = whole and not _only_behind(e, j, turns[j], 0, e.length, late)
                bad = [(a0, a1) for a0, a1, c in mine if c <= -0.5]
                if whole and pos < neg:
                    continue   # most episodes run the other way: the convention question is a dataset one
                # one clearly reversed stretch is enough at 20 fps and up; below that a 2 s stretch
                # holds few frames, so ask for two
                strong = fps >= 20 and any(c <= -0.7 for _, _, c in mine)
                if not whole and (not (len(bad) >= 2 or strong) or wagree < SIGN_TRACKS):
                    continue
                if whole:
                    msg = (f"{label} '{sn[j]}' sign is inverted in this episode: command vs measured r={col[r]:.2f} "
                           f"(r above 0.5 in {pos} of {int(ok.sum())} episodes)")
                    val = float(col[r])
                else:
                    runs = _merge_runs(bad)
                    a0, a1 = max(runs, key=lambda x: x[1] - x[0])
                    worst = min(c for _, _, c in mine)
                    more = f" and {len(runs) - 1} more stretch{'es' if len(runs) > 2 else ''}" if len(runs) > 1 else ""
                    msg = (f"{label} '{sn[j]}' command runs opposite to the measured position from {a0 / fps:.1f} s to "
                           f"{a1 / fps:.1f} s{more} (r={worst:.2f}; this joint follows its command in "
                           f"{wagree:.0%} of the dataset's stretches): the sign is inverted for part of the episode")
                    val = float(worst)
                out.append(Finding("sign", "sign.inverted", ERROR, msg, episode=e.index, joint=sn[j], value=val))
        # leader-follower calibration drift (skip grippers: load offsets are normal there)
        if is_gripper(sn[j]) or j >= len(sc) or steps:
            continue
        o = offs[:, j]
        okk = np.isfinite(o)
        if okk.sum() < 5:
            continue
        mo = float(np.median(o[okk]))
        mad = float(np.median(np.abs(o[okk] - mo))) * 1.4826
        lim = max(6 * mad, 0.10 * sc[j].range)
        for r in np.nonzero(okk & (np.abs(o - mo) > lim))[0]:
            out.append(Finding("sign", "sign.calibration_offset", WARN,
                               f"'{sn[j]}' command-minus-measured offset is {o[r]:+.3g} here vs {mo:+.3g} typical "
                               f"({abs(o[r] - mo) / sc[j].range * 100:.0f}% of range): leader/follower calibration shifted",
                               episode=eps[r].index, joint=sn[j], value=float(o[r] - mo)))
    return out


SIGN_TRACKS = 0.6   # share of 2 s stretches with r > 0.5 at which a joint counts as following its command


def _velocity(x: np.ndarray) -> np.ndarray:
    """Frame-to-frame change, lightly smoothed. Missing frames are filled from their neighbours
    first, so a NaN does not read as a jump to 0 and back."""
    x = np.asarray(x, dtype=np.float64)
    ok = np.isfinite(x)
    if not ok.any():
        return np.zeros(len(x))
    if not ok.all():
        idx = np.arange(len(x))
        x = np.interp(idx, idx[ok], x[ok])
    return np.convolve(np.diff(x, prepend=x[0]), np.ones(3) / 3, mode="same")


def _merge_runs(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for a0, a1 in sorted(spans):
        if out and a0 <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], a1))
        else:
            out.append((a0, a1))
    return out


def _follow_delay(pairs: list[tuple[np.ndarray, np.ndarray]], fps: list[float]) -> float:
    """Seconds by which a joint's measured changes follow its command's: per episode the delay of
    the strongest correlation (either sign, so a flipped episode votes like the rest) from 0 to
    0.25 s, then the median over episodes."""
    votes = []
    for (da, ds_), f in zip(pairs, fps, strict=False):
        k, c = _lag_frames(da, ds_, max(1, int(round(0.25 * f))), signed=False)
        if k >= 0 and c > 0.3:
            votes.append(k / f)
    return float(np.median(votes)) if votes else 0.0


def _window_corr(a: np.ndarray, s: np.ndarray, fps: float, rng: float, delay: int = 0,
                 w_s: float = 2.0, vel: tuple[np.ndarray, np.ndarray] | None = None) -> list[tuple[int, int, float]]:
    """Command-vs-measured agreement over 2 s stretches (half overlapping) where both move by more
    than 5% of the joint's range: the correlation of their frame-to-frame changes (lightly smoothed),
    with the measured side DELAY frames later. Changes, not positions, so a gripper held open by an
    object while the command squeezes on (a still measured value, a still command) adds nothing,
    where positions would read the clamp as the two moving apart. Returns (first row, end row, r)."""
    fps = fps or 30.0
    n = len(a)
    w = max(int(w_s * fps), 20)
    out: list[tuple[int, int, float]] = []
    if n < w + delay:
        return out
    da, ds_ = vel if vel is not None else (_velocity(a), _velocity(s))
    for st in range(0, n - w - delay + 1, w // 2):
        if not (np.nanstd(a[st:st + w]) > 0.05 * rng and np.nanstd(s[st:st + w]) > 0.05 * rng):
            continue
        u, v = da[st:st + w], ds_[st + delay:st + delay + w]
        if u.std() < 1e-12 or v.std() < 1e-12:
            continue
        c = float(np.corrcoef(u, v)[0, 1])
        if np.isfinite(c):
            out.append((st, st + w, c))
    return out


def _lag_frames(a: np.ndarray, s: np.ndarray, lmax: int, signed: bool = True) -> tuple[int, float]:
    """Delay (frames) by which measured position S follows command A, from the best correlation over
    -lmax..lmax. Positive = the measured joint moves after the command (the normal servo delay).
    signed=False takes the strongest correlation of either sign (and returns its absolute value)."""
    ok = np.isfinite(a) & np.isfinite(s)
    a, s = a[ok] - np.mean(a[ok]), s[ok] - np.mean(s[ok])
    n = len(a)
    best, bk = -2.0, 0
    for k in range(-lmax, lmax + 1):
        x, y = (a[: n - k], s[k:]) if k >= 0 else (a[-k:], s[: n + k])
        if len(x) < 10:
            continue
        sx, sy = x.std(), y.std()
        if sx < 1e-12 or sy < 1e-12:
            continue
        c = float(((x - x.mean()) * (y - y.mean())).mean() / (sx * sy))
        if not signed:
            c = abs(c)
        if c > best:
            best, bk = c, k
    return bk, best


def check_command_lag(ds: Dataset, ctx: Context, lag_s: float = 0.15, min_frames: int = 3) -> list[Finding]:
    """Commands recorded late or early in some episodes: the delay between a joint's command and its
    measured motion differs from the rest of the dataset (a leader-arm stream that lagged, a
    timestamp offset). A policy trained on it learns to act late."""
    out: list[Finding] = []
    eps = [e for e in ds.episodes if e.state is not None and e.action is not None
           and e.state.shape[1] == e.action.shape[1] and e.length > 20]
    if len(eps) < 5:
        return out
    sn = eps[0].names["observation.state"]
    if not paired_spaces(sn, eps[0].names["action"]):
        return out
    sc = ctx.scales.get("observation.state", [])
    lags: dict[int, float] = {}     # episode -> seconds from a command to its motion
    for e in eps:
        lmax = max(min_frames * 3, int(round(0.6 * e.fps)))
        ks = []
        for j in range(min(e.state.shape[1], len(sc))):
            if is_gripper(sn[j]) or is_rate(str(sn[j])):
                continue
            a, x = e.action[:, j], e.state[:, j]
            if np.nanstd(x) < 0.05 * sc[j].range or np.nanstd(a) < 0.05 * sc[j].range:
                continue
            k, c = _lag_frames(a, x, lmax)
            if c >= 0.8 and abs(k) < lmax:
                ks.append(k)
        if len(ks) >= 2:
            lags[e.index] = float(np.median(ks)) / e.fps
    if len(lags) < 5:
        return out
    med = float(np.median(list(lags.values())))
    rate = {e.index: e.fps for e in eps}
    for ei, lag in lags.items():
        dev = lag - med
        if abs(dev) >= max(min_frames / rate[ei], lag_s) - 1e-9:
            out.append(Finding("sign", "sign.command_lag", ERROR,
                               f"commands are {abs(dev) * 1000:.0f} ms {'late' if dev < 0 else 'early'} in this episode: the arm "
                               f"follows its command after {lag * 1000:.0f} ms here vs {med * 1000:.0f} ms "
                               f"typical. A policy trained on it learns to act {'late' if dev < 0 else 'early'}. "
                               f"Shift the action column by {abs(int(round(dev * rate[ei])))} frames, or drop the episode",
                               episode=ei, value=float(dev)))
    return out
