"""Check 1 (schema, key swaps) and check 2 (NaN/Inf, frozen encoders)."""

from __future__ import annotations

import dataclasses
import re

import numpy as np

from ..context import Context, base_columns, is_gripper, is_rate
from ..schema import ERROR, INFO, WARN, Dataset, Episode, Finding
from ._util import (
    GUESS,
    _corr,
    _ranges,
    _runs,
    _strip,
    action_is_delta,
    discrete_channel,
    joint_of,
    marked_missing,
    model_input,
    named_person,
    orientation_channels,
    paired_spaces,
    quaternion_groups,
    row_clock,
    same_joints,
    side_of,
)
from .gripper import gripper_joints
from .kinematics import ArmStop, froze_then_jumped


def filled_clock(t: np.ndarray, fps: float) -> np.ndarray:
    """The clock with every NaN or infinite timestamp replaced by one that fits between its neighbours."""
    ok = np.nonzero(np.isfinite(t))[0]
    i = np.arange(len(t))
    if not len(ok):
        return i / fps
    a, b = ok[0], ok[-1]
    out = np.interp(i, ok, t[ok])
    out[:a] = t[a] - (a - i[:a]) / fps
    out[b + 1:] = t[b] + (i[b + 1:] - b) / fps
    return out


def with_filled_clocks(ds: Dataset) -> Dataset:
    """The dataset with NaN and infinite timestamps filled in, so that one of them (check_schema reports it) does
    not stop the checks and plots that use times."""
    if all(np.isfinite(e.t).all() for e in ds.episodes):
        return ds
    eps = []
    for e in ds.episodes:
        if not np.isfinite(e.t).all():
            t = filled_clock(e.t, e.fps)
            vids = []
            for v in e.videos:
                if v.timestamps is not None and len(v.timestamps) == len(t):
                    v = dataclasses.replace(v, timestamps=t)
                if v.frames and not all(np.isfinite(ts) for ts, _ in v.frames):
                    clock = t if len(v.frames) == len(t) else filled_clock(np.array([ts for ts, _ in v.frames]), e.fps)
                    v = dataclasses.replace(v, frames=[(float(ts), b) for ts, (_, b) in zip(clock, v.frames, strict=True)])
                vids.append(v)
            e = dataclasses.replace(e, t=t, videos=vids)
        eps.append(e)
    return dataclasses.replace(ds, episodes=eps)


def check_schema(ds: Dataset, ctx: Context) -> list[Finding]:
    out: list[Finding] = []
    for ep in ds.episodes:
        n = ep.length
        if n == 0:
            out.append(Finding("schema", "schema.empty_episode", ERROR, "episode has no frames", episode=ep.index))
            continue
        if ep.expected_length is not None and ep.expected_length != n:
            out.append(Finding("schema", "schema.length_mismatch", ERROR,
                               f"metadata says {ep.expected_length} frames, data has {n}",
                               episode=ep.index, value=float(n - ep.expected_length)))
        if ep.frame_index is not None and ds.fmt == "lerobot":
            fi = ep.frame_index
            if fi[0] != 0 or np.any(np.diff(fi) != 1):
                bad = int(np.sum(np.diff(fi) != 1))
                out.append(Finding("schema", "schema.frame_index", ERROR,
                                   f"frame_index is not 0,1,2,... ({bad} breaks, starts at {int(fi[0])})",
                                   episode=ep.index))
        t, clock = ep.t, np.isfinite(ep.t)
        bad = np.nonzero(~clock)[0]
        if len(bad):
            a, b = _runs(~clock)[0]
            out.append(Finding("schema", "schema.timestamp_invalid", ERROR,
                               f"{len(bad)} of {n} timestamps are NaN or infinite (first at frame {bad[0]}): code that "
                               f"matches pictures or commands to readings by time fails here",
                               episode=ep.index, frames=(int(a), int(b)), value=float(len(bad))))
            t = filled_clock(t, ep.fps)
        if n > 1:
            dt = np.diff(t)
            if np.any(dt <= 0):
                k = int(np.argmax(dt <= 0))
                out.append(Finding("schema", "schema.timestamp_order", ERROR,
                                   f"timestamps go backwards or repeat ({int(np.sum(dt <= 0))} times, first at frame {k + 1})",
                                   episode=ep.index, frames=(k, k + 1)))
            period = 1.0 / ep.fps
            # between readings whose time is known, so a broken timestamp doesn't split one gap into two small ones
            known = np.nonzero(clock)[0] if clock.any() else np.arange(n)
            step, rows = np.diff(t[known]), np.diff(known)
            gaps = np.nonzero(step - (rows - 1) * period > 2.0 * period)[0]
            if len(gaps):
                lost = int(np.sum(np.round(step[gaps] / period) - rows[gaps]))
                first = int(known[gaps[0]])
                # a fast stream that is late by a few hundredths of a second here and there still shows every move
                small = period < 1 / 50 and float((step - (rows - 1) * period).max()) < 0.05 and lost < 0.03 * n
                out.append(Finding("schema", "schema.timestamp_gap", WARN if lost < 5 or small else ERROR,
                                   f"{len(gaps)} gaps in the joint stream (~{lost} samples missing; largest {step.max() * 1000:.0f} ms)",
                                   episode=ep.index, frames=(first, first + int(rows[gaps[0]])), value=float(lost)))
            if ds.fmt == "lerobot":
                drift = np.abs(t - (t[0] + np.arange(n) / ds.fps))
                if drift.max() > 1.5 / ds.fps:
                    k = int(np.argmax(drift > 1.5 / ds.fps))
                    out.append(Finding("schema", "schema.timestamp_drift", WARN,
                                       f"timestamps drift from frame_index/fps by up to {drift.max() * 1000:.0f} ms (first > 1.5 frames at frame {k})",
                                       episode=ep.index, frames=(k, k), value=float(drift.max() * 1000)))
    out.extend(_mixed_fps(ds))
    out.extend(_key_swaps(ds))
    out.extend(_named_quaternions(ds))
    return out


def _mixed_fps(ds: Dataset) -> list[Finding]:
    """Episodes recorded at clearly different rates. Rates measured from timestamps differ by a percent or two."""
    if ds.fmt == "webdataset":      # every phone has its own rate, and nothing is lined up row by row
        return []
    groups: list[list[float]] = []
    for fps in sorted(e.fps for e in ds.episodes):
        if groups and fps <= 1.1 * groups[-1][0]:
            groups[-1].append(fps)
        else:
            groups.append([fps])
    if len(groups) < 2:
        return []
    said = ", ".join(f"{len(g)} at {np.median(g):.3g}" for g in sorted(groups, key=len, reverse=True)[:4])
    return [Finding("schema", "schema.mixed_fps", WARN,
                    f"episodes were recorded at different frame rates ({said} fps). A policy that predicts a fixed number "
                    f"of steps then sees the same move at different speeds: bring them to one rate before training",
                    value=float(len(groups)))]


_QUAT_PART = re.compile(r"(?:^|[^a-z])(?:q|quat|quaternion|orient|orientation|rot|r)[_.]?([xyzw])$")


def _named_quaternions(ds: Dataset) -> list[Finding]:
    """Four channels named as a quaternion (qx..qw, rx..rw, quat_x..quat_w) must have unit length.
    If they don't, the names in info.json describe another layout than the data holds (for example
    axis-angle plus extra gripper channels), and any code that trusts the names is wrong."""
    out = []
    eps = [e for e in ds.episodes if e.length]
    if not eps:
        return out
    for key in sorted({k for e in eps for k in e.signals}):
        names = next((e.names.get(key) for e in eps if e.names.get(key)), None)
        mats = [e.signals[key] for e in eps if key in e.signals and e.signals[key].ndim == 2]
        if not names or not mats:
            continue
        X = np.concatenate(mats)
        parts = [(_QUAT_PART.search(str(n).lower()) or [None, None])[1] for n in names]
        wxyz = quaternion_groups([str(n) for n in names[: X.shape[1]]]).values()
        for cols in wxyz:
            nrm = np.linalg.norm(X[:, cols], axis=1)
            nrm = nrm[np.isfinite(nrm) & (nrm > 0)]         # all zeros: a hand that this robot doesn't use
            if len(nrm) and np.median(np.abs(nrm - 1)) > 0.05:
                out.append(Finding("schema", "schema.not_quaternion", WARN,
                                   f"{key} channels {', '.join(str(names[c]) for c in sorted(cols))} are named as a quaternion, but "
                                   f"their length is {np.median(nrm):.3g} (a quaternion's is 1): the data holds another layout "
                                   f"than info.json says", value=float(np.median(nrm))))
        end = 0
        for j in range(min(len(parts), X.shape[1]) - 3):
            if j < end or set(parts[j:j + 4]) != {"x", "y", "z", "w"}:
                continue
            if any(set(range(j, j + 4)) & set(q) for q in wxyz):
                continue        # 'r_w' belongs to 'r_wx', 'r_wy', 'r_wz': 'r_x' to 'r_z' are the place of the right hand
            end = j + 4        # the next one starts after this one, not inside it
            nrm = np.linalg.norm(X[:, j:j + 4], axis=1)
            nrm = nrm[np.isfinite(nrm)]
            if len(nrm) and np.median(np.abs(nrm - 1)) > 0.05:
                out.append(Finding("schema", "schema.not_quaternion", WARN,
                                   f"{key} channels {', '.join(map(str, names[j:j + 4]))} are named as a quaternion, but "
                                   f"their length is {np.median(nrm):.3g} (a quaternion's is 1): the data holds another "
                                   f"layout (axis-angle, Euler angles or extra channels) than info.json says",
                                   value=float(np.median(nrm))))
    return out


def _key_swaps(ds: Dataset) -> list[Finding]:
    """Does action[j] track state[j]? If it tracks state[k] instead, names/IDs are swapped."""
    out: list[Finding] = []
    eps = [e for e in ds.episodes if e.state is not None and e.action is not None
           and e.state.shape[1] == e.action.shape[1] and e.length > 10]
    if not eps:
        return out
    sn, an = eps[0].names["observation.state"], eps[0].names["action"]
    if not paired_spaces(sn, an):
        out.append(Finding("schema", "schema.name_order", INFO,
                           f"action names {an} and observation.state names {sn} describe different things "
                           f"(e.g. end-effector deltas vs joint positions): checks that pair action[j] with "
                           f"state[j] are skipped"))
        return out
    if [_strip(x) for x in sn] != [_strip(x) for x in an] and not same_joints(sn, an):
        out.append(Finding("schema", "schema.name_order", WARN,
                           f"action names {an} do not match observation.state names {sn} in order"))
    D = eps[0].state.shape[1]
    if action_is_delta(ds):
        # a velocity command should be compared with how fast each joint moves, not where it is
        eps = [dataclasses.replace(e, signals={**e.signals, "observation.state": np.diff(e.state, axis=0),
                                               "action": e.action[:-1]}) for e in eps]

    def best_match(A, S):
        C = np.array([[_corr(A[:, j], S[:, k]) for k in range(D)] for j in range(D)])
        return C

    def track_err(a, s):
        """How closely state follows the command: std of (command - state) after the best
        small delay (0-6 frames), relative to the state's range. Small = this state follows."""
        rng = np.nanpercentile(s, 99) - np.nanpercentile(s, 1)
        if not np.isfinite(rng) or rng <= 1e-9:
            return np.inf
        best = np.inf
        for lag in range(0, 7):
            d = a[: len(a) - lag] - s[lag:]
            if np.isfinite(d).sum() > 5:
                best = min(best, float(np.nanstd(d)) / rng)
        return best

    # dataset-wide mapping from pooled data
    A = np.concatenate([e.action for e in eps])
    S = np.concatenate([e.state for e in eps])
    C = best_match(A, S)
    ds_map = {}
    for j in range(D):
        row = np.nan_to_num(C[j], nan=-2)
        k = int(np.argmax(row))
        # take another channel as the dataset's mapping only when it clearly wins; joints that
        # move together (two grippers closing at once) otherwise steal the match from the right one
        ds_map[j] = j
        if k != j and row[k] > 0.8 and (np.isnan(C[j, j]) or C[j, j] < row[k] - 0.3):
            ds_map[j] = k
            out.append(Finding("schema", "schema.key_swap", WARN,
                               f"across the dataset, action '{an[j]}' tracks state '{sn[k]}' (r={row[k]:.2f}) "
                               f"rather than state '{sn[j]}' (r={C[j, j]:.2f}): names or motor IDs may be swapped",
                               joint=an[j], value=float(row[k])))
    inv = {v: j for j, v in ds_map.items()}
    for e in eps:
        Ce = best_match(e.action, e.state)
        orient = orientation_channels(e.state, sn) | orientation_channels(e.action, an)
        for j in range(D):
            row = np.nan_to_num(Ce[j], nan=-2)
            k = int(np.argmax(row))
            expected = ds_map[j]
            other = Ce[j, expected]
            if k == expected or row[k] <= 0.8 or j in orient or k in orient or expected in orient:
                continue
            # the two states move together here (finger synergies, coupled joints): which one the
            # command follows cannot be told apart
            if abs(_corr(e.state[:, k], e.state[:, expected])) > 0.9:
                continue
            # a real swap is two-way: the command that normally drives state k now drives this one
            j2 = inv.get(k)
            if j2 is None or j2 == j or not (np.nan_to_num(Ce[j2, expected], nan=-2) > np.nan_to_num(Ce[j2, k], nan=-2)):
                continue
            if expected < e.action.shape[1] and abs(_corr(e.action[:, j], e.action[:, k])) > 0.95:
                # both commands move together (an operator squeezing both grippers at once): when one
                # follower stalls, its command matches the other follower better. Not a swap.
                continue
            if any(_updates(e.state[:, c]) <= 0.02 and not discrete_channel(S[:, c]) for c in (k, expected)):
                # a reading that stands still but for a few steps goes along with anything, but not closely
                across = max(track_err(e.action[:, j], e.state[:, k]), track_err(e.action[:, j2], e.state[:, expected]))
                own = min(track_err(e.action[:, j], e.state[:, expected]), track_err(e.action[:, j2], e.state[:, k]))
                steps = min(np.count_nonzero(np.diff(e.state[:, c])) for c in (k, expected))
                if across > 0.05 and (steps < 3 or across > 0.25 * own):
                    continue
            clear = np.isnan(other) or other < row[k] - 0.3
            if not clear:
                # correlated joints (e.g. shoulder and elbow moving together): decide by which
                # state actually follows this command closely
                clear = track_err(e.action[:, j], e.state[:, k]) < 0.5 * track_err(e.action[:, j], e.state[:, expected])
            if clear:
                out.append(Finding("schema", "schema.key_swap", ERROR,
                                   f"action '{an[j]}' tracks state '{sn[k]}' (r={row[k]:.2f}) in this episode, "
                                   f"but tracks '{sn[expected]}' in the rest of the dataset: swapped channels",
                                   episode=e.index, joint=an[j], value=float(row[k])))
    return out


def check_nan_inf(ds: Dataset, ctx: Context) -> list[Finding]:
    out = []
    # a channel that is +-Inf in every frame of every episode is a bound ("no limit"), not a reading
    limits: dict[str, np.ndarray] = {}
    for ep in ds.episodes:
        for feat, x in ep.signals.items():
            limits[feat] = np.isinf(x).all(axis=0) & limits.get(feat, True)
    # a label or log column that no model reads, without one value in the whole dataset
    empty = {f for f in limits if not model_input(ds, f)
             and all(np.isnan(e.signals[f]).all() for e in ds.episodes if f in e.signals)}
    if empty:
        out.append(Finding("integrity", "integrity.nan_inf", WARN,
                           f"{', '.join(sorted(empty))}: NaN in every frame of every episode, so nothing was recorded there. "
                           "Fill the column or drop it", value=float(len(empty))))
    common = {}     # feature that no model reads -> what every episode has in it
    whole = {}      # feature that a model reads -> channels that never hold a number
    for f in limits:
        mats = [e.signals[f] for e in ds.episodes if f in e.signals and len(e.signals[f])]
        if f in empty or len(mats) < 3:
            continue
        if model_input(ds, f):
            never = np.all([np.isnan(x).all(axis=0) for x in mats], axis=0)
            if never.any():
                whole[f] = never
            continue
        # a score that starts late in every episode: how it is made, not a fault of one
        for word, wrong in (("NaN", np.isnan), ("Inf", np.isinf)):
            often = np.all([(wrong(x) & ~limits[f]).any(axis=0) for x in mats], axis=0)
            if often.any():
                usual = float(np.median([(wrong(x) & often).sum() for x in mats]))
                common.setdefault(f, []).append((wrong, often, 10 + 5 * usual))     # far more than that is a fault of its own
                hit = sum(int(wrong(x[:, often]).any(axis=1).sum()) for x in mats)
                names = next(e.names[f] for e in ds.episodes if f in e.signals)
                out.append(Finding("integrity", "integrity.nan_inf", WARN,
                                   f"{f}: {word} in every episode ({', '.join(str(names[c]) for c in np.nonzero(often)[0][:4])}; {hit} of "
                                   f"{sum(map(len, mats))} frames). No picture or joint policy is fed this column, so no episode is marked for it. "
                                   f"Skip those frames if your own code reads it", joint=str(names[int(np.argmax(often))]), value=float(hit)))
    # nobody can train on a robot's state or command that holds no number. Any other table can be left out, and that is
    # one decision for the whole dataset, not a fault of each episode
    needed = {f for f in whole if f == "observation.state" or f.startswith("action")}
    if whole:
        called = {f: next(e.names[f] for e in ds.episodes if f in e.signals) for f in whole}
        out.append(Finding("integrity", "integrity.nan_inf", WARN,
                           "; ".join(f"{f}: {int(n.sum())} of {len(n)} channels ({', '.join(str(called[f][c]) for c in np.nonzero(n)[0][:4])}"
                                     f"{', ...' if n.sum() > 4 else ''})" for f, n in sorted(whole.items()))
                           + ": NaN in every frame of every episode. A trainer that reads them gets NaN as its loss"
                           + (", so every episode is held. Drop these channels, or fill them and mark them as missing" if needed else
                              ". No episode is held for it, because it is the same in all of them. Before you train, drop these "
                              "channels or leave the column out"),
                           value=float(sum(int(n.sum()) for n in whole.values()))))
    for ep in ds.episodes:
        same = [f for f in needed if f in ep.signals and len(ep.signals[f])]
        if same:
            out.append(Finding("integrity", "integrity.nan_inf", ERROR,
                               f"NaN in every frame in the same channels as in all other episodes ({', '.join(sorted(same))})",
                               episode=ep.index, frames=(0, ep.length - 1), joint=sorted(same)[0], value=float(len(same))))
        for feat, x in ep.signals.items():
            if feat in empty:
                continue
            bad = ~np.isfinite(x) & ~limits[feat]
            if feat in whole:
                bad &= ~whole[feat]
            for wrong, often, most in common.get(feat, []):
                if (wrong(x) & often).sum() <= most:
                    bad &= ~(wrong(x) & often)
            if bad.any():
                rows = np.nonzero(bad.any(axis=1))[0]
                cols = np.nonzero(bad.any(axis=0))[0]
                names = [ep.names[feat][c] for c in cols[:4]]
                kinds = []
                if np.isnan(x[bad]).any():
                    kinds.append("NaN")
                if np.isinf(x[bad]).any():
                    kinds.append("Inf")
                out.append(Finding("integrity", "integrity.nan_inf", ERROR if model_input(ds, feat) else WARN,
                                   f"{'/'.join(kinds)} in {feat} ({int(bad.sum())} values over {len(rows)} frames; joints {', '.join(names)})",
                                   episode=ep.index, frames=(int(rows[0]), int(rows[-1])), joint=names[0],
                                   value=float(bad.sum())))
    feats = sorted(f for f, cols in limits.items() if cols.any())
    if feats:
        first = {f: next(e.names[f] for e in ds.episodes if f in e.signals) for f in feats}
        names = sorted({first[f][c] for f in feats for c in np.nonzero(limits[f])[0]})
        out.append(Finding("integrity", "integrity.constant_inf", WARN,
                           f"{len(names)} channels of {', '.join(feats)} are +-Inf in every frame "
                           f"({', '.join(names[:4])}{', ...' if len(names) > 4 else ''}): a bound or 'no limit' setting "
                           f"stored next to the readings. Drop these channels before computing normalization stats, "
                           f"or mean/std become Inf/NaN", value=float(len(names))))
    return out


def _stops_on_things(ds: Dataset, j: int, span: float) -> float | None:
    """Where joint J stops when it closes on something: a gripper that nobody named one. In 3 episodes or more it stands
    still at that same place while its command pushes on, always to one side, and it goes on gently when the command comes
    back. The reading of a dead sensor stands still anywhere, and jumps when it returns."""
    stops, others = {}, 0
    for ep in ds.episodes:
        S, A = ep.state, ep.action
        if S is None or A is None or S.shape != A.shape:
            continue
        x, cmd = S[:, j], A[:, j]
        for a, b in _runs(np.concatenate([[False], np.diff(x) == 0])):
            a = max(a - 1, 0)
            push = (cmd[a: b + 1] - x[a]) / span
            if b - a + 1 < max(5, round(ep.fps / 2)) or not np.isfinite(push).all() or np.abs(push).max() <= 0.05:
                continue
            up, down = max(push.max(), 0.0), max(-push.min(), 0.0)
            gentle = b + 1 >= len(x) or abs(x[b + 1] - x[a]) <= 0.03 * span
            if gentle and min(up, down) <= 0.1 and min(up, down) <= max(up, down) / 2:
                stops[ep.index] = (float(x[a]), up > down)
            else:
                others += 1
    if len(stops) < 3 or others > len(stops) / 5 or len({side for _, side in stops.values()}) > 1:
        return None
    at = np.array([p for p, _ in stops.values()])
    return float(np.median(at)) if np.ptp(at) <= 0.1 * span else None


def _comes_to_zero(x: np.ndarray, near: float) -> bool:
    """X holds an exact 0 whose neighbour is a reading within NEAR of it."""
    small = (x != 0) & (np.abs(x) <= near)
    return bool(((x[1:] == 0) & small[:-1] | (x[:-1] == 0) & small[1:]).any())


def _beside_zero(x: np.ndarray, gone: np.ndarray) -> np.ndarray:
    """The readings right before and after each stretch of exact zeros. GONE: rows the dataset marks as missing."""
    z, real = (x == 0) & ~gone, (x != 0) & ~gone & np.isfinite(x)
    return np.concatenate([x[:-1][z[1:] & real[:-1]], x[1:][z[:-1] & real[1:]]])


def _zero_band(far: np.ndarray, rng: float, least: float) -> float:
    """Some drivers report every small reading as 0. Then a joint gets to 0, and leaves it, by way of small readings, in one
    episode after the other: how far from 0 such a reading may be, 0.0 where this isn't seen. FAR: the largest one beside a 0
    in every other episode, for a lost reading must not speak for itself. LEAST: the smallest reading that is not 0. Where
    the driver reports smaller ones than those beside the zeros, it doesn't turn them into 0."""
    # one lost packet in another episode must not make the band wider
    good = far <= min(0.1 * rng, 2 * float(np.median(far))) if len(far) else far
    return min(1.25 * float(far[good].max()), 3 * least) if np.sum(good) >= 3 and np.mean(good) >= 0.66 else 0.0


def _glides(x: np.ndarray, a: int, b: int) -> bool:
    """Was the joint on its way to 0 before frame A, or does it move off after B? One more step like the last one, or two,
    leads to 0. A reading that is lost while the joint stands still is not on its way."""
    ways = [(x[p], x[q]) for p, q in ((a - 1, a - 2), (b + 1, b + 2)) if min(p, q) >= 0 and max(p, q) < len(x)]
    return any(abs(far) > abs(near) and abs(near) <= 2 * abs(far - near) for near, far in ways)


def _rests_at_zero(x: np.ndarray, gone: np.ndarray, band: float, min_run: int, glide: bool) -> bool:
    """Does the joint stand at exactly 0 for a while, and get there and leave by way of a reading within BAND? GLIDE: it must
    be seen on its way."""
    for a, b in _runs((x == 0) & ~gone):
        nb = [x[k] for k in (a - 1, b + 1) if 0 <= k < len(x)]
        if b - a + 1 >= min_run and nb and all(abs(v) <= band for v in nb) and (not glide or _glides(x, a, b)):
            return True
    return False


def _glides_to_zero(x: np.ndarray, a: int, b: int, most: float) -> bool:
    """Does the joint come to 0 before frame A and leave it after frame B by way of small readings? A lost connection jumps."""
    beside = [abs(x[k]) for k in (a - 1, b + 1) if 0 <= k < len(x)]
    return bool(beside) and all(v <= 0.15 * most for v in beside)


def _told_zero(ds: Dataset, ep: Episode, j: int, a: int, b: int, seen: dict[int, tuple[int, float, float, list[int]] | None]) -> bool:
    """Is joint J told to be at 0 in frames A to B, by a command with another ending (finger.q_des for finger.q)? Only a
    command that is at 0 when the reading is, and away from it when the reading is, in the whole dataset: the speed or
    the force that comes with a command is 0 whenever the joint rests. When a connection is lost, reading and command are both
    0 too, but then the joint jumps there instead of moving, and three other episodes don't show it resting there.
    SEEN: joint -> the column of its command, how far the two go, and the episodes in which it comes to rest at 0."""
    if ep.action is None or ep.state is None or len(ep.action) != len(ep.state):
        return False
    if j not in seen:
        seen[j] = None
        joint = joint_of(str(ep.names["observation.state"][j]))
        cols = [c for c, n in enumerate((ep.names.get("action") or [])[: ep.action.shape[1]]) if joint and joint_of(str(n)) == joint]
        if len(cols) == 1:
            both = [(e.state[:, j], e.action[:, cols[0]], e) for e in ds.episodes if e.state is not None and e.action is not None
                    and len(e.state) == len(e.action) and e.state.shape[1] > j and e.action.shape[1] > cols[0]]
            x, cmd = (np.concatenate(v) for v in list(zip(*both, strict=True))[:2])
            known = np.isfinite(x) & np.isfinite(cmd)
            x, cmd = np.abs(x[known]), np.abs(cmd[known])
            away = cmd > 0.02 * cmd.max(initial=0.0)
            if away.any() and not away.all() and np.mean(x[away] == 0) <= 0.25 and np.mean(x[~away] != 0) <= 0.25:
                most, far = float(cmd.max()), float(np.quantile(x[away], 0.95))
                rests = [e.index for v, u, e in both if any(q - p + 1 >= max(10, int(round(e.fps))) and _glides_to_zero(v, p, q, far)
                                                            and np.mean(np.abs(u[p: q + 1]) <= 0.02 * most) >= 0.9 for p, q in _runs(v == 0))]
                seen[j] = cols[0], most, far, rests
    if seen[j] is None:
        return False
    c, most, far, rests = seen[j]
    return bool(sum(i != ep.index for i in rests) >= 3 and ep.action.shape[1] > c and np.mean(np.abs(ep.action[a: b + 1, c]) <= 0.02 * most) >= 0.9
                and _glides_to_zero(ep.state[:, j], a, b, far))


def _arm_froze(ep: Episode, stops: list[ArmStop]) -> list[Finding]:
    """One finding for an episode, about its longest stop. The others are named in it."""
    at = row_clock(ep)
    when = lambda s: f"from {at[s.first]:.1f} s to {at[s.last + 1]:.1f} s"  # noqa: E731
    worst = max(stops, key=lambda s: s.last - s.first)
    more = [f"{f'the {s.side} arm ' if s.side and s.side != worst.side else ''}{when(s)}" for s in stops if s is not worst]
    return [Finding("integrity", "integrity.froze_then_jumped", ERROR,
                    f"all {worst.side + ' arm ' if worst.side else ''}joint readings froze {when(worst)}, then jumped {worst.far} in one "
                    f"step ('{worst.joint}'), and the command went on meanwhile. Either the readings hung, or the arm ignored its command and then "
                    f"caught up at once: leave the episode out, or cut it before the stop"
                    + (f". Also {', '.join(more)}" if more else ""),
                    episode=ep.index, frames=(worst.first, worst.last), joint=worst.joint, value=float(at[worst.last + 1] - at[worst.first]))]


def _mates_range(names: list[str], scales: list, j: int) -> float:
    """How far the other joints of J's arm usually go (the middle one of them), in degrees or in percent of what they can.
    0 when the names show no such arm, and for radians: jaws in meters look like a parked joint beside those."""
    odd = re.compile(_BODY.pattern + r"|eef|tcp|ee_|pose|cart|(?:^|[_.])[xyz](?:$|[_.])|linear|quat|rpm|(?:^|_)q[wxyz](?:$|_)", re.I)
    if odd.search(names[j]):
        return 0.0          # another unit than the joints
    arm = [scales[k].range for k, n in enumerate(names[: len(scales)])
           if k != j and side_of(n) == side_of(names[j]) and not is_gripper(n) and not is_rate(n) and not odd.search(n)]
    usual = float(np.median(arm)) if len(arm) >= 3 else 0.0
    return usual if usual > 20 else 0.0


def check_frozen_encoder(ds: Dataset, ctx: Context) -> list[Finding]:
    """A joint reads exactly the same value for >= 1 s while its command moves, or all joints of an arm do and then jump."""
    stops = froze_then_jumped(ds, ctx)
    out = [f for ep in ds.episodes if ep.index in stops for f in _arm_froze(ep, stops[ep.index])]
    guess = named_person(ds)
    mats = [e.state for e in ds.episodes if e.state is not None and len(e.state)]
    D = max((m.shape[1] for m in mats), default=0)
    marked = marked_missing(ds, "observation.state")[0]   # zeros for a hand the dataset says it did not find
    # does a command say where its joint should be? Not when it is a speed or a step, or drives something else
    first = next((e for e in ds.episodes if e.state is not None and e.action is not None), None)
    follows = first is not None and not action_is_delta(ds) and paired_spaces(first.names["observation.state"],
                                                                              first.names["action"])
    ext = [(min(float(np.nanmin(m[:, j])) for m in mats if m.shape[1] > j),
            max(float(np.nanmax(m[:, j])) for m in mats if m.shape[1] > j)) for j in range(D)]
    # in how many episodes the joint arrives at 0, or leaves it, by way of a reading next to 0 (within 2% of its range)
    sc = ctx.scales.get("observation.state", [])
    near_zero = [sum(_comes_to_zero(m[:, j], 0.02 * sc[j].range) for m in mats if m.shape[1] > j) if j < len(sc) else 0 for j in range(D)]
    commands: dict[int, tuple[int, float, float, list[int]] | None] = {}        # joint -> the command that says when it is at 0, see _told_zero
    beside: dict[int, tuple] = {}       # joint -> its episodes and readings, and what stands next to a 0 there. Filled when needed

    known_rest: dict[tuple, bool] = {}      # what _rests_at_zero said, or a big dataset is read again for each of its episodes

    def rests(j: int, ep: Episode, a: int, b: int) -> bool:
        """Did the joint really stand at 0 in frames A to B? Only when the other episodes show how it gets there."""
        if j not in beside:
            cols, table = [], []
            for e in ds.episodes:
                if e.state is not None and e.state.shape[1] > j:
                    x, gone = e.state[:, j], marked[e.index][:, j] if e.index in marked else np.zeros(len(e.state), bool)
                    near, size = _beside_zero(x, gone), np.abs(x[(x != 0) & ~gone & np.isfinite(x)])
                    cols.append((e.index, x, gone))
                    table.append((near.min(), near.max()) if len(near) else (np.nan, np.nan))
                    table[-1] += (float(size.min()) if len(size) else np.inf,)
            beside[j] = cols, np.array(table)
        cols, table = beside[j]
        low, high, least = table[[i != ep.index for i, _, _ in cols]].T
        seen = np.isfinite(low)
        low, high = low[seen], high[seen]
        band = _zero_band(np.maximum(np.abs(low), np.abs(high)), sc[j].range, float(least.min(initial=np.inf)))
        x, nb = ep.state[:, j], [k for k in (a - 1, b + 1) if 0 <= k < ep.length]
        if not band or any(not abs(x[k]) <= band for k in nb):
            return False
        # a command under another name (elbow.cmd for elbow.pos) says where the joint should be
        same = joint_of(str(ep.names["observation.state"][j]))
        for c, n in enumerate((ep.names.get("action") or []) if ep.action is not None else []):
            if c < ep.action.shape[1] and same and joint_of(str(n)) == same:
                far = np.abs(ep.action[a: b + 1, c])
                if not (np.nanmedian(far) <= band and np.nanmax(far) <= 3 * band):
                    return False
        both = bool((low < 0).any() and (high > 0).any())
        if nb and both:
            return True
        # it is there all the time, or never goes below 0: then other episodes must show that it stays at 0
        if nb and not _glides(x, a, b):
            return False
        need = 1 if both else 3
        long = max(10, int(round(ep.fps)))
        for i, v, gone in cols:
            if i != ep.index:
                key = j, i, band, long, both
                if key not in known_rest:
                    known_rest[key] = _rests_at_zero(v, gone, band, long, not both)
                need -= known_rest[key]
            if need == 0:
                return True
        return False

    unnamed: dict[int, float] = {}
    if follows:
        known = set(gripper_joints(ds, first.names["observation.state"]))
        for j, name in enumerate(first.names["observation.state"][:len(sc)]):
            if j not in known and not is_gripper(name) and sc[j].range > 0:
                at = _stops_on_things(ds, j, sc[j].range)
                if at is not None:
                    unnamed[j] = at
        for j, at in unnamed.items():
            name = first.names["observation.state"][j]
            out.append(Finding("integrity", "integrity.acts_like_gripper", INFO,
                               f"'{name}' acts like a gripper: in several episodes it stops at about {at:.3g} while its command "
                               f"goes on, as if it holds something. Pass --gripper {name} to check its direction too",
                               joint=name, value=at))
    for ep in ds.episodes:
        S, A = ep.state, ep.action
        if S is None:
            continue
        sn = ep.names["observation.state"]
        grip = {*gripper_joints(ds, sn), *unnamed}
        min_run = max(10, int(round(1.0 * ep.fps)))
        # the command for state joint j: same column when the two match, else the action with the same name
        # (RoboCOIN Kuavo: 52 state channels, 40 actions, hand joints named alike in both)
        if A is not None and A.shape[1] == S.shape[1] and follows:
            cmd_col = {j: j for j in range(S.shape[1])}
        else:
            an = ep.names.get("action") or []
            pos = {n: i for i, n in enumerate(an) if A is not None and i < A.shape[1]}
            cmd_col = {j: pos[n] for j, n in enumerate(sn) if n in pos}
        sc = ctx.scales.get("observation.state", [])
        for j in range(S.shape[1]):
            if j >= len(sc):
                continue
            x = S[:, j]
            gone = marked[ep.index][:, j] if ep.index in marked else np.zeros(len(x), dtype=bool)
            # stuck at exactly 0.0 where 0.0 is not a normal reading for this joint
            margin = 0.05 * max(sc[j].hi_nz - sc[j].lo_nz, 1e-9)
            # a two-state channel with no command to compare (open/closed gripper stored as 0 and 1):
            # 0 is the other state, not a dropout
            binary = j not in cmd_col and sc[j].hi_nz - sc[j].lo_nz <= 1e-6
            # a guess (how sure a glove is of a gesture) is not a reading: 0 means "not this one"
            binary = binary or guess and bool(GUESS.search(sn[j]))
            if not binary and (sc[j].lo_nz - margin > 0 or sc[j].hi_nz + margin < 0):
                for a, b in _runs((x == 0.0) & ~gone):
                    if j in cmd_col and b - a + 1 >= min_run:
                        cmd = A[a: b + 1, cmd_col[j]]
                        if np.nanmedian(np.abs(cmd)) <= margin:
                            continue  # commanded to 0 and reads 0 (a gripper closed all the way): normal
                    elif b - a + 1 >= min_run and _told_zero(ds, ep, j, a, b, commands):
                        continue
                    if b - a + 1 >= 0.95 * len(x):
                        # an arm parked at 0, which this joint is seen to reach step by step in other episodes
                        if j not in cmd_col and rests(j, ep, a, b):
                            break
                        out.append(Finding("integrity", "integrity.zero_episode", WARN,
                                           f"'{sn[j]}' reads exactly 0.0 for the whole episode, while other episodes read "
                                           f"{sc[j].lo_nz:.3g} to {sc[j].hi_nz:.3g}: this joint was not recorded here "
                                           f"(driver off or topic empty); drop the channel or the episode",
                                           episode=ep.index, frames=(a, b), joint=sn[j], value=float((b - a + 1) / ep.fps)))
                        break
                    if b - a + 1 >= min_run and not is_rate(str(sn[j])):   # no force, no speed: a reading
                        # a dropout jumps to 0.0 from a real reading; a joint that glides down to 0.0 and
                        # back out (gripper closed all the way, a waist passing through 0) was really there
                        # (a dropout's neighbours sit inside the normal range; a glide's are already near 0)
                        gap = sc[j].lo_nz if sc[j].lo_nz > 0 else -sc[j].hi_nz   # how far 0 is from normal
                        nb = [x[k] for k in (a - 1, b + 1) if 0 <= k < len(x) and np.isfinite(x[k])]
                        if nb and all(abs(v) <= max(margin, 0.5 * gap) for v in nb):
                            continue
                        # a joint that rests most of the time has a narrow usual range, and then its driver's own idea of 0
                        # looks far away. Where there is a command, that one says where the joint should be
                        if nb and j not in cmd_col and rests(j, ep, a, b):
                            continue
                        # an open finger rests at the end of its travel, and that is 0: in several episodes it is seen
                        # to get there step by step, which a lost reading never does. It may leave faster than a glide,
                        # but not in one frame from its usual range. A command that is not 0 meanwhile says otherwise
                        if nb and j not in cmd_col and near_zero[j] >= 3 and all(abs(v) <= 0.75 * gap for v in nb):
                            continue
                        out.append(Finding("integrity", "integrity.stuck_zero", ERROR,
                                           f"'{sn[j]}' reads exactly 0.0 for {(b - a + 1) / ep.fps:.1f} s; its normal range is "
                                           f"{sc[j].lo_nz:.3g} to {sc[j].hi_nz:.3g}: dropped encoder recorded as 0.0",
                                           episode=ep.index, frames=(a, b), joint=sn[j], value=float((b - a + 1) / ep.fps)))
                        break
            still = np.concatenate([[False], np.diff(x) == 0]) & ~gone
            stop = np.nan        # where this joint was seen to be blocked in this episode
            for a, b in _runs(still):
                a = max(a - 1, 0)
                if b - a + 1 < max(5, min_run // 2):
                    continue
                near = max(2, 0.3 * ep.fps)
                if any(j in s.cols and a >= s.first - near and b <= s.last + near for s in stops.get(ep.index, [])):
                    continue        # it stood still with all the others, and that is one finding. One that was dead before is another
                # a gripper holding an object reads the same value while its command keeps
                # squeezing: that is a grasp, not a dead encoder
                if follows and A is not None and A.shape[1] == S.shape[1] and not is_gripper(sn[j]) and j not in grip:
                    cmd = A[a: b + 1, j]
                    # only count time AFTER the command has clearly left the frozen value,
                    # so normal servo start-up delay is not called a frozen encoder
                    away = np.abs(cmd - cmd[0]) > 0.05 * sc[j].range
                    if not away.any():
                        continue
                    c = a + int(np.argmax(away))
                    dur = b - c + 1
                    travel = float(np.nanmax(np.abs(A[c: b + 1, j] - x[a])))
                    # 1 s is enough for a modest move; a command that travels a
                    # third of the joint's range while the reading stays exactly put
                    # is already clear after half a second
                    need = min_run if travel <= 0.3 * sc[j].range else max(5, min_run // 2)
                    if dur >= need and travel > 0.15 * sc[j].range and travel > 10 * max(sc[j].dabs_med, 1e-9):
                        lo_all, hi_all = ext[j]
                        tol = 0.05 * max(hi_all - lo_all, 1e-9)
                        cmd_run = A[c: b + 1, j]
                        at_top = x[a] >= hi_all - tol and np.nanmax(cmd_run) > x[a]
                        at_bottom = x[a] <= lo_all + tol and np.nanmin(cmd_run) < x[a]
                        if at_top or at_bottom:
                            # the reading sits at the very edge of everything this joint ever reads
                            # while the command asks to go further: a limit or an obstacle, not a dead sensor
                            want = float(np.nanmax(cmd_run) if at_top else np.nanmin(cmd_run))
                            out.append(Finding("integrity", "integrity.at_limit", WARN,
                                               f"'{sn[j]}' sits at the {'top' if at_top else 'bottom'} end of its range ({x[a]:g}) for "
                                               f"{dur / ep.fps:.1f} s while its command asks for {want:.4g}: the joint is at a limit "
                                               f"or blocked, so this stretch teaches commands the arm cannot follow",
                                               episode=ep.index, frames=(c, b), joint=sn[j], value=abs(want - float(x[a]))))
                            break
                        if b + 1 < len(x):
                            # a sensor that comes back shows where the joint is by now. A reading that goes on from
                            # the same place was right: the joint did not move. So the command is still far off, or
                            # it was on one side all the time and has just come back to where the joint stands
                            step, off = abs(float(x[b + 1] - x[b])), A[a: b + 1, j] - x[b]
                            gap, far = abs(float(A[b + 1, j] - x[b])), np.abs(off) > 0.05 * sc[j].range
                            back = b - a - int(np.flatnonzero(far)[-1]) <= 0.3 * ep.fps and len(set(np.sign(off[far]))) == 1
                            if step <= max(sc[j].dabs_p99, 0.02 * sc[j].range) and (back or step <= 0.25 * gap and gap > 0.05 * sc[j].range):
                                if np.isnan(stop):
                                    out.append(Finding("integrity", "integrity.at_limit", WARN,
                                                       f"'{sn[j]}' stands still at {x[a]:g} for {dur / ep.fps:.1f} s while its command "
                                                       f"is up to {travel:.3g} away, and then moves on from there: the joint was "
                                                       f"blocked or too weak, so this stretch teaches commands the arm cannot follow",
                                                       episode=ep.index, frames=(c, b), joint=sn[j], value=travel))
                                stop = float(x[a])
                                continue
                        if abs(x[a] - stop) <= 0.02 * sc[j].range:
                            continue
                        mates = _mates_range(sn, sc, j)
                        if sc[j].range < 0.01 * mates and 0.3 < travel < 0.05 * mates:
                            # parked in the whole dataset, for example a wrist roll at its end. A small servo gives way by a
                            # degree or two then, and nobody can see from the numbers whether its sensor works
                            out.append(Finding("integrity", "integrity.at_limit", WARN,
                                               f"'{sn[j]}' stands still at {x[a]:g} for {dur / ep.fps:.1f} s while its command is up to "
                                               f"{travel:.3g} away. It hardly moves in the whole dataset, so it is probably parked and too "
                                               f"weak for such a small move", episode=ep.index, frames=(c, b), joint=sn[j], value=travel))
                            break
                        if b + 1 >= len(x) and np.ptp(x[:a + 1]) > 0.05 * sc[j].range and (np.diff(S[a: b + 1], axis=0) != 0).any():
                            # the episode ends before the joint could show where it is. One short push that it did not
                            # follow, after which the command came back to where it stands and stayed there for half a
                            # second, can be a blocked joint or a sensor that died. The numbers can't tell, so the episode
                            # is held and the text says what to look for. Another joint has to change meanwhile, or the
                            # whole stream may have stopped
                            off = A[a: b + 1, j] - x[a]
                            push = _runs(np.abs(off) > 0.05 * sc[j].range)
                            if (len(push) == 1 and push[0][1] - push[0][0] + 1 <= ep.fps
                                    and len(set(np.sign(off[push[0][0]: push[0][1] + 1]))) == 1
                                    and len(off) - 1 - push[0][1] >= 0.5 * ep.fps
                                    and np.abs(off[-int(np.ceil(0.5 * ep.fps)):]).max() <= 0.02 * sc[j].range):
                                p = a + push[0][0]
                                out.append(Finding("integrity", "integrity.frozen_encoder", ERROR,
                                                   f"'{sn[j]}' stands still at {x[a]:g} while its command goes {travel:.3g} away and comes "
                                                   f"back ({(push[0][1] - push[0][0] + 1) / ep.fps:.1f} s), and the episode ends there. Either "
                                                   f"its sensor froze, or the joint was blocked or too weak. Look at the video: if the joint "
                                                   f"really stands still there, you can keep the episode",
                                                   episode=ep.index, frames=(p, b), joint=sn[j], value=travel))
                                break
                        out.append(Finding("integrity", "integrity.frozen_encoder", ERROR,
                                           f"'{sn[j]}' reads exactly {x[a]:g} for {dur / ep.fps:.1f} s after its command moved away "
                                           f"(up to {travel:.3g}, {100 * travel / sc[j].range:.0f}% of range): encoder frozen or dropped",
                                           episode=ep.index, frames=(c, b), joint=sn[j], value=travel))
                        break
    return out


def check_duplicate_episodes(ds: Dataset, ctx: Context) -> list[Finding]:
    """Two episodes with the same joint trajectory (also when one starts a few frames later): the
    same recording saved twice, which weights it double in training and leaks across splits."""
    # only episodes that hold the same signals can be compared: a command is not a measurement
    alike: dict[tuple, list[tuple[int, np.ndarray]]] = {}
    for e in ds.episodes:
        parts = [(k, e.signals[k]) for k in ("observation.state", "action") if getattr(e.signals.get(k), "ndim", 0) == 2]
        if len(parts) == 2 and len(parts[0][1]) != len(parts[1][1]):
            parts = parts[:1]
        if not parts:
            continue
        X = np.concatenate([x for _, x in parts], axis=1)   # a copy repeats both what the arm did and was told
        if len(X) >= 20 and np.isfinite(X).all():
            alike.setdefault(tuple((k, *e.names[k]) for k, _ in parts), []).append((e.index, X))
    out = [f for eps in alike.values() for f in _duplicates(eps)]
    return sorted(out, key=lambda f: f.episode)


def _duplicates(eps: list[tuple[int, np.ndarray]]) -> list[Finding]:
    out: list[Finding] = []
    if len(eps) < 2:
        return out
    allx = np.concatenate([x for _, x in eps])
    rng = np.maximum(np.ptp(allx, axis=0), 1e-9)
    if not np.any(np.ptp(allx, axis=0) > 0):
        return out
    feats = np.array([np.concatenate([np.median(x, axis=0) / rng, [len(x) / 1000.0]]) for _, x in eps])
    order = np.argsort(feats[:, 0])
    dup_of: dict[int, tuple[int, int]] = {}
    for a_pos, ia in enumerate(order):
        for ib in order[a_pos + 1: a_pos + 40]:
            if feats[ib, 0] - feats[ia, 0] > 0.06:
                break
            if np.max(np.abs(feats[ia] - feats[ib])) > 0.1:
                continue
            (ea, xa), (eb, xb) = eps[ia], eps[ib]
            if eb in dup_of or ea in dup_of:
                continue
            for off in range(-10, 11):
                a0, b0 = max(0, off), max(0, -off)
                n = min(len(xa) - a0, len(xb) - b0)
                if n < 0.9 * min(len(xa), len(xb)):
                    continue
                mid = n // 2
                if np.max(np.abs(xa[a0 + mid] - xb[b0 + mid]) / rng) >= 1e-4:
                    continue
                d = np.abs(xa[a0:a0 + n] - xb[b0:b0 + n]) / rng
                if np.max(d) < 1e-4:
                    first, second = sorted((ea, eb))
                    dup_of[second] = (first, off)
                    break
    for e2, (e1, off) in sorted(dup_of.items()):
        shift = f", shifted by {abs(off)} frame{'s' if abs(off) != 1 else ''}" if off else ""
        out.append(Finding("integrity", "integrity.duplicate_episode", ERROR,
                           f"same joint trajectory as episode {e1}{shift}: the recording was saved twice, so it counts "
                           f"double in training and can land in both train and test", episode=e2, value=float(e1)))
    return out


_MOUNTED_CAM = re.compile(r"(wrist|hand|gripper|eef|ee_|_ee|end_?effector|tool|finger|palm)", re.I)


def _updates(x: np.ndarray) -> float:
    """The share of frames in which a reading or command is another number than in the frame before."""
    return float(np.mean(np.diff(x) != 0)) if len(x) > 1 else 0.0


def _follows(x: np.ndarray, u: np.ndarray, fps: float, tick: float) -> bool:
    """Does the reading X, which changes in few frames, go where the command U goes? A coarse encoder does, up to half a
    second later: it is within one TICK of the command, or takes its steps along the way."""
    for lag in {0, *(round(s * fps) for s in (0.1, 0.2, 0.3, 0.5))}:
        a, b = x[lag:], u[:len(u) - lag]
        if np.percentile(np.abs(a - b), 95) <= 0.6 * tick or np.count_nonzero(np.diff(a)) >= 3 and _corr(a, b) >= 0.9:
            return True
    return False


def check_hand_updates(ds: Dataset, ctx: Context) -> list[Finding]:
    """Fingers and grippers whose reading stays one number for whole episodes while the command moves on and on (seen on a
    public humanoid set, all 12 fingers in all 50 episodes). The other checks let a gripper stand still, because it may
    hold something. It doesn't do that for the whole of most episodes. Said once: it is the driver, not an episode."""
    first = next((e for e in ds.episodes if e.state is not None and e.action is not None), None)
    if first is None:
        return []
    sn, column = first.names["observation.state"], {n: i for i, n in enumerate(first.names["action"])}
    if len(sn) == len(column) and paired_spaces(sn, first.names["action"]):
        column = {n: i for i, n in enumerate(sn)}
    stuck, quiet, hit, asked = [], [], set(), set()
    for j in gripper_joints(ds, sn):
        c = column.get(sn[j])
        eps = [e for e in ds.episodes if c is not None and e.state is not None and e.action is not None
               and e.state.shape[1] > j and e.action.shape[1] > c and e.length >= 3 * e.fps]
        if len(eps) < 3:
            continue
        reads = np.concatenate([e.state[:, j] for e in eps])
        commands = np.concatenate([e.action[:, c] for e in eps])
        # a reading that is only open or closed changes once per grasp
        if not np.isfinite(commands).all() or len(np.unique(reads[np.isfinite(reads)])) < 4 or discrete_channel(reads):
            continue
        usual = np.ptp(np.percentile(commands, [1, 99]))
        moved = []
        for e in eps:
            u = e.action[:, c]
            # it moves in many frames, over a good part of its range, and smoothly: noise is no order to move
            if _updates(u) >= 0.3 and np.ptp(np.percentile(u, [1, 99])) >= 0.25 * usual > 0 and _corr(u[1:], u[:-1]) >= 0.9:
                moved.append(e)
        rests = {e.index for e in eps if _updates(e.state[:, j]) <= max(2 / e.length, 0.01)}
        ticks = np.diff(np.unique(reads[np.isfinite(reads)]))
        still = [e for e in moved if e.index in rests and not _follows(e.state[:, j], e.action[:, c], e.fps, float(ticks.min()))]
        if len(still) >= 3 and len(still) >= 0.5 * len(moved):
            stuck.append(sn[j])
            hit |= {e.index for e in still}
            asked |= {e.index for e in moved}
        elif len(rests) >= 0.9 * len(eps):
            quiet.append(sn[j])     # by itself this may be a finger that nobody used
    if not stuck:
        return []
    stuck = [n for n in sn if n in stuck or n in quiet]
    names = ", ".join(map(str, stuck[:12])) + (f" and {len(stuck) - 12} more" if len(stuck) > 12 else "")
    return [Finding("integrity", "integrity.hand_not_updating", ERROR,
                    f"The readings of {names} hardly ever change, while the commands move: in {len(hit)} of {len(asked)} episodes "
                    f"a reading stays the same number in 99% of the frames or more. They were not updated during the recording, so they don't "
                    f"say where the hand is. Fix the driver before you record more, and leave these readings out of the "
                    f"state when you train on this data", joint=str(stuck[0]), value=float(len(hit)))]


# the share of a wrist camera's picture that changes over an episode in which its arm moves (parked: about 0.2)
CAMERA_MOVES = 0.85


def still_arms(ds: Dataset) -> dict[int, tuple[str, tuple]]:
    """Episodes in which one arm of a two-arm robot reads bit for bit the same values throughout while the other arm
    works: the side that stands still, and where."""
    out: dict[int, tuple[str, tuple]] = {}
    for ep in ds.episodes:
        S = ep.state
        if S is None or len(S) < max(10, int(2 * ep.fps)):
            continue
        sn = ep.names["observation.state"]
        sides: dict[str, list[int]] = {}
        for j, n in enumerate(sn[: S.shape[1]]):
            sd = side_of(n)
            if sd:
                sides.setdefault(sd, []).append(j)
        if set(sides) != {"left", "right"} or min(len(v) for v in sides.values()) < 3:
            continue
        ptp = {sd: float(np.nanmax(np.ptp(S[:, cols], axis=0))) for sd, cols in sides.items()}
        for sd, other in (("left", "right"), ("right", "left")):
            if ptp[sd] == 0.0 and ptp[other] > 0.05:
                out[ep.index] = (sd, tuple(np.round(S[0, sides[sd]], 6).tolist()))
    return out


def rides_on(camera: str, side: str) -> bool:
    """Is CAMERA mounted on the arm on this SIDE?"""
    return (side_of(camera) or side_of(camera.rsplit(".", 1)[-1])) == side and _MOUNTED_CAM.search(camera) is not None


# what the arms stand on, and with them the cameras at their wrists: its speeds, places and angles, and what is neither
_BODY = re.compile(r"base|chassis|mobile|wheel|torso|waist|trunk|spine|lift|height|column|elevator|nav|odom|rail|gantry", re.I)
_SPEED = re.compile(r"vel|twist|(?:^|[^a-z]|nav)(?:v|w|omega)(?:[xyzw]|yaw)?(?:$|[^a-z])|(?:^|[^a-z])dq(?:$|[^a-z])", re.I)
_NO_PLACE = re.compile(r"baseline|tau|torque|effort|current|volt|power|imu|acc|gyro|time|stamp|mode|temp|flag|status|progress", re.I)


def _way(x: np.ndarray) -> np.ndarray:
    """How far each column goes, 2nd to 98th percentile. A quaternion that flips its sign, or an angle beside pi, goes nowhere."""
    return np.min([np.subtract(*np.nanpercentile(y, [98, 2], axis=0)) for y in (x, np.abs(x))], axis=0)


def _goes(x: np.ndarray) -> np.ndarray:
    """The same without noise: that spans 4.3 of its own usual step."""
    way = _way(x)
    return np.where(way >= 6 * np.nan_to_num(np.nanmedian(np.abs(np.diff(x, axis=0)), axis=0)), way, 0.0)


def arms_carried(ep: Episode) -> bool:
    """Does the robot carry its arms about: does it drive, or go up, down or round under them, at any moment? Noise and
    sag are no movement, and the 'left_base_joint' of an arm is no wheel."""
    S = ep.state
    go = np.ptp(S[:, [j for j, n in enumerate(ep.names["observation.state"][: S.shape[1]]) if side_of(str(n))]], axis=0)
    # from here on the wrist cameras show it: 5% of what a joint of the arm that works does, in its own unit
    far = max(0.02, 0.05 * float(np.median(go[go > 0]))) if (go > 0).any() else 0.02
    for feat in ("action", "observation.state"):
        x, names = ep.signals.get(feat), [str(n) for n in ep.names.get(feat) or []]
        if x is None or x.ndim != 2 or not len(x):
            continue
        drives = base_columns(names)
        for j, n in enumerate(names[: x.shape[1]]):
            if side_of(n) or not (j in drives or _BODY.search(n)) or _NO_PLACE.search(n) or not np.isfinite(x[:, j]).any():
                continue
            if not _SPEED.search(n):
                if _goes(x[:, j]) >= far:
                    return True
            # a measured speed is noisy, a commanded one is mostly not: 2 cm, or a degree, are a way to go
            elif feat == "action" and np.ptp(np.cumsum(np.nan_to_num(x[:, j]))) / ep.fps >= 0.02 and np.nanmax(np.abs(x[:, j])) >= 0.01:
                return True
    return False


def _arm_moved(vfs: list, seconds: float) -> tuple[str, float] | None:
    """The wrist camera that saw the most, and how much of its picture changed. None: they can't tell."""
    told = []
    for vf in vfs:
        if vf.changing is None:
            continue
        # a black picture never changes, and what a hole in the video hides nobody saw
        gaps = np.diff(np.concatenate([[0.0], vf.t, [seconds]]))
        blind = np.median(vf.luma_std) < 2.0 or gaps.max() > max(0.5, 3 * float(np.median(gaps)))
        if vf.changing >= CAMERA_MOVES or not blind:
            told.append((float(vf.changing), vf.camera))
    return max(told)[::-1] if told else None


def check_frozen_arm(ds: Dataset, ctx: Context, videos: dict | None = None, cameras: list[str] | None = None) -> list[Finding]:
    """One arm of a two-arm robot reads bit-for-bit the same values for a whole episode while the other
    arm works. A real parked arm still shows sensor noise (about 0.003 rad on a real ALOHA set); a stream
    that stopped updating shows none. When that arm's wrist camera is decoded and sees its view change
    like a moving arm (share of changing pixels >= 0.85; parked ~0.2), the joints stopped updating while
    the arm moved (seen on a public two-arm set: the same 7 values in every frozen episode).

    CAMERAS: all that the dataset has, read or not."""
    out: list[Finding] = []
    videos = videos or {}
    by_index = {e.index: e for e in ds.episodes}
    frozen = still_arms(ds)
    if not frozen:
        return out
    parked: dict[tuple, list[int]] = {}     # episodes in which its command stands still too: nobody asked that arm to move
    same = {}
    for ei, (sd, vec) in frozen.items():
        same.setdefault((sd, vec), []).append(ei)
    for ei, (sd, vec) in sorted(frozen.items()):
        ep = by_index[ei]
        twins = len(same[(sd, vec)]) - 1
        mine = [vf for vf in videos.get(ei, []) if rides_on(vf.camera, sd)]
        cam_seen = _arm_moved(mine, len(ep.t) / ep.fps)
        # on a robot that drives, its picture changes also with the arm at rest: the arm moved, or the robot under it
        carried = arms_carried(ep)
        either = carried and cam_seen is not None and cam_seen[1] >= CAMERA_MOVES
        if either:
            cam_seen = None
        name = next((vf.camera for vf in mine), None) or next((c for c in cameras or [] if rides_on(c, sd)), None)
        unread = "" if name is None or carried else f"'{name}' " + (
            "could not show it" if mine else "was not looked at. Run the audit again with video, so without --no-video and "
            "with lampic[video] installed" if not videos else "could not be read")
        again = (f"; the same values appear frozen in {twins} other episode{'s' if twins != 1 else ''}"
                 if twins else "")
        if cam_seen and cam_seen[1] >= CAMERA_MOVES:
            out.append(Finding(
                "integrity", "integrity.arm_stopped_updating", ERROR,
                f"the {sd} arm's joint readings never change for the whole episode, yet its wrist camera "
                f"'{cam_seen[0]}' shows it moving ({cam_seen[1] * 100:.0f}% of the picture changes; a parked arm's "
                f"camera ~20%): the joint data does not match the video, so a policy would learn that this arm "
                f"stays still{again}",
                episode=ei, camera=cam_seen[0], value=cam_seen[1]))
        elif carried and _told_to_move(ep, sd):
            out.append(Finding(
                "integrity", "integrity.arm_stopped_updating", ERROR,
                f"the {sd} arm's joint readings never change for the whole episode, although its command moves: the readings "
                f"stopped updating or the arm didn't follow, and a policy would learn that this arm stays still{again}",
                episode=ei))
        # a simulator, or an arm with coarse encoders, reads the same number again and again whenever it rests, and then
        # the arm that works does it too, for a second or more. Where that one flickers, readings without any flicker are odd
        elif cam_seen is None and _command_at_rest(ep, sd) and _rests_exactly(ep, "right" if sd == "left" else "left"):
            parked.setdefault((sd, unread), []).append(ei)
        elif cam_seen is None and (twins >= 2 or either):
            look = f"Its wrist camera {unread}" if unread else "Check its wrist camera"
            out.append(Finding(
                "integrity", "integrity.arm_frozen", WARN,
                f"the {sd} arm reads exactly the same values on every frame (no sensor noise at all){again}: "
                f"its readings likely stopped updating. {look}: if the arm moves there"
                f"{', and not only the robot that carries it' if carried else ''}, the joint data "
                f"does not match the video",
                episode=ei))
    for (sd, unread), eis in sorted(parked.items()):
        # with a camera that nobody looked at this is an open question, not a fact about the simulator
        out.append(Finding("integrity", "integrity.arm_parked", WARN if unread else INFO,
                           f"the {sd} arm is not used in {len(eis)} episode{'s' if len(eis) != 1 else ''} ({_some(sorted(eis))}): its command "
                           f"and its readings never change. That is normal for a parked arm in simulation. On a real robot it "
                           f"can also mean that both streams stopped, and its wrist camera tells which"
                           + (f". Here {unread}" if unread else ""), value=float(len(eis))))
    return out


def _some(eis: list[int], most: int = 12) -> str:
    parts = _ranges(eis).split(", ")
    return ", ".join(parts[:most]) + (", ..." if len(parts) > most else "")


def _told_to_move(ep: Episode, side: str) -> bool:
    """Do the commands of the arm on this SIDE clearly go somewhere? At least half of its joints are sent a quarter as far
    as the other arm's joints usually go, and the other arm does what its commands say. One channel that jumps, a hand
    target in a room through which the robot drives, or a row of zeros at the end is no order to move."""
    A, S = ep.action, ep.state
    if A is None or A.ndim != 2 or len(A) != len(S):
        return False
    told, read = [str(n) for n in ep.names.get("action") or []][: A.shape[1]], [str(n) for n in ep.names["observation.state"]][: S.shape[1]]
    pairs = {}
    for sd in ("left", "right"):
        a, b = ([j for j, n in enumerate(names) if side_of(n) == sd] for names in (told, read))
        if len(a) != len(b):
            both = {told[j] for j in a} & {read[j] for j in b}
            a, b = [j for j in a if told[j] in both], [j for j in b if read[j] in both]
        if len(a) < 3 or not np.isfinite(A[:, a]).all():
            return False
        pairs[sd] = a, b

    a, b = pairs["right" if side == "left" else "left"]
    usual = float(np.median(_way(A[:, a])))
    follows = np.median(np.abs(A[:, a] - S[:, b]), axis=0) <= 0.25 * np.ptp(S[:, b], axis=0)
    return usual > 0 and bool(follows.mean() > 0.5) and bool((_goes(A[:, pairs[side][0]]) >= 0.25 * usual).mean() >= 0.5)


def _rests_exactly(ep: Episode, side: str) -> bool:
    """All joints of the arm on this SIDE read bit for bit the same for a second or more, somewhere in the episode, while
    their commands rest too. Under commands that move, a recorder that repeats its rows looks like that."""
    cols = [j for j, n in enumerate(ep.names["observation.state"][: ep.state.shape[1]]) if side_of(n) == side]
    same = np.all(np.diff(ep.state[:, cols], axis=0) == 0, axis=1)
    told = [j for j, n in enumerate((ep.names.get("action") or [])[: ep.action.shape[1]]) if side_of(str(n)) == side]
    if len(ep.action) == len(ep.state):
        same &= np.all(np.diff(ep.action[:, told], axis=0) == 0, axis=1)
    return any(b - a + 1 >= ep.fps for a, b in _runs(same))


def _command_at_rest(ep: Episode, side: str) -> bool:
    """Every joint of the arm on this SIDE has a command, none of them changes over the episode, and each says what the
    joint reads: within 5% of how far the other arm's joints go."""
    A = ep.action
    if A is None or A.ndim != 2 or not len(A):
        return False
    cols = [j for j, n in enumerate((ep.names.get("action") or [])[: A.shape[1]]) if side_of(str(n)) == side]
    S, names = ep.state, ep.names["observation.state"][: ep.state.shape[1]]
    here = [j for j, n in enumerate(names) if side_of(str(n)) == side]
    there = [j for j, n in enumerate(names) if side_of(str(n)) not in (side, None)]
    if len(cols) != len(here) or len(cols) < 3 or not np.all(A[:, cols] == A[0, cols]):
        return False
    return bool(np.abs(A[0, cols] - S[0, here]).max() <= 0.05 * np.median(np.ptp(S[:, there], axis=0)))


def check_marked_missing(ds: Dataset, ctx: Context) -> list[Finding]:
    """Zeros the dataset itself marks as "hand not found": one line for the whole dataset, because the
    data follows its own rule and only the training code can get it wrong."""
    out: list[Finding] = []
    for feat in ("observation.state", "action"):
        _, how = marked_missing(ds, feat)
        if not how:
            continue
        keys = sorted({k for _, k, _ in how})
        what = ", ".join((f"{g} " if g != "all" else "") + f"in {share:.0%} of frames" for g, _, share in how)
        out.append(Finding("integrity", "integrity.marked_missing", WARN,
                           f"{feat} holds zeros where nothing was tracked ({what}), and '{', '.join(keys)}' marks them. "
                           f"That is this dataset's way of saying \"not found\", so no episode is held for it. But a trainer "
                           f"that ignores the column learns those zeros as real targets, and they count in stats.json. "
                           f"Mask those frames in the loss", joint=feat, value=max(s for _, _, s in how)))
    return out
