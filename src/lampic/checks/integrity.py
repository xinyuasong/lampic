"""Check 1 (schema, key swaps) and check 2 (NaN/Inf, frozen encoders)."""

from __future__ import annotations

import dataclasses

import numpy as np

from ..context import Context, is_gripper
from ..schema import ERROR, INFO, WARN, Dataset, Finding
from ._util import action_is_delta, _corr, _runs, _strip, orientation_channels, paired_spaces


def check_schema(ds: Dataset, ctx: Context) -> list[Finding]:
    out: list[Finding] = []
    for ep in ds.episodes:
        out.extend(ep.load_findings)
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
        t = ep.t
        if n > 1:
            dt = np.diff(t)
            if np.any(dt <= 0):
                k = int(np.argmax(dt <= 0))
                out.append(Finding("schema", "schema.timestamp_order", ERROR,
                                   f"timestamps go backwards or repeat ({int(np.sum(dt <= 0))} times, first at frame {k + 1})",
                                   episode=ep.index, frames=(k, k + 1)))
            period = 1.0 / ep.fps
            gaps = np.nonzero(dt > 2.0 * period)[0]
            if len(gaps):
                lost = int(np.sum(np.round(dt[gaps] / period) - 1))
                out.append(Finding("schema", "schema.timestamp_gap", WARN if lost < 5 else ERROR,
                                   f"{len(gaps)} gaps in the joint stream (~{lost} samples missing; largest {dt.max() * 1000:.0f} ms)",
                                   episode=ep.index, frames=(int(gaps[0]), int(gaps[0]) + 1), value=float(lost)))
            if ds.fmt == "lerobot":
                drift = np.abs(t - (t[0] + np.arange(n) / ds.fps))
                if drift.max() > 1.5 / ds.fps:
                    k = int(np.argmax(drift > 1.5 / ds.fps))
                    out.append(Finding("schema", "schema.timestamp_drift", WARN,
                                       f"timestamps drift from frame_index/fps by up to {drift.max() * 1000:.0f} ms (first > 1.5 frames at frame {k})",
                                       episode=ep.index, frames=(k, k), value=float(drift.max() * 1000)))
    out.extend(_key_swaps(ds))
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
    if [_strip(x) for x in sn] != [_strip(x) for x in an]:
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
    const_inf: dict[tuple[str, str], int] = {}
    for ep in ds.episodes:
        for feat, x in ep.signals.items():
            bad = ~np.isfinite(x)
            if bad.any() and len(x) > 1:
                # a channel that is the same +-Inf in every frame is a bound ("no limit"), not a reading
                ci = [c for c in np.nonzero(bad.all(axis=0))[0] if np.isinf(x[:, c]).all() and len(set(x[:, c])) == 1]
                for c in ci:
                    k = (feat, ep.names[feat][c])
                    const_inf[k] = const_inf.get(k, 0) + 1
                bad[:, ci] = False
            if bad.any():
                rows = np.nonzero(bad.any(axis=1))[0]
                cols = np.nonzero(bad.any(axis=0))[0]
                names = [ep.names[feat][c] for c in cols[:4]]
                kinds = []
                if np.isnan(x).any():
                    kinds.append("NaN")
                if np.isinf(x).any():
                    kinds.append("Inf")
                out.append(Finding("integrity", "integrity.nan_inf", ERROR,
                                   f"{'/'.join(kinds)} in {feat} ({int(bad.sum())} values over {len(rows)} frames; joints {', '.join(names)})",
                                   episode=ep.index, frames=(int(rows[0]), int(rows[-1])), joint=names[0],
                                   value=float(bad.sum())))
    if const_inf:
        names = sorted({n for _, n in const_inf})
        feats = sorted({f for f, _ in const_inf})
        out.append(Finding("integrity", "integrity.constant_inf", WARN,
                           f"{len(names)} channels of {', '.join(feats)} are +-Inf in every frame "
                           f"({', '.join(names[:4])}{', ...' if len(names) > 4 else ''}): a bound or 'no limit' setting "
                           f"stored next to the readings. Drop these channels before computing normalization stats, "
                           f"or mean/std become Inf/NaN", value=float(len(names))))
    return out


def check_frozen_encoder(ds: Dataset, ctx: Context) -> list[Finding]:
    """A joint reads exactly the same value for >= 1 s while its command moves."""
    out = []
    mats = [e.state for e in ds.episodes if e.state is not None and len(e.state)]
    D = max((m.shape[1] for m in mats), default=0)
    ext = [(min(float(np.nanmin(m[:, j])) for m in mats if m.shape[1] > j),
            max(float(np.nanmax(m[:, j])) for m in mats if m.shape[1] > j)) for j in range(D)]
    for ep in ds.episodes:
        S, A = ep.state, ep.action
        if S is None:
            continue
        sn = ep.names["observation.state"]
        min_run = max(10, int(round(1.0 * ep.fps)))
        sc = ctx.scales.get("observation.state", [])
        for j in range(S.shape[1]):
            if j >= len(sc):
                continue
            x = S[:, j]
            # stuck at exactly 0.0 where 0.0 is not a normal reading for this joint
            margin = 0.05 * max(sc[j].hi_nz - sc[j].lo_nz, 1e-9)
            if sc[j].lo_nz - margin > 0 or sc[j].hi_nz + margin < 0:
                for a, b in _runs(x == 0.0):
                    if A is not None and A.shape[1] == S.shape[1] and b - a + 1 >= min_run:
                        cmd = A[a: b + 1, j]
                        if np.nanmedian(np.abs(cmd)) <= margin:
                            continue  # commanded to 0 and reads 0 (a gripper closed all the way): normal
                    if b - a + 1 >= 0.95 * len(x):
                        out.append(Finding("integrity", "integrity.zero_episode", WARN,
                                           f"'{sn[j]}' reads exactly 0.0 for the whole episode, while other episodes read "
                                           f"{sc[j].lo_nz:.3g} to {sc[j].hi_nz:.3g}: this joint was not recorded here "
                                           f"(driver off or topic empty); drop the channel or the episode",
                                           episode=ep.index, frames=(a, b), joint=sn[j], value=float((b - a + 1) / ep.fps)))
                        break
                    if b - a + 1 >= min_run:
                        out.append(Finding("integrity", "integrity.stuck_zero", ERROR,
                                           f"'{sn[j]}' reads exactly 0.0 for {(b - a + 1) / ep.fps:.1f} s; its normal range is "
                                           f"{sc[j].lo_nz:.3g} to {sc[j].hi_nz:.3g}: dropped encoder recorded as 0.0",
                                           episode=ep.index, frames=(a, b), joint=sn[j], value=float((b - a + 1) / ep.fps)))
                        break
            still = np.concatenate([[False], np.diff(x) == 0])
            for a, b in _runs(still):
                a = max(a - 1, 0)
                if b - a + 1 < min_run:
                    continue
                if A is not None and A.shape[1] == S.shape[1] and not is_gripper(sn[j]):
                    cmd = A[a: b + 1, j]
                    # only count time AFTER the command has clearly left the frozen value,
                    # so normal servo start-up delay is not called a frozen encoder
                    away = np.abs(cmd - cmd[0]) > 0.05 * sc[j].range
                    if not away.any():
                        continue
                    c = a + int(np.argmax(away))
                    dur = b - c + 1
                    travel = float(np.nanmax(np.abs(A[c: b + 1, j] - x[a])))
                    if dur >= min_run and travel > 0.15 * sc[j].range and travel > 10 * max(sc[j].dabs_med, 1e-9):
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
                        out.append(Finding("integrity", "integrity.frozen_encoder", ERROR,
                                           f"'{sn[j]}' reads exactly {x[a]:g} for {dur / ep.fps:.1f} s after its command moved away "
                                           f"(up to {travel:.3g}, {100 * travel / sc[j].range:.0f}% of range): encoder frozen or dropped",
                                           episode=ep.index, frames=(c, b), joint=sn[j], value=travel))
                        break
    return out
