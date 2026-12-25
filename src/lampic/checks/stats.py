"""Check 3 (flat q01/q99, stale stats, unused channels) and check 4 (dead-band idle tails)."""

from __future__ import annotations

import dataclasses

import numpy as np

from ..context import Context, is_gripper, lone_motion, position_columns, travelling
from ..schema import ERROR, INFO, WARN, Dataset, Episode, Finding
from ._util import _runs, action_is_delta, model_input, paired_spaces
from .person import carried, person_data


def check_flat(ds: Dataset, ctx: Context) -> list[Finding]:
    out = []
    names0 = {}
    for ep in ds.episodes:
        for f, n in ep.names.items():
            names0.setdefault(f, n)
    dead = {(feat, j) for feat, scales in ctx.scales.items() for j, sc in enumerate(scales) if sc.hi - sc.lo <= 1e-9}
    for feat, st in ds.stats.items():
        if feat == "action" or feat.startswith(("action.", "observation.")):
            out += nonfinite_stats(feat, st, names0.get(feat, []), "stats.json")
    # stats.json: degenerate normalisation ranges (a joint that is constant in the data is reported once, below)
    for feat, st in ds.stats.items():
        if feat not in names0 or not model_input(ds, feat):
            continue
        nm = names0[feat]
        q01, q99 = st.get("q01"), st.get("q99")
        mn, mx, sd = st.get("min"), st.get("max"), st.get("std")
        for j in range(len(nm)):
            def g(a, _j=j):
                try:
                    return float(np.asarray(a).reshape(-1)[_j])
                except (IndexError, TypeError, ValueError):
                    return None
            if (feat, j) in dead:
                continue
            if q01 is not None and q99 is not None and g(q01) is not None:
                lo, hi = g(q01), g(q99)
                if abs(hi - lo) <= 1e-6 * max(1.0, abs(hi), abs(lo)):
                    out.append(Finding("flat", "flat.quantiles", WARN,
                                       f"stats.json {feat} '{nm[j]}' has q01 == q99 ({lo:g}): quantile normalisation divides by ~0",
                                       joint=nm[j], value=lo))
            if sd is not None and g(sd) is not None and g(sd) <= 1e-9:
                out.append(Finding("flat", "flat.zero_std", WARN,
                                   f"stats.json {feat} '{nm[j]}' has std 0: mean/std normalisation divides by 0",
                                   joint=nm[j]))
            if ctx.all_loaded and mn is not None and mx is not None and g(mn) is not None and feat in ctx.scales:
                vals = [ep.signals[feat][:, j] for ep in ds.episodes if feat in ep.signals and ep.signals[feat].shape[1] > j]
                if vals:
                    v = np.concatenate(vals)
                    v = v[np.isfinite(v)]
                    if len(v):
                        rng = max(g(mx) - g(mn), 1e-9)
                        if v.min() < g(mn) - 0.01 * rng or v.max() > g(mx) + 0.01 * rng:
                            out.append(Finding("flat", "flat.stale_stats", WARN,
                                               f"stats.json {feat} '{nm[j]}' range [{g(mn):g}, {g(mx):g}] does not cover the data [{v.min():g}, {v.max():g}]: stats are stale",
                                               joint=nm[j]))
    # data itself: joints that never move anywhere
    for feat, scales in ctx.scales.items():
        if feat.startswith(("next.", "complementary_info")) or feat in RL_BOOKKEEPING or not model_input(ds, feat):
            continue  # done/success/reward flags are not model inputs; constant 0 is normal when unused
        for j, s in enumerate(scales):
            if s.hi - s.lo <= 1e-9 and feat in names0 and j < len(names0[feat]):
                vals = [ep.signals[feat][:, j] for ep in ds.episodes
                        if feat in ep.signals and ep.signals[feat].ndim == 2 and ep.signals[feat].shape[1] > j]
                v = np.concatenate(vals) if vals else np.zeros(0)
                v = v[np.isfinite(v)]
                if len(v) and float(v.max() - v.min()) > 1e-9:
                    # p1..p99 is flat but the column does move (a velocity or torque reading that is
                    # constant while the robot waits): not dead, just rarely changing
                    at = float(np.mean(np.abs(v - s.lo) <= 1e-9))
                    out.append(Finding("flat", "flat.mostly_constant", INFO,
                                       f"{feat} '{names0[feat][j]}' sits at {s.lo:g} in {100 * at:.0f}% of frames and "
                                       f"changes only in the rest ({v.min():g}..{v.max():g})",
                                       joint=names0[feat][j], value=s.lo))
                    continue
                # Constant in EVERY loaded episode: almost always an unused or padding channel (a
                # format conversion pads state to a fixed width, or the robot has no such joint), not a
                # broken sensor. A sensor that dies mid-dataset still moves in the other episodes.
                # Hand check of public flags (Dec 2026): these were padding, so this is info, not a fault.
                out.append(Finding("flat", "flat.unused_channel", INFO,
                                   f"{feat} '{names0[feat][j]}' is constant {s.lo:g} in every loaded episode: "
                                   "an unused or padding channel, not a broken sensor",
                                   joint=names0[feat][j], value=s.lo))
                sd = np.asarray(ds.stats.get(feat, {}).get("std", []), dtype=float).reshape(-1)
                if j < len(sd) and sd[j] <= 1e-9:
                    # the real risk with an unused channel is normalisation, so that part stays a warning
                    out.append(Finding("flat", "flat.zero_std", WARN,
                                       f"stats.json {feat} '{names0[feat][j]}' has std 0 (unused channel, often padding "
                                       "from a format conversion). LeRobot divides by 1e-8: in float32 that gives 0 here, "
                                       "but in FP16 1e-8 rounds to 0 and the result is 0/0 = NaN, and any other value "
                                       "(a merged dataset, a different robot at deploy time) is multiplied by about 1e8. "
                                       "Drop the channel or set its std to 1",
                                       joint=names0[feat][j]))
    return out


def nonfinite_stats(feat: str, st: dict, names: list[str], where: str) -> list[Finding]:
    """Stats that are NaN or infinite, one finding per channel. Comparisons with NaN are always false, so the checks
    on their size would let them through."""
    bad: dict[int, list[str]] = {}
    for key in ("mean", "std", "min", "max", "q01", "q99"):
        try:
            x = np.asarray(st.get(key, []), dtype=float).reshape(-1)
        except (TypeError, ValueError):
            continue
        for j in np.nonzero(~np.isfinite(x))[0]:
            bad.setdefault(int(j), []).append(key)
    channel = {j: names[j] if j < len(names) else f"{feat}[{j}]" for j in bad}
    if len(bad) > 4:        # a whole table without numbers, such as the second person in a set with one: say it once
        alike: dict[tuple, np.ndarray] = {}
        for j, keys in bad.items():
            alike.setdefault(tuple(keys), np.zeros(max(bad) + 1, dtype=bool))[j] = True
        what = "; ".join(f"{', '.join(keys)} of channel " + ", ".join(f"{a}-{b}" if b > a else f"{a}" for a, b in _runs(at))
                         for keys, at in alike.items())
        return [Finding("flat", "flat.nonfinite_stats", ERROR,
                        f"{where} {feat} is NaN or infinite in {len(bad)} of its channels, counted from 0 ({what}): normalising with it "
                        f"turns these channels into NaN or 0 on every frame. Recompute the stats, or drop the channels if they hold "
                        f"no readings", joint=channel[min(bad)], value=float(len(bad)))]
    return [Finding("flat", "flat.nonfinite_stats", ERROR,
                    f"{where} {feat} '{channel[j]}' has a {', '.join(keys)} that is NaN or infinite: normalising with it "
                    f"turns this channel into NaN or 0 on every frame. Recompute the stats", joint=channel[j])
            for j, keys in bad.items()]


RL_BOOKKEEPING = {"discrete_penalty", "reward", "done", "success", "is_terminal", "is_first", "is_last"}


def _at_rest(ep: Episode, ctx: Context, travels: dict[str, np.ndarray], end: bool, tol: float = 0.02) -> int:
    """How many frames at the start (END: at the end) every joint stays within TOL of its range from where it rests. An arm
    that creeps by a few thousandths of a radian per frame passes the test of steps, but over seconds it goes somewhere."""
    feat = "observation.state" if ep.state is not None else "action"
    x, sc = ctx.readings(ep, feat), ctx.scales.get(feat, [])
    w = min(len(travels.get(feat, ())), x.shape[1])
    cols = np.nonzero(travels[feat][:w] & position_columns(ep.names.get(feat), x.shape[1])[:w])[0] if w else []
    if not len(cols):
        return len(x)
    k = max(1, int(round(0.2 * ep.fps)))        # a mean over 0.2 s, so one wrong reading does not end the rest
    y = np.pad(x[:, cols], ((k // 2, k - 1 - k // 2), (0, 0)), mode="edge")
    y = np.lib.stride_tricks.sliding_window_view(y, k, axis=0).mean(axis=-1)
    y = y[::-1] if end else y
    first = y[np.argmax(np.isfinite(y), axis=0), np.arange(y.shape[1])]     # where it rests, also when the first readings are missing
    away = (np.abs(y - first) > tol * np.array([sc[j].range for j in cols])).any(axis=1)
    # leaving and coming back within half a second is a wrong reading or a twitch
    return next((a for a, b in _runs(away) if b - a + 1 >= 0.5 * ep.fps or b == len(away) - 1), len(x))


def _extent(ep: Episode, ctx: Context, travels: dict[str, np.ndarray]) -> float:
    """How far the busiest joint goes in this episode, as a share of its range. A jump in one row is not a way it went."""
    feat = "observation.state" if ep.state is not None else "action"
    x, sc = ctx.readings(ep, feat), ctx.scales.get(feat, [])
    if x is None or len(x) < 2:
        return 0.0
    w = min(len(travels.get(feat, ())), x.shape[1])
    cols = np.nonzero(travels[feat][:w] & position_columns(ep.names.get(feat), x.shape[1])[:w])[0] if w else []
    far = []
    for j in cols:
        d = np.diff(x[np.isfinite(x[:, j]), j])
        d = d[np.abs(d) <= max(10 * sc[j].dabs_p99, 0.1 * sc[j].range)]
        far.append(np.ptp(np.cumsum(d)) / sc[j].range if len(d) else 0.0)
    return float(max(far, default=0.0))


def _ignored(ep: Episode, ctx: Context, travels: dict[str, np.ndarray]) -> tuple[int, float, float] | None:
    """A robot that stands still for the whole episode while its command goes somewhere: which joint is told to go furthest,
    how far, and how far the busiest joint went, as a share of its range. None when any joint moves, a gripper included."""
    S, A = ctx.readings(ep, "observation.state"), ctx.readings(ep, "action")
    sc, ac = ctx.scales.get("observation.state", []), ctx.scales.get("action", [])
    if S is None or A is None or S.shape != A.shape or not len(sc) == len(ac) == S.shape[1]:
        return None
    names = ep.names.get("observation.state")
    cols = np.nonzero(travels["observation.state"] & position_columns(names, S.shape[1]))[0]
    arm = [j for j in cols if ac[j].range > 0 and not (names and is_gripper(str(names[j])))]
    if not arm or not np.isfinite(S[:, cols]).all() or not np.isfinite(A[:, arm]).all():
        return None     # what is missing may have been the movement
    # an open-or-closed gripper that snaps shut in one row doesn't travel, and the robot did something all the same
    hands = [j for j in range(S.shape[1]) if names and sc[j].range > 0 and is_gripper(str(names[j]))]
    went = max(float(np.ptp(S[np.isfinite(S[:, j]), j])) / sc[j].range for j in {*cols, *hands} if np.isfinite(S[:, j]).any())
    told = np.abs(A[:, arm] - A[0, arm]) / np.array([ac[j].range for j in arm])
    j = int(np.argmax(told.max(axis=0)))
    # a robot that follows, however late, gets further than this. The command must stay away for a moment: one wrong row is no order
    if went >= 0.01 or told[:, j].max() < max(0.015, 4 * went) or np.sum(told[:, j] >= 0.01) < max(3, 0.2 * ep.fps):
        return None
    asked = float(np.abs(A[:, arm[j]] - A[0, arm[j]]).max())
    if np.ptp(S[:, arm[j]]) >= 0.5 * asked:
        return None     # a small order that the joint did carry out
    return arm[j], asked, went


def check_idle(ds: Dataset, ctx: Context, deadband: float = 0.05, min_tail_s: float = 2.0,
               min_tail_frac: float = 0.25, max_idle_share: float = 0.5) -> list[Finding]:
    out = []
    person = person_data(ds)
    n_idle = n_all = 0
    travels = {f: travelling(ds, ctx, f) for f in ("observation.state", "action") if f in ctx.scales}
    first = next((e for e in ds.episodes if e.state is not None and e.action is not None), None)
    obeys = (first is not None and not person and not action_is_delta(ds)
             and paired_spaces(first.names.get("observation.state") or [], first.names.get("action") or []))
    for ep in ds.episodes:
        m = ctx.motion.get(ep.index)
        if m is None or ep.length < 5 or (ep.state is None and ep.action is None):
            continue  # no joint data to judge motion from: say nothing rather than "still"
        # also count commanded motion, so a robot waiting on a slow command is not "idle"
        if ep.action is not None and "action" in ctx.scales:
            d = np.abs(np.diff(ctx.readings(ep, "action"), axis=0))
            norm = np.array([max(s.step, 1e-9) for s in ctx.scales["action"]])[: d.shape[1]]
            ma = np.concatenate([[0.0], ctx.mean_seen(np.nan_to_num(np.minimum(d / norm, 10.0), nan=0), ep, "action")])
            m = np.maximum(m, ma)
        # smooth over ~0.2 s so a single quiet frame mid-motion is not idle
        k = max(1, int(round(0.2 * ep.fps)))
        ms = np.convolve(m, np.ones(k) / k)[(k - 1) // 2:][:len(m)]
        idle = (ms < deadband) & ~ctx.unseen(ep)   # nothing found in view is not "standing still"
        moving = carried(ep) if person else None
        if moving is not None:
            idle &= ~moving   # the state holds only how far the grippers are open: where they go is in other columns
        base = getattr(ctx, "base", {}).get(ep.index)
        if base is not None and len(base) == len(idle):
            idle &= ~base   # a mobile base driving (constant velocity command) is not waiting
        idle &= ~lone_motion(ep, ctx, travels, deadband)   # one joint moving on its own, which the mean over many joints hides
        n = ep.length
        frac_idle = float(idle.mean())
        n_idle += int(idle.sum())
        n_all += len(idle)
        moving_s = float((~idle).sum()) / ep.fps
        slow = ctx.busy.get(ep.index)
        if frac_idle > 0.9 and moving_s < 2.0 and slow is not None and float(np.mean(slow)) > 0.5:
            out.append(Finding("idle", "idle.slow", WARN,
                               "robot moves here, but many times slower than in the rest of the dataset: a policy trained "
                               "on both learns two speeds for one move", episode=ep.index, value=float(np.mean(slow))))
            continue
        told_nothing = ep.action is not None and ep.state is not None and not (ep.action != ep.action[0]).any()   # what moved was drift
        if frac_idle > 0.9 and moving_s < 2.0 and (told_nothing or not (moving_s >= 1.0 and _extent(ep, ctx, travels) >= 0.25)):
            # one short reach at the end of a long wait is a task. Takes in which nothing happened go under 1% of the range
            out.append(Finding("idle", "idle.dead_episode", ERROR,
                               f"robot is still for {100 * frac_idle:.0f}% of the episode: nothing was demonstrated",
                               episode=ep.index, value=frac_idle))
            continue
        lost = _ignored(ep, ctx, travels) if obeys and not (base is not None and np.any(base)) else None
        if lost:
            j, far, went = lost
            name = (ep.names.get("observation.state") or [])[j: j + 1]
            out.append(Finding("idle", "idle.command_ignored", WARN,
                               f"the robot never moves in this episode, although its command does: '{name[0] if name else j}' is told to go "
                               f"{far:.3g} from where it started, and no joint moves more than {100 * went:.1f}% of its range. Look at "
                               f"the video: when the robot stands still there too, it was stopped or in a fault, and the episode shows nothing. "
                               f"Leave it out then",
                               episode=ep.index, joint=name[0] if name else None, value=far))
            continue
        if frac_idle > 0.9:
            # long episodes where the robot waits between short moves (a policy thinking, an operator
            # pausing): there IS a demonstration, it is just mostly waiting. Say so; don't quarantine.
            long = f"{n / ep.fps / 60:.1f}-minute" if n / ep.fps >= 60 else f"{n / ep.fps:.0f}-second"
            out.append(Finding("idle", "idle.mostly_still", WARN,
                               f"robot moves for only {moving_s:.0f} s of this {long} episode "
                               f"({100 * frac_idle:.0f}% waiting): trim the waits before training, or the policy "
                               f"mostly learns to stand still",
                               episode=ep.index, value=frac_idle))
            continue
        lead = int(np.argmax(~idle)) if (~idle).any() else n
        trail = int(np.argmax(~idle[::-1])) if (~idle).any() else n
        # still by where it is, not only by its steps. An arm that sags under a command that rests is waiting too
        told = [ep] if ep.action is None or ep.state is None else [ep, dataclasses.replace(ep, signals={"action": ep.action})]
        lead, trail = (min(L, max(_at_rest(e, ctx, travels, end) for e in told)) for L, end in ((lead, False), (trail, True)))
        for name, L, rng in (("leading", lead, (0, lead - 1)), ("trailing", trail, (n - trail, n - 1))):
            secs = L / ep.fps
            if L > 0 and (secs >= min_tail_s or (L / n >= min_tail_frac and secs >= 0.5)):
                out.append(Finding("idle", f"idle.{name}", WARN,
                                   f"robot and command still for the {'first' if name == 'leading' else 'last'} {secs:.1f} s "
                                   f"({100 * L / n:.0f}% of the episode): trim it, or the policy learns to wait",
                                   episode=ep.index, frames=rng, value=float(secs)))
    if n_all:
        share = n_idle / n_all
        warn = share > max_idle_share
        out.append(Finding("idle", "idle.share", WARN if warn else INFO,
                           f"{100 * share:.0f}% of all frames show neither robot nor command moving"
                           + (f" (more than {100 * max_idle_share:.0f}%): a policy trained on this mostly sees "
                              f"'stay still' and can learn to output near-zero actions. Trim idle stretches "
                              f"(`lampic export` drops quarantined episodes) or weight moving frames"
                              if warn else ""), value=share))
    return out


_INDEX_KEYS = {"timestamp", "frame_index", "episode_index", "index", "task_index"}
_STAT_KEYS = ("mean", "std", "min", "max", "q01", "q99")


def check_stats_file(ds: Dataset, ctx: Context) -> list[Finding]:
    """meta/stats.json against info.json and the data: missing features or keys, stats computed on
    other data (a superset/subset of episodes, or before an edit), and gaps in episode numbering."""
    out: list[Finding] = []
    if ds.fmt != "lerobot":
        return out
    feats = {k: v for k, v in (ds.features or {}).items()
             if isinstance(v, dict) and k not in _INDEX_KEYS and v.get("dtype") not in ("string", "bool", "language", "dict", "struct")}
    if any(f.code == "flat.stats_skipped" for f in ds.load_findings):
        return out
    if feats and not ds.stats:
        out.append(Finding("flat", "flat.no_stats", WARN,
                           "no meta/stats.json (or meta/episodes_stats.jsonl for v2.1): normalisation has nothing to use (run the dataset's stats step "
                           "or `lampic export`, which writes fresh stats)"))
    have = {k for k in _STAT_KEYS if any(k in st for st in ds.stats.values())}
    for k, v in feats.items():
        visual = v.get("dtype") in ("video", "image")
        key = k == "action" or (k.startswith("observation.") and not visual)
        if not ds.stats:
            break
        if k not in ds.stats:
            if not key:
                continue  # telemetry/bookkeeping columns are never normalised: no stats needed
            out.append(Finding("flat", "flat.missing_stats", ERROR if key else WARN,
                               f"'{k}' is in info.json but has no entry in stats.json: it cannot be normalised "
                               f"(typical after adding or modifying a feature)", joint=k))
            continue
        miss = [s for s in _STAT_KEYS if s in have and s not in ds.stats[k]]
        if miss and not visual:
            out.append(Finding("flat", "flat.missing_stats", WARN,
                               f"stats.json '{k}' lacks {', '.join(miss)} that other features have: a policy "
                               f"using {'quantile' if 'q01' in miss or 'q99' in miss else 'that'} normalisation "
                               f"on it will fail or fall back"
                               + (" (LeRobot pi0.5 stops with a ValueError at startup)" if "q01" in miss else ""),
                               joint=k))
    # stats computed on other data than what is here
    if ctx.all_loaded:
        for feat in ("observation.state", "action"):
            st = ds.stats.get(feat) or {}
            mu, sd = st.get("mean"), st.get("std")
            vals = [e.signals[feat] for e in ds.episodes if feat in e.signals]
            if mu is None or sd is None or not vals:
                continue
            X = np.concatenate(vals)
            mu, sd = np.asarray(mu, float).reshape(-1), np.asarray(sd, float).reshape(-1)
            if X.shape[1] != len(mu) or len(sd) != len(mu):
                continue
            dm, ds_ = np.nanmean(X, 0), np.nanstd(X, 0)
            names = (ds.episodes[0].names.get(feat) or [str(i) for i in range(len(mu))])
            bad = []
            for j in range(len(mu)):
                if ds_[j] <= 1e-9 or not (np.isfinite(mu[j]) and np.isfinite(sd[j])):
                    continue
                # LeRobot computes std in float32 as sqrt(E[x^2] - E[x]^2): on a joint that barely moves
                # around a large value (std 0.001 at 1.5 rad) that cancellation alone is off by ~1e-3,
                # so the file looks "computed on other data" when it was not
                f32 = 4.0 * np.sqrt(np.finfo(np.float32).eps) * max(abs(mu[j]), abs(dm[j]))
                off_mean = abs(mu[j] - dm[j]) > 0.25 * ds_[j] + f32
                off_std = not (0.67 < (sd[j] + 1e-12) / ds_[j] < 1.5) and abs(sd[j] - ds_[j]) > f32
                if off_mean or off_std:
                    bad.append(f"{names[j]} (stats mean {mu[j]:.4g} std {sd[j]:.4g}, data mean {dm[j]:.4g} std {ds_[j]:.4g})")
            if bad:
                out.append(Finding("flat", "flat.stats_mismatch", WARN,
                                   f"stats.json {feat} does not match the episodes here for {len(bad)} joint(s): "
                                   f"{'; '.join(bad[:3])}{' ...' if len(bad) > 3 else ''}. It was computed on other data "
                                   f"(more or fewer episodes, or before an edit), so the policy is normalised for data it "
                                   f"never sees. Recompute stats (`lampic export` does)", joint=feat, value=float(len(bad))))
        idx = sorted(getattr(ctx, "all_indices", None) or [e.index for e in ds.episodes])
        if idx and idx != list(range(idx[0], idx[0] + len(idx))):
            gaps = sorted(set(range(idx[0], idx[-1] + 1)) - set(idx))
            out.append(Finding("schema", "schema.episode_gap", WARN,
                               f"episode numbers skip {len(gaps)} value(s) (e.g. {', '.join(map(str, gaps[:5]))}): "
                               f"episodes were deleted or split without renumbering, which breaks loaders that "
                               f"assume 0..N-1", value=float(len(gaps))))
    return out
