"""Gripper convention: which way is "closed", and does every episode (and the target model) agree?

Nothing in a LeRobot or MCAP file says whether a bigger gripper number means more open or more
closed, and model codebases disagree (see CONVENTIONS). Getting it backwards trains a policy that
opens when it should grasp, and nothing crashes.

We read the direction from physics instead of labels. When the gripper closes on an object, the
follower stops early while the command (leader arm / teleop target) keeps squeezing. Opening is
never blocked. So in frames where the measured gripper is standing still but the command is far
from it, the command points in the closing direction. On the public SO-100, SO-101 and ALOHA
datasets this vote is unanimous in every episode.

Checks:
  gripper.convention        info   which way closes, and how many episodes voted
  gripper.polarity_flip     error  an episode whose gripper closes the other way (state AND command
                                   flipped, e.g. a batch recorded with another driver or merged from
                                   another dataset). sign.inverted already covers command-only flips.
  gripper.scale_mixed       error  an episode whose gripper span is >10x off the dataset's (0..1 vs 0..100)
  gripper.convention_mismatch  error  with --target: dataset closes the opposite way to the model
  gripper.range_mismatch    warn   with --target: values are outside the range the model expects
  gripper.unused            info   an episode where the gripper command never moves (narrow span, not a scale mix-up)
  gripper.unknown           info   no command stream or no grasp seen, so the direction is not known
  gripper.not_found         warn   a joint named with --gripper that the dataset does not have
  gripper.overload          warn   dataset: episodes where the command keeps squeezing well past a gripper
                                   that has stopped on an object for seconds; a policy learns that
                                   overload command and can overheat or strip the servo
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..context import Context, is_gripper
from ..schema import ERROR, INFO, WARN, Dataset, Finding
from ._util import _corr, _strip, discrete_channel, gripper_like_channels


@dataclass(frozen=True)
class Convention:
    label: str
    higher_is_open: bool
    lo: float
    hi: float
    source: str


# Each entry was read from the model's own source code (Dec 2026), not from blog posts.
CONVENTIONS: dict[str, Convention] = {
    "openvla": Convention(
        "OpenVLA / Open X-Embodiment RLDS", True, 0.0, 1.0,
        "openvla prismatic/vla/datasets/rlds/utils/data_utils.py rel2abs_gripper_actions: '0 = closed; 1 = open'"),
    "libero": Convention(
        "LIBERO / robosuite env action", False, -1.0, 1.0,
        "openvla experiments/robot/robot_utils.py invert_gripper_action: '-1 = open, +1 = close'"),
    "droid": Convention(
        "DROID gripper_position (OpenPI pi0-DROID)", False, 0.0, 1.0,
        "openvla rlds/oxe/utils/droid_utils.py flips it with 1 - gripper_position to get 1 = open; "
        "openpi examples/droid/main.py binarizes > 0.5 to 1"),
    "openpi-aloha": Convention(
        "OpenPI ALOHA (adapt_to_pi)", True, 0.0, 1.0,
        "openpi src/openpi/policies/aloha_policy.py _gripper_to_angular maps [0,1] onto "
        "PUPPET_GRIPPER_POSITION_CLOSE 0.01844 .. OPEN 0.05800 (act/constants.py)"),
}


# Other names people type for the same conventions. Plain "openpi" is ambiguous on purpose:
# OpenPI ships different gripper conventions per robot (ALOHA, DROID, LIBERO).
TARGET_ALIASES = {
    "openpi-aloha": "openpi-aloha", "pi0-aloha": "openpi-aloha", "pi05-aloha": "openpi-aloha", "aloha": "openpi-aloha",
    "openpi-droid": "droid", "pi0-droid": "droid", "pi05-droid": "droid", "droid": "droid",
    "openpi-libero": "libero", "pi0-libero": "libero", "pi05-libero": "libero", "libero": "libero",
    "openvla": "openvla", "oxe": "openvla", "open-x": "openvla", "rlds": "openvla",
}


def resolve_target(name: str) -> str:
    key = name.strip().lower().replace("_", "-").replace("π", "pi")
    if key in TARGET_ALIASES:
        return TARGET_ALIASES[key]
    if key in ("openpi", "pi0", "pi05", "pi0.5"):
        raise ValueError(f"--target {name} is ambiguous: OpenPI uses a different gripper convention per robot. "
                         "Use openpi-aloha, openpi-droid or openpi-libero")
    raise ValueError(f"unknown --target {name!r}; choose from openvla, libero, droid, openpi-aloha "
                     "(also accepted: openpi-droid, openpi-libero, pi0-aloha, oxe)")


# A gripper that stays within this share of its usual range for nearly all of an episode was not used there (the idle
# arm of a two-arm robot). What is left is encoder noise, which says nothing about the way it closes.
NOT_USED = 0.05


@dataclass
class Vote:
    episode: int
    closing: int        # +1: value increases when closing, -1: decreases
    frames: int         # stalled frames that voted
    agree: float        # share of those frames pointing the same way
    strength: float     # median |command - measured| / span on those frames
    at_end: float = 0.0  # share of those frames where the gripper sits at its own travel limit in
                         # the voted closing direction (an end stop, not an object)
    where: float = 0.0   # median position of the gripper on those frames


def _vote(x: np.ndarray, u: np.ndarray, span: float, travel: tuple[float, float] | None = None) -> Vote | None:
    """TRAVEL: the ends that the command U was mapped onto. Jaws that stand at one end and are told to go to the other
    haven't started yet. When every object stops them at the same place, that is all there is to see, and it points the
    wrong way."""
    ok = np.isfinite(x) & np.isfinite(u)
    if ok.sum() < 20 or span <= 0:
        return None
    x, u = x[ok], u[ok]
    still = np.abs(np.gradient(x)) < 0.01 * span
    err = (u - x) / span
    m = still & (np.abs(err) > 0.05)
    if travel:
        near = 0.1 * (travel[1] - travel[0])
        m &= ~((err > 0) & (x <= travel[0] + near) | (err < 0) & (x >= travel[1] - near))
        # Jaws that opened as far as they do in this episode, a little less than in another one, are not squeezing.
        own = 0.05 * span
        m &= ~((np.abs(err) < 0.2) & ((err > 0) & (x >= np.max(x) - own) | (err < 0) & (x <= np.min(x) + own)))
    if m.sum() < 5:
        return None
    e = err[m]
    d = 1 if np.median(e) > 0 else -1
    end = float(np.nanmax(x)) if d > 0 else float(np.nanmin(x))
    at_end = float(np.mean(np.abs(x[m] - end) <= 0.05 * span))
    return Vote(-1, d, int(m.sum()), float(np.mean(np.sign(e) == d)), float(np.median(np.abs(e))), at_end, float(np.median(x[m])))


def _conversion(eps: list, j: int, ja: int, span: float) -> tuple[float, float, int] | None:
    """(scale, offset, rows of delay) that turn the command into the reading, for a command on a scale of its own. Jaws that
    move are not held up by anything, so while they move the two must lie on one line, in every episode that shows it."""
    if span <= 0:
        return None
    eps = eps[::max(1, len(eps) // 60)]          # plenty to see it
    best = None
    for lag in range(16):
        us, xs, who = [], [], []
        for n, e in enumerate(eps):
            if e.action is None or len(e.state) < 20 + lag:
                continue
            x, u = e.state[lag:, j], e.action[:len(e.action) - lag, ja]
            moves = np.abs(np.gradient(x)) >= 0.01 * span
            # a row beside a stop is half still
            moves[1:-1] &= moves[:-2] & moves[2:]
            moves &= np.isfinite(x) & np.isfinite(u)
            us.append(u[moves])
            xs.append(x[moves])
            who.append(np.full(int(moves.sum()), n))
        if not us or len(us := np.concatenate(us)) < 30 or np.ptp(us) <= 0:
            continue
        xs, who = np.concatenate(xs), np.concatenate(who)
        a, b = np.polyfit(us, xs, 1)
        for _ in range(3):          # without the rows that lie far off
            off = np.abs(a * us + b - xs)
            near = off <= max(3 * float(np.median(off)), 0.005 * span)
            if near.sum() < 30 or np.ptp(us[near]) <= 0:
                break
            a, b = np.polyfit(us[near], xs[near], 1)
        off = np.abs(a * us + b - xs) <= 0.03 * span
        share = float(off.mean())
        if best is None or share > best[0]:
            best = (share, float(a), float(b), lag, float(np.ptp(xs[off])) if off.any() else 0.0, len(np.unique(who[off])))
    if best is None or best[0] < 0.9 or best[4] < 0.5 * span or best[5] < 3:
        return None
    return best[1], best[2], best[3]


def _fix(conv: Convention, lo: float, hi: float, flip: bool) -> str:
    """Formula that maps the dataset's gripper onto the target's range and direction."""
    span = conv.hi - conv.lo
    shift = f"x - {lo:.4g}" if lo >= 0 else f"x + {-lo:.4g}"
    scale = f"({shift}) / {hi - lo:.4g}"
    if span != 1:
        scale += f" * {span:g}"
    if flip:
        return f"x -> {conv.hi:g} - {scale}"
    return f"x -> {scale}" if conv.lo == 0 else f"x -> {conv.lo:g} + {scale}"


# Known layouts whose joints are often unnamed (motor_0 ... motor_13).
LAYOUTS = {"aloha": (14, [6, 13]), "koch": (6, [5])}
# Layouts where state and action differ (end-effector deltas plus a gripper command):
# key in robot type or path -> (state dim, state gripper index, action dim, action gripper index)
SPLIT_LAYOUTS = {"libero": (8, 6, 7, 6)}


def gripper_joints(ds: Dataset, names: list[str], explicit: list[str] | None = None) -> list[int]:
    explicit = explicit or ds.grippers
    if explicit:
        return [i for i, n in enumerate(names) if n in explicit or str(i) in explicit]
    named = [i for i, n in enumerate(names) if is_gripper(n)]
    if named:
        return named
    rt = f"{ds.robot_type or ''} {ds.root or ''}".lower()
    for key, (dim, idx) in LAYOUTS.items():
        if key in rt and len(names) == dim:
            return idx
    for key, (sd, si, _ad, _ai) in SPLIT_LAYOUTS.items():
        if key in rt and len(names) == sd:
            return [si]
    inferred = sorted(j for j in gripper_like_channels(ds, "observation.state") if j < len(names))
    if inferred:
        return inferred
    return []


def _action_index(ds: Dataset, j: int, sn: list[str], an: list[str]) -> int | None:
    """Which action channel commands state gripper j."""
    if len(sn) == len(an) and _strip(sn[j]) == _strip(an[j]):
        return j
    hits = [k for k, n in enumerate(an) if _strip(n) == _strip(sn[j])]
    if len(hits) == 1:
        return hits[0]
    if len(sn) == len(an):
        return j
    rt = f"{ds.robot_type or ''} {ds.root or ''}".lower()
    for key, (sd, si, ad, ai) in SPLIT_LAYOUTS.items():
        if key in rt and len(sn) == sd and len(an) == ad and j == si:
            return ai
    named = [k for k, n in enumerate(an) if is_gripper(n)]
    return named[0] if len(named) == 1 else None


def infer(ds: Dataset, ctx: Context, explicit: list[str] | None = None) -> dict[str, dict]:
    """Per gripper joint: votes, dataset direction, span. Used by the check and by the report.

    "closing" is reported for the ACTION channel (what a model learns to output). When the command
    is in other units than the measured gripper (LIBERO: a -1/+1 command against finger positions in
    metres), the command is first mapped onto the measured range, keeping its direction."""
    res: dict[str, dict] = {}
    eps = [e for e in ds.episodes if e.state is not None and e.length > 20]
    if not eps:
        return res
    names = eps[0].names.get("observation.state") or []
    anames = eps[0].names.get("action") or []
    sc = ctx.scales.get("observation.state", [])
    asc = ctx.scales.get("action", [])
    used: set[int] = set()
    named_or_layout = bool(explicit) or any(is_gripper(n) for n in names)
    if not named_or_layout:
        rt = f"{ds.robot_type or ''} {ds.root or ''}".lower()
        named_or_layout = any(k in rt and len(names) == dim for k, (dim, _) in LAYOUTS.items()) or any(
            k in rt and len(names) == sd for k, (sd, _, _, _) in SPLIT_LAYOUTS.items()
        )
    inferred_set = set() if named_or_layout else gripper_like_channels(ds, "observation.state")
    for j in gripper_joints(ds, names, explicit):
        name = names[j]
        if j >= len(sc):
            continue
        ja = _action_index(ds, j, names, anames) if anames else None
        if ja is not None and ja in used:
            continue  # second finger of the same gripper: one command, report it once
        if ja is not None:
            used.add(ja)
        same_units = False
        if ja is not None and ja < len(asc):
            # same units when the command and the measurement cover about the same range
            # (DROID: both 0..1); LIBERO's -1/+1 command against finger metres is not
            xs_lo, xs_hi, us_lo, us_hi = sc[j].lo, sc[j].hi, asc[ja].lo, asc[ja].hi
            w = max(xs_hi - xs_lo, us_hi - us_lo, 1e-9)
            same_units = (abs(xs_lo - us_lo) < 0.5 * w and abs(xs_hi - us_hi) < 0.5 * w
                          and 0.33 < (us_hi - us_lo + 1e-12) / (xs_hi - xs_lo + 1e-12) < 3)
        votes: list[Vote] = []
        spans: dict[int, tuple[float, float]] = {}
        cmd_spans: dict[int, tuple[float, float]] = {}
        sign, guess = 1, False
        if ja is not None and not same_units:
            xs = np.concatenate([e.state[:, j] for e in eps if e.action is not None])
            us = np.concatenate([e.action[:, ja] for e in eps if e.action is not None])
            c = _corr(us, xs)
            sign = -1 if np.isfinite(c) and c < 0 else 1
            # A command that is only open or closed marks the ends of the travel. One that takes every position is on a
            # scale of its own, and where a position of the one lies on the other is a guess. Jaws that rest half way,
            # right where the command wants them, then look like jaws that squeeze: no direction is read from it.
            guess = not discrete_channel(us)
        seen = [x[np.isfinite(x)] for x in (e.state[:, j] for e in eps)]
        ranges = [float(np.ptp(x)) for x in seen if len(x)]
        travel = float(np.median(ranges)) if ranges else 0.0      # the median: one bad episode must not move it
        line = _conversion(eps, j, ja, sc[j].hi - sc[j].lo) if guess and ja is not None else None
        guess = guess and line is None
        for e, fx in zip(eps, seen, strict=True):
            x = e.state[:, j]
            if len(fx) < 20:
                continue
            spans[e.index] = (float(np.percentile(fx, 2)), float(np.percentile(fx, 98)))
            a = e.action
            if a is not None and ja is not None and ja < a.shape[1]:
                fu = a[:, ja][np.isfinite(a[:, ja])]
                if len(fu):
                    moved = float(np.mean(np.abs(np.diff(fu)) > 1e-9)) if len(fu) > 1 else 0.0
                    cmd_spans[e.index] = (float(fu.min()), float(fu.max()), moved)
            if a is None or ja is None or ja >= a.shape[1]:
                continue
            u = a[:, ja]
            lo, hi = spans[e.index]
            ends = None
            if hi - lo < NOT_USED * min(travel, float(np.ptp(fx))):
                continue
            if same_units:
                # a command-only flip is sign.inverted's job; its stall votes would be noise here
                if np.nanstd(u) > 0 and np.nanstd(x) > 0 and _corr(u, x) < 0:
                    continue
            else:
                ulo, uhi = float(np.nanmin(u)), float(np.nanmax(u))
                if line and uhi > ulo and hi > lo:
                    scale, offset, lag = line
                    x, u = x[lag:], scale * u[:len(u) - lag] + offset
                    # at the ends of the travel the jaws stop by themselves
                    end = 0.05 * (sc[j].hi - sc[j].lo)
                    u = np.where((u > x) & (x >= sc[j].hi - end) | (u < x) & (x <= sc[j].lo + end), x, u)
                    v = _vote(x, u, hi - lo)
                    if v:
                        v.episode = e.index
                        votes.append(v)
                    continue
                if guess or uhi - ulo <= max(1e-9, 0.1 * (asc[ja].hi - asc[ja].lo)) or hi - lo <= 1e-9:
                    continue            # or nobody asked it to grasp
                f = (u - ulo) / (uhi - ulo)
                # Open and closed are the ends of the travel that the whole dataset shows. The ends of one episode are not
                # the same: with something between the jaws it never sees them closed, and then a grasp looks like no grasp.
                # An episode on another scale can't be measured with the others.
                whole = sc[j].hi - sc[j].lo
                if lo >= sc[j].lo - 0.05 * whole and hi <= sc[j].hi + 0.05 * whole and hi - lo > 0.2 * whole:
                    ends = (sc[j].lo, sc[j].hi)
                else:
                    ends = (lo, hi)
                u = ends[0] + (f if sign > 0 else 1 - f) * (ends[1] - ends[0])
            v = _vote(x, u, hi - lo, ends)
            if v:
                v.episode = e.index
                votes.append(v)
        strong = [v for v in votes if v.agree >= 0.7]
        up = sum(1 for v in strong if v.closing > 0)
        down = len(strong) - up
        direction = 0
        if len(strong) >= 3 and max(up, down) >= 0.8 * len(strong):
            direction = 1 if up > down else -1
        if ja is not None and ja < len(asc):
            alo, ahi = asc[ja].lo, asc[ja].hi
        else:
            alo, ahi = sc[j].lo, sc[j].hi
        res[name] = {"joint": j, "action_joint": ja, "same_units": same_units, "votes": votes,
                     "closing": direction * sign, "state_closing": direction, "up": up, "down": down,
                     "guess": guess, "spans": spans, "cmd_spans": cmd_spans, "lo": alo, "hi": ahi, "inferred": j in inferred_set,
                     "action_name": anames[ja] if ja is not None and ja < len(anames) else name}
    return res


def _overload(ds: Dataset, name: str, j: int, closing: int, spans: dict, gap_min: float,
              min_s: float, ja: int | None = None) -> list[Finding]:
    """Blocked squeezes: the gripper has stopped (on an object) while the command sits well past it
    in the closing direction, for at least min_s seconds in one stretch."""
    hits: list[tuple[int, float, float]] = []
    n = 0
    widths = [h - l for l, h in spans.values() if h - l > 0]
    typical = float(np.median(widths)) if widths else 0.0
    # the gripper's full travel over the dataset: an episode that only closes part-way (a big object)
    # has a small span of its own, and the gap to the command would look huge against it
    full = (max(h for _, h in spans.values()) - min(l for l, _ in spans.values())) if spans else 0.0
    for e in ds.episodes:
        ja = j if ja is None else ja
        if e.state is None or e.action is None or ja >= e.action.shape[1] or e.index not in spans:
            continue
        lo, hi = spans[e.index]
        span = hi - lo
        if typical > 0 and span < 0.1 * typical:
            continue  # gripper barely used here: a tiny span would turn sensor jitter into "squeezing"
        x, u = e.state[:, j], e.action[:, ja]
        if span <= 0 or len(x) < 20:
            continue
        n += 1
        still = np.abs(np.gradient(x)) < 0.01 * span
        push = closing * (u - x) / max(span, full)
        blocked = still & (push > gap_min)
        # longest run, bridging single-frame gaps
        best, cur, miss, best_end = 0, 0, 0, 0
        for i, b in enumerate(blocked):
            if b:
                cur += 1 + miss
                miss = 0
            elif cur and miss == 0:
                miss = 1
                continue
            else:
                cur, miss = 0, 0
            if cur > best:
                best, best_end = cur, i
        dur = best / e.fps
        if dur >= min_s:
            seg = slice(best_end - best + 1, best_end + 1)
            hits.append((e.index, dur, float(np.median(push[seg]))))
    if not hits:
        return []
    hits.sort(key=lambda h: -h[1])
    worst = ", ".join(f"ep {k} {d:.1f} s at {100 * g:.0f}%" for k, d, g in hits[:5])
    return [Finding("gripper", "gripper.overload", WARN,
                    f"gripper '{name}': in {len(hits)} of {n} episodes the command keeps squeezing past a gripper that "
                    f"has stopped on something for {min_s:g} s or more (worst: {worst} of its range past the jaws; an "
                    f"ordinary teleop grasp sits around 15-25%). "
                    f"A policy copies that command and holds the servo at stall. Fix: clip the gripper action to the "
                    f"measured position plus a small margin while it is stalled",
                    joint=name, value=len(hits) / max(n, 1))]


def _at_open_end(g: dict, v: Vote, span: float) -> bool:
    """Is the place where the gripper stands in vote V one where other episodes have it open? Most of the way open counts:
    how far it opens differs from one episode to the next."""
    side = 1 if v.closing > 0 else 0
    sign = 1 if side else -1
    opens = [sign * ends[side] for k, ends in g["spans"].items() if k != v.episode and ends[1] - ends[0] > 0.25 * span]
    return not opens or sign * v.where >= float(np.quantile(opens, 0.1)) - 0.15 * span


def _cmd_still(g: dict, k) -> bool:
    """The gripper command in episode k (almost) never changes: under 1% of frames. Then a narrow
    gripper span there means 'unused', not 'other units' (a command logged in other units still
    moves through the grasp, just over a smaller range)."""
    cs = g.get("cmd_spans") or {}
    if k not in cs:
        return False
    # no unit is 2000 times another: that is a command at rest whose last digit flickers
    usual = float(np.median([hi - lo for lo, hi, _ in cs.values()]))
    return cs[k][2] < 0.01 or cs[k][1] - cs[k][0] < usual / 2000


def _one_tick(x: np.ndarray, others: list[np.ndarray], typical: float) -> bool:
    """The gripper in X only flickers by an encoder step or two. One on another scale moves through many values, and its
    steps shrink with it."""
    x = x[np.isfinite(x)]
    if not len(x):
        return False
    steps = [d[d > 0].min() for o in others if (d := np.abs(np.diff(o[np.isfinite(o)]))).any()]
    tick = float(np.median(steps)) if steps else 0.0
    if not (0 < tick < 0.003 * typical and len(np.unique(x)) <= 3 and np.ptp(x) <= 3.01 * tick):
        return False
    # and it stands on steps that the others know
    known = np.unique(np.concatenate([o[np.isfinite(o)] for o in others]))
    steps_off = [float(np.min(np.abs(known - v))) / tick for v in np.unique(x)]
    return all(abs(s - round(s)) <= 0.1 for s in steps_off)


def _cmd_rests(g: dict, k, share: float = 0.01) -> bool:
    """The gripper command in episode k covers under SHARE of what it usually does: nobody asked it to grasp."""
    cs = g.get("cmd_spans") or {}
    usual = float(np.median([hi - lo for lo, hi, _ in cs.values()])) if k in cs else 0.0
    return usual > 0 and cs[k][1] - cs[k][0] < share * usual


def _peers(read: dict, k, size: dict, low: float = 0.0, high: float = np.inf) -> list[np.ndarray]:
    """The readings of the episodes other than K that are on the usual scale: their SIZE is over LOW and up to HIGH. Only
    they can show that a place is on that scale. In two sets that were merged, the episodes of the smaller one read alike
    and would excuse each other."""
    return [x for i, x in read.items() if i != k and low < size[i] <= high]


def _seen_elsewhere(x: np.ndarray, others: list[np.ndarray]) -> bool:
    """An encoder has steps. When an episode moves over a few of them, and other episodes read exactly the same values, it
    is on their scale. (Whole numbers don't count, 0 and 1 are on many scales. Nor do many values: readings rounded to two
    digits meet each other on every scale.)"""
    mine = np.unique(x[np.isfinite(x)])
    mine = mine[mine != np.round(mine)]
    return 3 <= len(mine) <= 8 and float(np.isin(mine, np.concatenate(others)).mean()) >= 0.9 if others else False


def _reached(value: float, others: list[np.ndarray]) -> bool:
    """Do some of the OTHERS go as far as VALUE at any moment? Then it is a place on their scale."""
    tops = [float(np.nanmax(np.abs(x))) for x in others if np.isfinite(x).any()]
    return len(tops) > 0 and float(np.mean([t >= 0.5 * value for t in tops])) >= 0.3


def _cmd_full_range(g: dict, k, meas_ratio: float) -> bool:
    """A unit mix-up scales the command along with the measured position, so both are narrow by the
    same factor. When the command in episode k sweeps 3x more of its usual range than the measured
    gripper does (and at least 20% of it), the gripper stopped on something wide or was blocked:
    DROID episodes 46 and 62 (Dec 19) close on a wide object, measured 9% of the usual span while the
    command sweeps 34%. A unit mix-up in the state alone (10x or more) leaves the measured span at a
    tenth or less of the command's, so it stays a scale error."""
    cs = g.get("cmd_spans") or {}
    if k not in cs:
        return False
    widths = [hi - lo for lo, hi, _ in cs.values() if hi - lo > 0]
    if len(widths) < 4:
        return False
    lo, hi, _ = cs[k]
    cmd_ratio = (hi - lo) / float(np.median(widths))
    # a gripper that stops on an object still closed part of the way the command asked (DROID: 9% of
    # 34%, a quarter); one logged 10x or more smaller reaches a tenth or less of it
    return cmd_ratio >= 0.2 and 0.15 * cmd_ratio <= meas_ratio <= cmd_ratio / 3


def _off_scale(spans: dict, k) -> bool:
    """A narrow span is a unit mix-up (0..1 logged in a 0..100 dataset) when its values are an
    order of magnitude smaller than the typical episode's; a gripper that simply wasn't used sits
    inside the usual range at its usual size."""
    mags = [max(abs(lo), abs(hi)) for lo, hi in spans.values()]
    typ = float(np.median(mags)) if mags else 0.0
    lo, hi = spans[k]
    return typ > 0 and max(abs(lo), abs(hi)) < 0.1 * typ


def check_gripper(ds: Dataset, ctx: Context, target: str | None = None,
                  grippers: list[str] | None = None, overload_gap: float = 0.3,
                  overload_s: float = 3.0) -> list[Finding]:
    out: list[Finding] = []
    conv = CONVENTIONS.get(target) if target else None
    ep0 = next((e for e in ds.episodes if e.state is not None), None)
    if ep0 is not None and not grippers:
        named = [n for n in ep0.names.get("observation.state", []) if is_gripper(n)]
        if len(named) > 4:
            # dexterous hands: many finger joints that flex together and often barely move; the
            # one-joint open/close model below would read normal finger use as scale or sign errors
            out.append(Finding("gripper", "gripper.dexterous", INFO,
                               f"{len(named)} hand/finger joints found ({', '.join(named[:3])}, ...): looks like "
                               f"dexterous hands, so the open/close gripper checks are skipped. Pass --gripper NAME "
                               f"to check one joint as a gripper"))
            return out
    if grippers and ep0 is not None:
        there = ep0.names["observation.state"]
        wrong = [g for g in grippers if g not in there and not (g.isdigit() and int(g) < len(there))]
        if wrong:
            out.append(Finding("gripper", "gripper.not_found", WARN,
                               f"--gripper {', '.join(wrong)}: no joint has that name. The joints are "
                               f"{', '.join(map(str, there))}"))
            grippers = [g for g in grippers if g not in wrong]
    info = infer(ds, ctx, grippers)
    if not info:
        out.append(Finding("gripper", "gripper.unknown", WARN if conv else INFO,
                           "no gripper joint found (none named gripper/claw/finger/hand and no known layout): "
                           "pass --gripper NAME to check the open/close convention"))
    for name, g in info.items():
        label_name = f"{name} (inferred, not named)" if g.get("inferred") else name
        d = g["closing"]
        read = {e.index: e.state[:, g["joint"]] for e in ds.episodes if e.index in g["spans"]}
        # scale: span far from the dataset's typical span
        widths = {k: hi - lo for k, (lo, hi) in g["spans"].items()}
        # from the episodes that use the gripper: in the others the span is sensor noise
        typical = float(np.median([w for k, w in widths.items() if w > 0 and not _cmd_still(g, k)]
                                  or [w for w in widths.values() if w > 0] or [0.0]))
        mags = {k: max(abs(lo), abs(hi)) for k, (lo, hi) in g["spans"].items()}
        used = [mags[k] for k in widths if not _cmd_still(g, k)]
        if typical > 0 and len(widths) >= 4:
            for k, w in widths.items():
                if len(used) >= 2 and _cmd_still(g, k) and mags[k] > 10 * float(np.median(used)) and not _reached(
                        mags[k], _peers(read, k, mags, high=10 * float(np.median(used)))):
                    out.append(Finding("gripper", "gripper.scale_mixed", ERROR,
                                       f"gripper '{label_name}' rests at {g['spans'][k][0]:.3g}..{g['spans'][k][1]:.3g} here, "
                                       f"while it stays under {max(used):.3g} in the episodes that use it: this episode uses a "
                                       "different scale", episode=k, joint=name, value=mags[k] / float(np.median(used))))
                    continue
                # unit mix-ups are 57x (rad/deg) to 100x (0..1/0..100), in the values as well as in the span
                usual = float(np.median([m for i, m in mags.items() if i != k]))
                # (other units change both alike. Far more in the span than in the values: a gripper that sits still
                # in the other episodes, and gives no scale to compare with)
                # unless one of them does move it, over a good part of where it stands, and still ten times less than here
                moved = [widths[i] for i in widths if i != k and mags[i] <= 10 * usual and widths[i] > 0.25 * usual]
                farther = w / max([typical, *moved]) if w > 0 else 0.0
                idle = typical < NOT_USED * usual and not 10 < farther <= 3 * mags[k] / usual
                if w > 0 and w / typical > 10 and mags[k] > 10 * usual and not idle and not _reached(
                        mags[k], _peers(read, k, mags, high=10 * usual)):
                    out.append(Finding("gripper", "gripper.scale_mixed", ERROR,
                                       f"gripper '{label_name}' spans {g['spans'][k][0]:.3g}..{g['spans'][k][1]:.3g} here "
                                       f"but {typical:.3g} wide in a typical episode: this episode uses a different scale",
                                       episode=k, joint=name, value=w / typical))
                elif w > 0 and w / typical < 0.1 and (_cmd_still(g, k) or _cmd_rests(g, k) and _one_tick(
                        read[k], _peers(read, k, widths, low=0.1 * typical), typical)
                        or _cmd_rests(g, k, 0.05) and _seen_elsewhere(read[k], _peers(read, k, widths, low=0.1 * typical))):
                    # the command never moved either: the gripper simply wasn't used this episode
                    # (a unit mix-up would show in the command too)
                    out.append(Finding("gripper", "gripper.unused", INFO,
                                       f"gripper '{label_name}' is not used in this episode: the command stays at "
                                       f"{g['cmd_spans'][k][0]:.3g} and the gripper at "
                                       f"{g['spans'][k][0]:.3g}..{g['spans'][k][1]:.3g}",
                                       episode=k, joint=name, value=w / typical))
                elif w > 0 and w / typical < 0.1 and _cmd_full_range(g, k, w / typical):
                    out.append(Finding("gripper", "gripper.blocked", INFO,
                                       f"gripper '{label_name}' only moves over {g['spans'][k][0]:.3g}..{g['spans'][k][1]:.3g} "
                                       f"here while its command sweeps {g['cmd_spans'][k][0]:.3g}..{g['cmd_spans'][k][1]:.3g} "
                                       f"as usual: it closed on something wide or was blocked, not a different scale",
                                       episode=k, joint=name, value=w / typical))
                elif w > 0 and w / typical < 0.1 and _off_scale(g["spans"], k):
                    # near 0 on a joint that only acts like a gripper can be a flag that is off: a guess on a guess
                    out.append(Finding("gripper", "gripper.scale_mixed", WARN if g["inferred"] else ERROR,
                                       f"gripper '{label_name}' spans {g['spans'][k][0]:.3g}..{g['spans'][k][1]:.3g} here, "
                                       f"far below the {typical:.3g}-wide range of a typical episode and outside it: "
                                       f"this episode uses a different scale", episode=k, joint=name, value=w / typical))
                elif w > 0 and w / typical < 0.1:
                    # usually a gripper that was never used in this episode (one arm of a bimanual
                    # task, a finger that stayed open), sometimes a smaller unit: not proof either way
                    out.append(Finding("gripper", "gripper.scale_mixed", INFO,
                                       f"gripper '{label_name}' only moves over {g['spans'][k][0]:.3g}..{g['spans'][k][1]:.3g} "
                                       f"here ({w / typical:.0%} of a typical episode): unused in this episode, or a "
                                       f"different scale", episode=k, joint=name, value=w / typical))
        if d == 0:
            why = ("no command stream to compare with" if not g["votes"] and all(e.action is None for e in ds.episodes)
                   else "the command and the reading cover different ranges, so a squeeze can't be told from jaws that "
                        "just follow" if g["guess"]
                   else f"only {len(g['votes'])} episodes show a grasp (up {g['up']}, down {g['down']})")
            out.append(Finding("gripper", "gripper.unknown", INFO,
                               f"gripper '{label_name}': closing direction not determined ({why})", joint=name))
            if conv:
                lo, hi = g["lo"], g["hi"]
                span = conv.hi - conv.lo
                rng = (f"; it also runs {lo:.4g}..{hi:.4g} where {conv.label} expects {conv.lo:g}..{conv.hi:g}"
                       if lo < conv.lo - 0.1 * span or hi > conv.hi + 0.1 * span or hi - lo < 0.2 * span else "")
                out.append(Finding("gripper", "gripper.range_mismatch", WARN,
                                   f"gripper '{label_name}': cannot confirm the {conv.label} convention "
                                   f"({'bigger = more open' if conv.higher_is_open else 'bigger = more closed'}){rng}; "
                                   f"check one episode by eye", joint=name))
            continue
        higher_open = d < 0
        n_vote = g["up"] + g["down"]
        if g["action_name"] != name and _strip(g["action_name"]) != _strip(name):
            label_name = f"{g['action_name']} (command for {label_name})"
        matches = [k for k, c in CONVENTIONS.items() if c.higher_is_open == higher_open]
        out.append(Finding("gripper", "gripper.convention", INFO,
                           f"gripper '{label_name}': bigger value = more {'open' if higher_open else 'closed'} "
                           f"({max(g['up'], g['down'])} of {n_vote} grasping episodes agree; the command keeps "
                           f"squeezing past where the gripper stopped). Same direction as: {', '.join(matches)}",
                           joint=name, value=float(-d)))
        span_typ = float(np.median([hi - lo for lo, hi in g["spans"].values() if hi - lo > 0] or [0.0]))
        for v in g["votes"]:
            if v.closing != g["state_closing"] and v.agree >= 0.8 and v.frames >= 8 and v.strength >= 0.08:
                lo, hi = g["spans"].get(v.episode, (0.0, 0.0))
                if span_typ > 0 and hi - lo < 0.25 * span_typ:
                    # the gripper barely moves here (a short piece cut mid-grasp, or one held open):
                    # no grasp to read the direction from, and the stall test turns jitter into votes
                    continue
                if v.at_end >= 0.5 and _at_open_end(g, v, span_typ):
                    # the jaws stand at their own travel limit while the command pushes past it: the
                    # other episodes' OPEN end stop (a piece that starts or ends mid-grasp sees only
                    # the opening), not an object stopping a flipped close
                    continue
                out.append(Finding("gripper", "gripper.polarity_flip", ERROR,
                                   f"gripper '{label_name}' closes the other way in this episode: on {v.frames} stalled frames the "
                                   f"command pushes {'up' if v.closing > 0 else 'down'} past the measured position, while "
                                   f"{max(g['up'], g['down'])} other episodes push {'up' if g['state_closing'] > 0 else 'down'}. "
                                   f"Both state and command look flipped (different driver or merged dataset)",
                                   episode=v.episode, joint=name, value=float(v.closing)))
        if g["same_units"]:
            out += _overload(ds, label_name, g["joint"], g["state_closing"], g["spans"], overload_gap, overload_s,
                             g["action_joint"])
        if conv:
            lo, hi = g["lo"], g["hi"]
            flip = conv.higher_is_open != higher_open
            if flip:
                out.append(Finding("gripper", "gripper.convention_mismatch", ERROR,
                                   f"gripper '{label_name}': this dataset has bigger = more {'open' if higher_open else 'closed'}, "
                                   f"{conv.label} expects bigger = more {'open' if conv.higher_is_open else 'closed'} "
                                   f"[{conv.source}]. The recording itself is fine; it just uses the opposite "
                                   f"convention to the model you picked with --target. Train {conv.label} on it "
                                   f"without flipping and the policy opens when it should grasp. "
                                   f"Fix: {_fix(conv, lo, hi, True)} (in your data transform)",
                                   joint=name))
            span = conv.hi - conv.lo
            if lo < conv.lo - 0.1 * span or hi > conv.hi + 0.1 * span:
                out.append(Finding("gripper", "gripper.range_mismatch", WARN,
                                   f"gripper '{label_name}' runs {lo:.4g}..{hi:.4g}, {conv.label} (your --target) expects "
                                   f"{conv.lo:g}..{conv.hi:g}. Not a recording error; map it in your data transform: "
                                   f"{_fix(conv, lo, hi, flip)}",
                                   joint=name))
    return out
