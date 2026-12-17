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
  gripper.scale_mixed       error  an episode whose gripper span is >4x off the dataset's (0..1 vs 0..100)
  gripper.convention_mismatch  error  with --target: dataset closes the opposite way to the model
  gripper.range_mismatch    warn   with --target: values are outside the range the model expects
  gripper.unknown           info   no command stream or no grasp seen, so the direction is not known
  gripper.overload          warn   dataset: episodes where the command keeps squeezing well past a gripper
                                   that has stopped on an object for seconds; a policy learns that
                                   overload command and can overheat or strip the servo
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..context import Context, is_gripper
from ..schema import ERROR, INFO, WARN, Dataset, Finding
from ._util import _corr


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


@dataclass
class Vote:
    episode: int
    closing: int        # +1: value increases when closing, -1: decreases
    frames: int         # stalled frames that voted
    agree: float        # share of those frames pointing the same way
    strength: float     # median |command - measured| / span on those frames


def _vote(x: np.ndarray, u: np.ndarray, span: float) -> Vote | None:
    ok = np.isfinite(x) & np.isfinite(u)
    if ok.sum() < 20 or span <= 0:
        return None
    x, u = x[ok], u[ok]
    still = np.abs(np.gradient(x)) < 0.01 * span
    err = (u - x) / span
    m = still & (np.abs(err) > 0.05)
    if m.sum() < 5:
        return None
    e = err[m]
    d = 1 if np.median(e) > 0 else -1
    return Vote(-1, d, int(m.sum()), float(np.mean(np.sign(e) == d)), float(np.median(np.abs(e))))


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
LAYOUTS = {"aloha": (14, [6, 13])}


def gripper_joints(ds: Dataset, names: list[str], explicit: list[str] | None = None) -> list[int]:
    if explicit:
        return [i for i, n in enumerate(names) if n in explicit or str(i) in explicit]
    named = [i for i, n in enumerate(names) if is_gripper(n)]
    if named:
        return named
    rt = f"{ds.robot_type or ''} {ds.root or ''}".lower()
    for key, (dim, idx) in LAYOUTS.items():
        if key in rt and len(names) == dim:
            return idx
    return []


def infer(ds: Dataset, ctx: Context, explicit: list[str] | None = None) -> dict[str, dict]:
    """Per gripper joint: votes, dataset direction, span. Used by the check and by the report."""
    res: dict[str, dict] = {}
    eps = [e for e in ds.episodes if e.state is not None and e.length > 20]
    if not eps:
        return res
    names = eps[0].names.get("observation.state") or []
    sc = ctx.scales.get("observation.state", [])
    for j in gripper_joints(ds, names, explicit):
        name = names[j]
        if j >= len(sc):
            continue
        votes: list[Vote] = []
        spans: dict[int, tuple[float, float]] = {}
        for e in eps:
            x = e.state[:, j]
            fx = x[np.isfinite(x)]
            if len(fx) < 20:
                continue
            spans[e.index] = (float(np.percentile(fx, 2)), float(np.percentile(fx, 98)))
            a = e.action
            if a is None or a.shape[1] != e.state.shape[1]:
                continue
            u = a[:, j]
            # a command-only flip is sign.inverted's job; its stall votes would be noise here
            if np.nanstd(u) > 0 and np.nanstd(x) > 0 and _corr(u, x) < 0:
                continue
            lo, hi = spans[e.index]
            v = _vote(x, u, hi - lo)
            if v:
                v.episode = e.index
                votes.append(v)
        strong = [v for v in votes if v.agree >= 0.7]
        up = sum(1 for v in strong if v.closing > 0)
        down = len(strong) - up
        direction = 0
        if len(strong) >= 3 and max(up, down) >= 0.8 * len(strong):
            direction = 1 if up > down else -1
        res[name] = {"joint": j, "votes": votes, "closing": direction, "up": up, "down": down,
                     "spans": spans, "lo": sc[j].lo, "hi": sc[j].hi}
    return res


def _overload(ds: Dataset, name: str, j: int, closing: int, spans: dict, gap_min: float,
              min_s: float) -> list[Finding]:
    """Blocked squeezes: the gripper has stopped (on an object) while the command sits well past it
    in the closing direction, for at least min_s seconds in one stretch."""
    hits: list[tuple[int, float, float]] = []
    n = 0
    for e in ds.episodes:
        if e.state is None or e.action is None or e.action.shape[1] != e.state.shape[1] or e.index not in spans:
            continue
        lo, hi = spans[e.index]
        span = hi - lo
        x, u = e.state[:, j], e.action[:, j]
        if span <= 0 or len(x) < 20:
            continue
        n += 1
        still = np.abs(np.gradient(x)) < 0.01 * span
        push = closing * (u - x) / span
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


def check_gripper(ds: Dataset, ctx: Context, target: str | None = None,
                  grippers: list[str] | None = None, overload_gap: float = 0.3,
                  overload_s: float = 3.0) -> list[Finding]:
    out: list[Finding] = []
    conv = CONVENTIONS.get(target) if target else None
    info = infer(ds, ctx, grippers)
    if not info:
        out.append(Finding("gripper", "gripper.unknown", WARN if conv else INFO,
                           "no gripper joint found (none named gripper/claw/finger/hand and no known layout): "
                           "pass --gripper NAME to check the open/close convention"))
    for name, g in info.items():
        d = g["closing"]
        # scale: span far from the dataset's typical span
        widths = {k: hi - lo for k, (lo, hi) in g["spans"].items()}
        typical = float(np.median([w for w in widths.values() if w > 0])) if widths else 0.0
        if typical > 0 and len(widths) >= 4:
            for k, w in widths.items():
                if w > 0 and (w / typical > 4 or w / typical < 0.25):
                    out.append(Finding("gripper", "gripper.scale_mixed", ERROR,
                                       f"gripper '{name}' spans {g['spans'][k][0]:.3g}..{g['spans'][k][1]:.3g} here "
                                       f"but {typical:.3g} wide in a typical episode: this episode uses a different scale",
                                       episode=k, joint=name, value=w / typical))
        if d == 0:
            why = ("no command stream to compare with" if not g["votes"] and all(e.action is None for e in ds.episodes)
                   else f"only {len(g['votes'])} episodes show a grasp (up {g['up']}, down {g['down']})")
            out.append(Finding("gripper", "gripper.unknown", INFO,
                               f"gripper '{name}': closing direction not determined ({why})", joint=name))
            if conv:
                out.append(Finding("gripper", "gripper.range_mismatch", WARN,
                                   f"gripper '{name}': cannot confirm the {conv.label} convention "
                                   f"({'bigger = more open' if conv.higher_is_open else 'bigger = more closed'}); check one episode by eye",
                                   joint=name))
            continue
        higher_open = d < 0
        n_vote = g["up"] + g["down"]
        matches = [k for k, c in CONVENTIONS.items() if c.higher_is_open == higher_open]
        out.append(Finding("gripper", "gripper.convention", INFO,
                           f"gripper '{name}': bigger value = more {'open' if higher_open else 'closed'} "
                           f"({max(g['up'], g['down'])} of {n_vote} grasping episodes agree; the command keeps "
                           f"squeezing past where the gripper stopped). Same direction as: {', '.join(matches)}",
                           joint=name, value=float(-d)))
        for v in g["votes"]:
            if v.closing != d and v.agree >= 0.8 and v.frames >= 8 and v.strength >= 0.08:
                out.append(Finding("gripper", "gripper.polarity_flip", ERROR,
                                   f"gripper '{name}' closes the other way in this episode: on {v.frames} stalled frames the "
                                   f"command pushes {'up' if v.closing > 0 else 'down'} past the measured position, while "
                                   f"{max(g['up'], g['down'])} other episodes push {'up' if d > 0 else 'down'}. "
                                   f"Both state and command look flipped (different driver or merged dataset)",
                                   episode=v.episode, joint=name, value=float(v.closing)))
        out += _overload(ds, name, g["joint"], d, g["spans"], overload_gap, overload_s)
        if conv:
            lo, hi = g["lo"], g["hi"]
            flip = conv.higher_is_open != higher_open
            if flip:
                out.append(Finding("gripper", "gripper.convention_mismatch", ERROR,
                                   f"gripper '{name}': this dataset has bigger = more {'open' if higher_open else 'closed'}, "
                                   f"{conv.label} expects bigger = more {'open' if conv.higher_is_open else 'closed'} "
                                   f"[{conv.source}]. A policy trained as-is will open when it should grasp. "
                                   f"Fix: {_fix(conv, lo, hi, True)}",
                                   joint=name))
            span = conv.hi - conv.lo
            if lo < conv.lo - 0.1 * span or hi > conv.hi + 0.1 * span:
                out.append(Finding("gripper", "gripper.range_mismatch", WARN,
                                   f"gripper '{name}' runs {lo:.4g}..{hi:.4g}, {conv.label} expects "
                                   f"{conv.lo:g}..{conv.hi:g}. Map with: {_fix(conv, lo, hi, flip)}",
                                   joint=name))
    return out
