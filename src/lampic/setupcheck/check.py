"""Will this recording train correctly with this exact training setup?

Gripper path, end to end, using the stack's own code:
  recording (which value closes, read from the physics) -> the stack's train transform ->
  what the model is taught while closing -> the stack's deploy code -> what the robot receives.
Two questions are answered separately:
  1. Does the taught value match the pretrained model's convention? (matters when fine-tuning)
  2. Does a demonstrator's "close" come back out as the robot's "close"? (matters always)"""
from __future__ import annotations

import difflib
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from ..checks import gripper as G
from ..schema import Dataset
from .evalpath import Edit
from .openvla import OpenVLA, Registry
from .pyreplay import Step, Unsupported
from .recording import Gripper, NotTold, closes_line, how_known, read_gripper
from .result import SetupResult
from .result import fmt as _fmt
from .two_readings import ok_needs_both

ENV_CONVENTION = {"libero": "libero"}   # deploy env -> CONVENTIONS key for the command the env takes
OPENVLA = G.CONVENTIONS["openvla"]
WANT_CLOSE, WANT_OPEN = OPENVLA.lo, OPENVLA.hi      # 0 = close, 1 = open


def open_openvla(repo: str, key: str, env: str | None = None) -> OpenVLA:
    """Read the checkout and find the key before any data is downloaded. Raises with a plain message."""
    if not os.path.exists(repo):
        raise FileNotFoundError(f"--repo path does not exist: {repo}")
    if not os.path.isdir(repo):
        raise NotADirectoryError(f"--repo is not a folder: {repo}")
    ov = OpenVLA(repo, env)
    if key not in ov.registry():
        all_keys = sorted(ov.registry())
        close = difflib.get_close_matches(key, all_keys, n=5, cutoff=0.4)
        prefix = [k for k in all_keys if key.split("_")[0] in k and k not in close]
        near = (close + prefix)[:6]
        raise KeyError(f"dataset key {key!r} is not in OXE_STANDARDIZATION_TRANSFORMS "
                       f"({ov.rel(ov.transforms.path)})" + (f"; did you mean: {', '.join(near)}?" if near else ""))
    return ov


def _note_convention(note: str) -> bool | None:
    """'-1 (open)...1 (close)' -> True (a bigger value closes); None if the note doesn't say."""
    vals = {}
    for v, w in re.findall(r"(-?\d+(?:\.\d+)?)\s*\(\s*(open|close|closed)\s*\)", note):
        vals.setdefault(w[:4], float(v))
    if "open" in vals and "clos" in vals and vals["open"] != vals["clos"]:
        return vals["clos"] > vals["open"]
    return None


@dataclass
class _Head:
    """One way the model can say an action: OpenVLA's tokens, or OpenVLA-OFT's L1/diffusion head (what that code
    uses unless told otherwise, so it comes last and is the one shown)."""
    name: str
    clip: tuple[float, float, str] | None      # lowest, highest, where the code says so
    close: float = 0.0                          # what it is taught while closing, in its own scale
    open: float = 0.0

    @property
    def label(self) -> str:
        return self.name if self.name == "model" else f"{self.name} head"


@dataclass
class _Scale:
    """How the training config scales the gripper between the transform and the model, and back at deploy."""
    normalized: bool | None     # None: the config doesn't say
    where: str
    lo: float                   # 1st and 99th percentile of the taught gripper
    hi: float

    def to_model(self, x, head: _Head) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if self.normalized:  # BOUNDS_Q99, as OpenVLA's RLDS dataset uses it; a constant dimension becomes 0
            x = (np.zeros_like(x) if self.hi - self.lo < 1e-8 else
                 np.clip(2 * (x - self.lo) / (self.hi - self.lo) - 1, -1, 1))
        return np.clip(x, *head.clip[:2]) if head.clip else x

    def from_model(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        return 0.5 * (x + 1) * (self.hi - self.lo) + self.lo if self.normalized else x


@dataclass
class _Taught:
    """What the training code makes of the recording's gripper."""
    close: float
    open: float
    steps: list[Step]
    values: np.ndarray          # per frame
    closed: np.ndarray          # per frame: is the demonstrator closing?
    clear: np.ndarray           # per frame: is the command clearly open or clearly closed, not on its way?

    @property
    def right_way(self) -> bool:
        return (self.open > self.close) == OPENVLA.higher_is_open


@dataclass
class _Deployed:
    """What the eval code sends to the robot."""
    close: float
    open: float
    edits: list[tuple[Edit, Edit]]      # each line that changed the action, for a closing and an opening gripper
    moves: bool                         # does it open on "open" and close on "close"? (some commands do neither)
    agree: dict[str, float] = field(default_factory=dict)       # head -> share of frames the robot does what was shown

    @property
    def ok(self) -> bool:
        return self.moves and min(self.agree.values()) >= 0.95


@ok_needs_both
def check_openvla(ds: Dataset, repo: str, key: str, env: str | None = None,
                  explicit_gripper: list[str] | None = None, closes_at: float | None = None,
                  ask: Callable[[str, float, float], float | None] | None = None) -> SetupResult:
    """ASK(name, lo, hi) -> the closing value or None: asked once when the grasps can't show it."""
    r = SetupResult("unknown")
    try:
        ov = open_openvla(repo, key, env)
    except KeyError as ex:
        r.lines.append(str(ex.args[0]))
        return r.cannot_tell(ex.args[0])
    except Unsupported as ex:
        return r.cannot_tell(ex)
    try:
        return _check(ds, r, ov, ov.registry()[key], explicit_gripper, closes_at, ask)
    except (NotTold, Unsupported) as ex:
        return r.cannot_tell(ex)


def _check(ds: Dataset, r: SetupResult, ov: OpenVLA, reg: Registry, explicit: list[str] | None,
           closes_at: float | None, ask) -> SetupResult:
    r.lines.append(f"setup      OpenVLA, dataset key {reg.key!r}: {reg.file}:{reg.line} -> {reg.func} "
                   f"(line {reg.def_line})")
    grip = _recording(ds, r, explicit, closes_at, ask)
    taught = _train(r, ov, reg, grip)
    scale = _Scale(*ov.gripper_normalization(reg.key), *(float(v) for v in np.quantile(taught.values, [0.01, 0.99])))
    tok = ov.token_range()
    heads = ([_Head("token", tok)] if tok else []) + ([_Head("L1/diffusion", None)] if ov.has_regression_head() else [])
    heads = heads or [_Head("model", None)]
    for h in heads:
        x = scale.to_model(taught.values, h)
        h.close, h.open = float(np.median(x[taught.closed])), float(np.median(x[~taught.closed]))
    range_unknown = _range(r, taught, scale, heads)
    lost = None if range_unknown else next((h for h in heads if abs(h.open - h.close) < 0.25), None)
    if lost:
        r.fixes.append(f"{reg.file}:{taught.steps[-1].line if taught.steps else reg.def_line}: after "
                       f"{'normalization and ' if scale.normalized else ''}the {lost.label}'s range, the model sees "
                       f"{_fmt(lost.close)} while closing and {_fmt(lost.open)} while open: it can't tell them apart. "
                       f"Keep the transform's gripper output within {_fmt(WANT_CLOSE)}..{_fmt(WANT_OPEN)}")
    r.data.update(gripper_normalized=scale.normalized, model_sees={h.name: [h.close, h.open] for h in heads})
    if not taught.right_way:
        r.fixes.append(_backwards(ov, reg, grip, taught))

    robot, unread = None, None
    if ov.eval_script and ov.env in ENV_CONVENTION and not range_unknown:
        try:
            robot = _deploy(r, ov, taught, scale, heads)
        except Unsupported as ex:
            unread = str(ex)
            r.lines.append(f"deploy     could not replay the eval script: {ex}")
    if robot and not robot.ok and (msg := _deploy_fix(ov, taught, robot, scale, heads, lost)):
        r.fixes.append(msg)
    if robot and robot.ok and taught.right_way and not lost:
        _decision_points(r, ov, taught, scale, heads)

    if lost and taught.right_way:
        return r.end("mismatch", "GRIPPER LOST: the model can't tell open from closed after your config's scaling "
                                 "(see fix)")
    if not taught.right_way:
        if robot is None:
            return r.end("mismatch", "GRIPPER FLIPPED: the model learns it backwards (deploy side not checked)")
        if robot.ok:
            return r.end("mismatch", "MISMATCH with pretrained OpenVLA: the model is taught the opposite of its "
                                     "pretrained gripper convention; the eval code flips it back, so the robot side "
                                     "comes out right")
        return r.end("mismatch", "GRIPPER FLIPPED: the model learns it backwards and the robot opens when the "
                                 "demonstrator closed" if robot.close < robot.open else
                     "GRIPPER WRONG: the model learns it backwards and the robot doesn't get the demonstrator's "
                     "open/close (see frames)")
    if robot and not robot.ok:
        return r.end("mismatch", "GRIPPER FLIPPED at deploy: training is right, the eval code flips the command the "
                                 "robot gets" if robot.close < robot.open else
                     "GRIPPER WRONG at deploy: the robot doesn't get the demonstrator's open/close (see frames)")
    if range_unknown:
        return r.cannot_tell("the direction is right, but the gripper is outside OpenVLA's range and lampic "
                             "could not read whether your config normalizes it (see the range line)")
    if unread:
        return r.cannot_tell(f"the model is taught the gripper the right way round, but what the robot gets was not "
                             f"checked: {unread}")
    n = len(r.warnings)
    return r.end("ok", ("OK" + (f", {n} warning{'s' if n != 1 else ''}" if n else "") + ": ")
                 + ("the gripper reaches the model and the robot the right way round" if robot else
                    "the model is taught the gripper the right way round (deploy side not checked)"))


def _recording(ds: Dataset, r: SetupResult, explicit: list[str] | None, closes_at: float | None, ask) -> Gripper:
    """1. Which way the recording closes, from the physics (the fingers stop on the object)."""
    g = read_gripper(ds, r, lambda width: width - 1, explicit)
    if not g.found and closes_at is None:
        cols = ", ".join(g.episodes[0].names["action"])
        r.lines.append(f"recording  no gripper joint found (action columns: {cols})")
        raise NotTold(f"this recording has no gripper joint lampic can find (action columns: {cols}). setup-check "
                      f"only judges grippers. If the gripper is under another name, pass --gripper NAME")
    closes_at = g.settle(closes_at, ask)
    if not g.closing:
        r.lines.append(f"recording  cannot tell which way this recording closes the gripper: {g.why}. If you know "
                       f"which command value closes it, run it in a terminal to be asked, or pass --closes-at VALUE")
        raise NotTold(f"{g.why} to see which way this recording closes the gripper. Run it in a terminal to be asked, "
                      f"or pass --closes-at VALUE")
    if closes_at is not None:
        r.data["closes_at_stated"] = float(closes_at)
        if g.measured and g.measured != g.closing:
            r.data["stated_disagrees_with_grasps"] = True
    r.lines.append(closes_line(g, how_known(g, closes_at)))
    return g


def _train(r: SetupResult, ov: OpenVLA, reg: Registry, g: Gripper) -> _Taught:
    """2. The stack's own train transform, replayed on the recording."""
    values, steps = [], []
    try:
        for e in g.episodes:
            out, steps = ov.train_gripper(reg.key, e.action, e.state)
            values.append(out)
    except Unsupported as ex:
        r.lines.append(f"train      could not replay {reg.func}: {ex}")
        raise NotTold(f"could not replay {reg.func}: {ex}") from ex
    close, open_ = g.per_state(values, "what the model is taught")
    command = np.concatenate([e.action[:, g.column] for e in g.episodes])
    closed = g.closed(command)
    clear = np.abs(command - np.where(closed, g.close, g.open)) <= 0.2 * abs(g.hi - g.lo)
    t = _Taught(close, open_, steps, np.concatenate(values), closed, clear)
    r.lines.append("train      " + ("; ".join(f"line {s.line}: {s.text}" for s in steps) or "(no gripper operation)"))
    r.lines.append(f"           -> the model is taught {_fmt(close)} while the demonstrator closes, "
                   f"{_fmt(open_)} while open")
    r.lines.append(f"model      pretrained OpenVLA uses {_fmt(WANT_CLOSE)} = close, {_fmt(WANT_OPEN)} = open "
                   f"({OPENVLA.source})")
    r.data.update(key=reg.key, transform=reg.func, registry_line=reg.line, transform_line=reg.def_line,
                  recording_close=g.close, recording_open=g.open, taught_close=close, taught_open=open_,
                  train_matches_pretrained=t.right_way, transform_code=[x.text for x in steps])
    return t


def _range(r: SetupResult, taught: _Taught, scale: _Scale, heads: list[_Head]) -> bool:
    """Say so when the gripper reaches training outside OpenVLA's range, and what the model then sees: the config's
    normalization, then the action tokenizer's clip (OpenVLA) or none (OpenVLA-OFT). True: it can't be known."""
    lo, hi = sorted((taught.close, taught.open))
    if lo >= WANT_CLOSE - 0.05 and hi <= WANT_OPEN + 0.05:
        return False
    r.data["gripper_range_differs"] = True
    line = (f"range      the gripper reaches training as {_fmt(lo)}..{_fmt(hi)}, not {_fmt(WANT_CLOSE)}.."
            f"{_fmt(WANT_OPEN)} like pretrained OpenVLA. ")
    if scale.normalized is None:
        line += (f"Could not read whether your config normalizes the gripper ({scale.where}), so lampic can't tell what "
                 f"the model sees")
    else:
        line += f"Your config {'normalizes' if scale.normalized else 'does not normalize'} the gripper dimension ({scale.where})"
        for h in heads:
            how = f"the action tokenizer clips to {h.clip[0]:g}..{h.clip[1]:g} ({h.clip[2]})" if h.clip else "no clip"
            low, high = sorted((h.close, h.open))
            line += f"; {h.label}: {how}, so the model sees {_fmt(low)}..{_fmt(high)}"
    r.lines.append(line)
    return scale.normalized is None


def _backwards(ov: OpenVLA, reg: Registry, g: Gripper, taught: _Taught) -> str:
    """The fix when the transform teaches the gripper the wrong way round: in the code, or in the choice of key."""
    where = taught.steps[-1].line if taught.steps else reg.def_line
    source = ov.transforms.lines[reg.def_line - 1: reg.def_line + 15]
    note = next((ln.strip() for ln in source if ln.strip().startswith("#") and "gripper" in ln), None)
    follows = _note_convention(note) if note else None
    if follows is None:
        why = (" Flip it there: invert_gripper_actions(...) gives 1 - x"
               + (f". The transform's own note says: {note!r}" if note else ""))
    elif follows == (g.close > g.open):
        why = (f" This recording follows the transform's own note ({note!r}), so the code under the note no "
               f"longer does what it says: put the flip back (invert_gripper_actions(...) gives 1 - x)")
    else:
        why = f" The recording is fine: the transform's own note ({note!r}) expects the other convention."
        last = taught.steps[-1].text.strip() if taught.steps else ""
        if m := re.match(r"^(\w+)\s*=\s*invert_gripper_actions\((.*)\)$", last):
            why += (f" For this recording, line {where} becomes: `{m.group(1)} = {m.group(2)}`. {reg.func} serves other "
                    f"keys too, so if you also train on recordings in the note's convention, make the change in a "
                    f"copy of it registered under a new key")
        else:
            why += " Train it under a key whose transform passes this gripper through"
    return (f"{reg.file}:{where}: the model would learn the gripper backwards (closing taught as "
            f"{_fmt(taught.close)}; OpenVLA's convention is {_fmt(WANT_CLOSE)} = close)." + why)


def _deploy(r: SetupResult, ov: OpenVLA, taught: _Taught, scale: _Scale, heads: list[_Head]) -> _Deployed:
    """3. The stack's deploy code: what reaches the robot when the model says close, and when it says open."""
    says = scale.from_model(scale.to_model([taught.close, taught.open], heads[-1]))
    (close, on_close), (open_, on_open) = (ov.deploy_edits(float(v)) for v in says)
    side = _side(ov.env)
    d = _Deployed(close, open_, list(zip(on_close, on_open, strict=False)), side(close) > 0 > side(open_))
    for h in heads:
        sent = ov.deploy(scale.from_model(scale.to_model(taught.values, h)))
        d.agree[h.name] = float(np.mean(((side(sent) > 0) == taught.closed)[taught.clear]))
    ec = G.CONVENTIONS[ENV_CONVENTION[ov.env]]
    lines = [e for e, _ in d.edits]
    r.lines.append("deploy     " + ("; ".join(f"{e.file}:{e.line} {e.text}" for e in lines)
                                    or f"{ov.eval_script} sends the model's action on unchanged"))
    r.lines.append(f"           -> when the demonstrator closed, the robot is sent {_fmt(close)}; when open, "
                   f"{_fmt(open_)}. The {ov.env} env closes at {_fmt(ec.lo if ec.higher_is_open else ec.hi)} ({ec.source})")
    r.lines.append("frames     the robot gets the demonstrator's open/close on "
                   + ", ".join(f"{100 * d.agree[h.name]:.0f}%" + (f" ({h.label})" if h.name != "model" else "")
                               for h in heads)
                   + f" of {int(taught.clear.sum()):,} frames where the demonstrator's gripper is clearly open or closed")
    r.data.update(robot_close=close, robot_open=open_, end_to_end_ok=d.ok, frame_agreement=d.agree,
                  deploy_lines=[e.line for e in lines],
                  deploy_code=[e.text for e in lines], deploy_file=ov.eval_script)
    return d


def _side(env: str) -> Callable[[np.ndarray], np.ndarray]:
    """What the robot of ENV does on a command: above 0 it closes, below 0 it opens, at 0 it does neither."""
    ec = G.CONVENTIONS[ENV_CONVENTION[env]]
    return lambda x: ((ec.lo + ec.hi) / 2 - np.asarray(x)) * (1 if ec.higher_is_open else -1)


def _deploy_fix(ov: OpenVLA, taught: _Taught, robot: _Deployed, scale: _Scale, heads: list[_Head],
                lost: _Head | None) -> str | None:
    if not taught.right_way:
        return "end to end the robot opens when the demonstrator closed: fix the train transform above"
    if robot.close < robot.open:
        way = [np.sign(taught.close - taught.open), *(np.sign(c.value - o.value) for c, o in robot.edits)]
        flips = [robot.edits[i][0] for i in range(len(robot.edits)) if way[i + 1] == -way[i] != 0]
        if flips:
            last = flips[-1]
            return (f"{last.file}:{last.line}: the deploy code flips the gripper again (`{last.text}`) after training "
                    f"already matched OpenVLA's convention")
        return (f"{ov.eval_script}: nothing in the eval script flips the gripper from OpenVLA's {_fmt(WANT_CLOSE)} = close "
                f"to what the {ov.env} env takes: call invert_gripper_action(action) before env.step")
    if lost:
        return None     # the fix for the training side already says why
    lo, hi = sorted(float(v) for v in scale.from_model(scale.to_model([taught.close, taught.open], heads[-1])))
    where = f"{robot.edits[0][0].file}:{robot.edits[0][0].line}" if robot.edits else ov.eval_script
    return (f"{where}: the eval code turns the model's gripper output into a robot command as if it were "
            f"{_fmt(WANT_CLOSE)}..{_fmt(WANT_OPEN)}, but this setup outputs {_fmt(lo)}..{_fmt(hi)}, so the robot gets the "
            f"demonstrator's open/close on only {100 * min(robot.agree.values()):.0f}% of frames. Keep the transform's "
            f"gripper output within {_fmt(WANT_CLOSE)}..{_fmt(WANT_OPEN)}")


def _decision_points(r: SetupResult, ov: OpenVLA, taught: _Taught, scale: _Scale, heads: list[_Head]) -> None:
    """Warn when the value where the robot switches between open and closed is far from the middle of what the model
    is taught: a model that is a little unsure then falls on the wrong side."""
    side = _side(ov.env)
    points: dict[str, dict[str, float]] = {}
    for h in heads:
        if abs(h.open - h.close) < 1e-8:
            continue
        lo, hi = h.close, h.open
        grid = np.linspace(lo, hi, 201)
        states = side(ov.deploy(scale.from_model(grid))) < 0
        flips = np.flatnonzero(states[:-1] != states[1:])
        if len(flips) != 1:
            continue
        lo, hi, first = float(grid[flips[0]]), float(grid[flips[0] + 1]), bool(states[flips[0]])
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            if bool(side(ov.deploy_edits(float(scale.from_model(mid)))[0]) < 0) == first:
                lo = mid
            else:
                hi = mid
        at = 0.5 * (lo + hi)
        share = (at - h.close) / (h.open - h.close)
        points[h.name] = {"threshold": at, "fraction": share}
        if not 0.35 <= share <= 0.65:
            line = f" (line {taught.steps[-1].line})" if taught.steps else ""
            r.warnings.append(
                f"the robot reads anything {'above' if h.open > h.close else 'below'} {_fmt(at)} as open, but your "
                f"{h.label} is taught {_fmt(h.close)} = close and {_fmt(h.open)} = open (decision point at "
                f"{round(100 * share)}% of the span instead of the middle). Keep the transform output in "
                f"{_fmt(WANT_CLOSE)}..{_fmt(WANT_OPEN)}{line}.")
    if points:
        r.data["decision_points"] = points
