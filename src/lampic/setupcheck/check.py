"""Will this recording train correctly with this exact training setup?

Gripper path, end to end, using the stack's own code:
  recording (which value closes, read from the physics) -> the stack's train transform ->
  what the model is taught while closing -> the stack's deploy code -> what the robot receives.
Two questions are answered separately:
  1. Does the taught value match the pretrained model's convention? (matters when fine-tuning)
  2. Does a demonstrator's "close" come back out as the robot's "close"? (matters always)"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field

import numpy as np

from ..checks import gripper as G
from ..context import build_context
from ..schema import Dataset
from .openvla import OpenVLA
from .pyreplay import Unsupported

ENV_CONVENTION = {"libero": "libero"}   # deploy env -> CONVENTIONS key for the command the env takes


@dataclass
class SetupResult:
    status: str                      # "ok", "mismatch", "unknown"
    lines: list[str] = field(default_factory=list)
    fixes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    data: dict = field(default_factory=dict)


def _fmt(v: float) -> str:
    return f"{v:+.3g}" if v < 0 else f"{v:.3g}"


def open_openvla(repo: str, key: str, env: str | None = None) -> OpenVLA:
    """Read the checkout and find the key before any data is downloaded. Raises with a plain message."""
    import os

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


def check_openvla(ds: Dataset, repo: str, key: str, env: str | None = None,
                  explicit_gripper: list[str] | None = None, closes_at: float | None = None,
                  ask=None) -> SetupResult:
    """ASK(name, lo, hi) -> the closing value or None: asked once when the grasps can't show it."""
    r = SetupResult("unknown")
    try:
        ov = open_openvla(repo, key, env)
    except KeyError as ex:
        r.lines.append(str(ex.args[0]))
        r.lines.append(f"verdict    CANNOT TELL: {ex.args[0]}")
        return r
    reg = ov.registry()[key]
    r.lines.append(f"setup      OpenVLA, dataset key {key!r}: {reg.file}:{reg.line} -> {reg.func} (line {reg.def_line})")

    # 1. which way the recording closes, from the physics (fingers stop on the object)
    info = G.infer(ds, build_context(ds), explicit_gripper)
    eps = [e for e in ds.episodes if e.action is not None and e.length > 20]
    last = eps[0].action.shape[1] - 1 if eps else -1
    g = next((v for v in info.values() if v.get("action_joint") == last), None)
    measured = g is not None and bool(g["closing"])
    why = ("no gripper joint found" if g is None else
           f"not enough clear grasps ({g['up']} vs {g['down']} votes)" if not g["closing"] else "")
    if g is not None:
        lo, hi, name = g["lo"], g["hi"], g["action_name"]
    else:
        a = np.concatenate([e.action[:, last] for e in eps]) if eps else np.zeros(1)
        lo, hi = float(np.nanmin(a)), float(np.nanmax(a))
        name = (eps[0].names.get("action") or [f"action[{last}]"] * (last + 1))[last] if eps else "?"
    anames = (eps[0].names.get("action") or []) if eps else []
    snames = (eps[0].names.get("observation.state") or eps[0].names.get("state") or []) if eps else []
    has_gripper_col = (
        g is not None
        or bool(explicit_gripper)
        or any(G.is_gripper(n) for n in anames)
        or any(G.is_gripper(n) for n in snames)
        or (bool(eps) and eps[0].action.shape[1] >= 7)
    )
    if not has_gripper_col and closes_at is None:
        cols = (anames or [f"action[{i}]" for i in range(eps[0].action.shape[1])]) if eps else []
        col_str = ", ".join(cols) if cols else "none"
        r.lines.append(f"recording  no gripper joint found (action columns: {col_str})")
        r.lines.append(f"verdict    CANNOT TELL: this recording has no gripper joint lampic can find "
                       f"(action columns: {col_str}). setup-check only judges grippers. "
                       f"If the gripper is under another name, pass --gripper NAME.")
        return r
    if not measured and closes_at is None and ask is not None and eps and hi > lo:
        closes_at = ask(name, lo, hi)
    if not measured and closes_at is None:
        r.lines.append(f"recording  cannot tell which way this recording closes the gripper: {why}. If you know "
                       f"which command value closes it, run it in a terminal to be asked, or pass --closes-at VALUE")
        r.lines.append(f"verdict    CANNOT TELL: {why} to see which way this recording closes the gripper. "
                       f"Run it in a terminal to be asked, or pass --closes-at VALUE.")
        return r
    mid = (lo + hi) / 2
    if closes_at is not None:
        closing = 1 if closes_at >= mid else -1
        said = ("you said it closes at " + _fmt(closes_at) + "; "
                + ("the grasps agree" if measured and g["closing"] == closing else
                   "the grasps say the opposite, check that" if measured else
                   f"the grasps here don't show it, {why}"))
    else:
        closing = g["closing"]  # +1: a bigger command closes
    close_val = hi if closing > 0 else lo
    open_val = lo if closing > 0 else hi
    if closes_at is not None:
        src = said
        r.data["closes_at_stated"] = float(closes_at)
        if measured and g["closing"] != closing:
            r.data["stated_disagrees_with_grasps"] = True
    else:
        nv = len([v for v in g["votes"] if v.agree >= 0.7])
        src = f"read from {nv} grasps where the fingers stop on the object"
    r.lines.append(f"recording  the gripper command '{name}' closes at {_fmt(close_val)} and opens at "
                   f"{_fmt(open_val)} ({src})")

    # 2. the stack's own train transform, replayed on the recording
    taught_c, taught_o, steps, xs, cms, us = [], [], [], [], [], []
    try:
        for e in eps:
            out, steps = ov.train_gripper(key, e.action, e.state)
            u = e.action[:, last]
            cm = (u > mid) if closing > 0 else (u < mid)
            xs.append(np.asarray(out, dtype=np.float64))
            cms.append(cm)
            us.append(np.asarray(u, dtype=np.float64))
            if cm.any():
                taught_c.append(np.median(out[cm]))
            if (~cm).any():
                taught_o.append(np.median(out[~cm]))
    except Unsupported as ex:
        r.lines.append(f"train      could not replay {reg.func}: {ex}")
        r.lines.append(f"verdict    CANNOT TELL: could not replay {reg.file}:{reg.def_line} ({ex}).")
        return r
    tc, to = float(np.median(taught_c)), float(np.median(taught_o))
    shown = "; ".join(f"line {s.line}: {s.text}" for s in steps) or "(no gripper operation)"
    r.lines.append(f"train      {shown}")
    r.lines.append(f"           -> the model is taught {_fmt(tc)} while the demonstrator closes, {_fmt(to)} while open")
    conv = G.CONVENTIONS["openvla"]
    want_c, want_o = (conv.lo, conv.hi) if conv.higher_is_open else (conv.hi, conv.lo)
    train_ok = bool((to > tc) == conv.higher_is_open)
    r.lines.append(f"model      pretrained OpenVLA uses {_fmt(want_c)} = close, {_fmt(want_o)} = open ({conv.source})")
    r.data.update(key=key, transform=reg.func, registry_line=reg.line, transform_line=reg.def_line,
                  recording_close=close_val, recording_open=open_val, taught_close=tc, taught_open=to,
                  train_matches_pretrained=train_ok)
    # 2b. what the model actually sees: the config's normalization mask, then the action tokenizer's clip
    #     (OpenVLA's tokens) or no clip (OpenVLA-OFT's L1/diffusion head)
    X, CM, U = np.concatenate(xs), np.concatenate(cms), np.concatenate(us)
    # frames where the demonstrator's command is clearly closed or clearly open (not mid-transition)
    clear = np.abs(U - np.where(CM, close_val, open_val)) <= 0.2 * abs(hi - lo)
    norm, norm_where = ov.gripper_normalization(key)
    tok = ov.token_range()
    heads = ([("token", tok)] if tok else []) + ([("L1/diffusion", None)] if ov.has_regression_head() else [])
    q01, q99 = (float(v) for v in np.quantile(X, [0.01, 0.99]))

    def model_space(x, clip):
        x = np.asarray(x, dtype=np.float64)
        if norm:  # BOUNDS_Q99, as OpenVLA's RLDS dataset uses it; a constant dimension becomes 0
            x = np.zeros_like(x) if q99 - q01 < 1e-8 else np.clip(2 * (x - q01) / (q99 - q01) - 1, -1, 1)
        return np.clip(x, clip[0], clip[1]) if clip else x

    def unnorm(x):
        return 0.5 * (x + 1) * (q99 - q01) + q01 if norm else x

    seen = {name: (float(np.median(model_space(X[CM], c))), float(np.median(model_space(X[~CM], c))))
            for name, c in heads} or {"model": (tc, to)}
    out_of_range = min(tc, to) < want_c - 0.05 or max(tc, to) > want_o + 0.05
    range_unknown = False
    if out_of_range:
        r.data["gripper_range_differs"] = True
        line = (f"range      the gripper reaches training as {_fmt(min(tc, to))}..{_fmt(max(tc, to))}, not "
                f"{_fmt(want_c)}..{_fmt(want_o)} like pretrained OpenVLA. ")
        if norm is None:
            range_unknown = True
            line += (f"Could not read whether your config normalizes the gripper ({norm_where}), so lampic "
                     f"can't tell what the model sees")
        else:
            line += (f"Your config {'normalizes' if norm else 'does not normalize'} the gripper dimension "
                     f"({norm_where})")
            for name, c in heads:
                lo_, hi_ = sorted(seen[name])
                how = (f"the action tokenizer clips to {c[0]:g}..{c[1]:g} ({c[2]})" if c else "no clip")
                line += f"; {name} head: {how}, so the model sees {_fmt(lo_)}..{_fmt(hi_)}"
        r.lines.append(line)
    collapsed = [n for n, (c_, o_) in seen.items() if abs(o_ - c_) < 0.25]
    if collapsed and not range_unknown:
        c_, o_ = seen[collapsed[0]]
        r.fixes.append(f"{reg.file}:{steps[-1].line if steps else reg.def_line}: after "
                       f"{'normalization and ' if norm else ''}the {collapsed[0]} head's range, the model sees "
                       f"{_fmt(c_)} while closing and {_fmt(o_)} while open: it can't tell them apart. "
                       f"Keep the transform's gripper output within {_fmt(want_c)}..{_fmt(want_o)}")
    r.data.update(gripper_normalized=norm, model_sees={n: list(v) for n, v in seen.items()})
    fn_src = ov.transforms.lines[reg.def_line - 1: reg.def_line + 15]
    note = next((ln.strip() for ln in fn_src if ln.strip().startswith("#") and "gripper" in ln), None)
    if not train_ok:
        where = steps[-1].line if steps else reg.def_line
        follows = _note_convention(note) if note else None
        rec_close_bigger = close_val > open_val
        if note and follows is not None and follows == rec_close_bigger:
            why = (f" This recording follows the transform's own note ({note!r}), so the code under the note no "
                   f"longer does what it says: put the flip back (invert_gripper_actions(...) gives 1 - x)")
        elif note and follows is not None:
            last_text = steps[-1].text if steps else ""
            m = re.match(r"^(\w+)\s*=\s*invert_gripper_actions\((.*)\)$", last_text.strip())
            edit = (f" For this recording, line {where} becomes: `{m.group(1)} = {m.group(2)}`" if m else "")
            why = (f" The recording is fine: the transform's own note ({note!r}) expects the other convention."
                   + (edit + f". {reg.func} serves other keys too, so if you also train on recordings in the "
                      f"note's convention, make the change in a copy of it registered under a new key"
                      if edit else " Train it under a key whose transform passes this gripper through"))
        else:
            why = (" Flip it there: invert_gripper_actions(...) gives 1 - x"
                   + (f". The transform's own note says: {note!r}" if note else ""))
        r.fixes.append(f"{reg.file}:{where}: the model would learn the gripper backwards (closing taught as "
                       f"{_fmt(tc)}; OpenVLA's convention is {_fmt(want_c)} = close)." + why)

    # 3. the stack's deploy code: what reaches the robot when the model says close / open
    env_ok, robot = None, None
    if ov.eval is not None and env in ENV_CONVENTION and not range_unknown:
        first = heads[0][1] if heads else None
        try:
            robot, calls = ov.deploy(list(unnorm(model_space([tc, to], first))))
            frames = {name: ov.deploy(unnorm(model_space(X, c)))[0] for name, c in heads} or \
                {"model": ov.deploy(X)[0]}
        except Unsupported as ex:
            r.lines.append(f"deploy     could not replay the eval script: {ex}")
            calls, robot = [], None
        if robot is not None:
            ec = G.CONVENTIONS[ENV_CONVENTION[env]]
            env_close_bigger = not ec.higher_is_open
            emid = (ec.lo + ec.hi) / 2
            agree = {n: float(np.mean((((f > emid) if env_close_bigger else (f < emid)) == CM)[clear]))
                     for n, f in frames.items()}
            env_ok = bool(min(agree.values()) >= 0.95)
            r.lines.append("deploy     " + "; ".join(f"{c.file}:{c.line} {c.text}" for c in calls))
            r.lines.append(f"           -> when the demonstrator closed, the robot is sent {_fmt(robot[0])}; when open, "
                           f"{_fmt(robot[1])}. The {env} env closes at "
                           f"{_fmt(ec.hi if env_close_bigger else ec.lo)} ({ec.source})")
            r.lines.append("frames     the robot gets the demonstrator's open/close on "
                           + ", ".join(f"{100 * a:.0f}%" + (f" ({n} head)" if n != "model" else "")
                                       for n, a in agree.items())
                           + f" of {int(clear.sum()):,} frames where the demonstrator's gripper is clearly "
                           f"open or closed")
            r.data.update(robot_close=float(robot[0]), robot_open=float(robot[1]), end_to_end_ok=env_ok,
                          frame_agreement=agree,
                          deploy_lines=[c.line for c in calls], deploy_file=calls[0].file if calls else None)
            if not env_ok:
                if not train_ok:
                    msg = "end to end the robot opens when the demonstrator closed: fix the train transform above"
                elif robot[0] < robot[1]:
                    msg = (f"{calls[-1].file}:{calls[-1].line}: the deploy code flips the gripper again "
                           f"(`{calls[-1].text}`) after training already matched OpenVLA's convention")
                elif collapsed:
                    msg = None   # the fix above already says why
                else:
                    outs = sorted(float(v) for v in unnorm(model_space([tc, to], first)))
                    msg = (f"{calls[0].file}:{calls[0].line}: the eval code turns the model's gripper output into "
                           f"a robot command as if it were {_fmt(want_c)}..{_fmt(want_o)}, but this setup outputs "
                           f"{_fmt(outs[0])}..{_fmt(outs[1])}, so the robot gets the demonstrator's open/close on "
                           f"only {100 * min(agree.values()):.0f}% of frames. Keep the transform's gripper output "
                           f"within {_fmt(want_c)}..{_fmt(want_o)}")
                if msg:
                    r.fixes.append(msg)
    bad = (not train_ok) or env_ok is False or bool(collapsed and not range_unknown)
    if not bad and not range_unknown and ov.eval is not None and env in ENV_CONVENTION and robot is not None:
        ec = G.CONVENTIONS[ENV_CONVENTION[env]]
        env_close_bigger = not ec.higher_is_open
        emid = (ec.lo + ec.hi) / 2
        dp_info: dict[str, dict[str, float]] = {}
        head_list = heads or [("model", None)]
        for hname, _clip in head_list:
            c_seen, o_seen = seen[hname]
            if abs(o_seen - c_seen) < 1e-8:
                continue
            grid = np.linspace(c_seen, o_seen, 201)
            try:
                swept, _ = ov.deploy(unnorm(grid))
            except Unsupported:
                continue
            is_open = (swept < emid) if env_close_bigger else (swept > emid)
            flips = np.where(is_open[:-1] != is_open[1:])[0]
            if len(flips) != 1:
                continue
            idx = int(flips[0])
            lo_g, hi_g = float(grid[idx]), float(grid[idx + 1])
            lo_open = bool(is_open[idx])
            for _ in range(12):
                mid_g = 0.5 * (lo_g + hi_g)
                mid_out = float(ov.deploy(unnorm(np.array([mid_g])))[0][0])
                mid_open = (mid_out < emid) if env_close_bigger else (mid_out > emid)
                if mid_open == lo_open:
                    lo_g = mid_g
                else:
                    hi_g = mid_g
            thresh = float(0.5 * (lo_g + hi_g))
            frac = float((thresh - c_seen) / (o_seen - c_seen))
            dp_info[hname] = {"threshold": thresh, "fraction": float(frac)}
            if frac < 0.35 or frac > 0.65:
                cmp_word = "above" if o_seen > c_seen else "below"
                hlabel = f"{hname} head" if hname != "model" else "model"
                where_line = f" (line {steps[-1].line})" if steps else ""
                r.warnings.append(
                    f"the robot reads anything {cmp_word} {_fmt(thresh)} as open, but your {hlabel} is taught "
                    f"{_fmt(c_seen)} = close and {_fmt(o_seen)} = open (decision point at {round(100 * frac)}% "
                    f"of the span instead of the middle). Keep the transform output in "
                    f"{_fmt(want_c)}..{_fmt(want_o)}{where_line}."
                )
        if dp_info:
            r.data["decision_points"] = dp_info

    r.status = "mismatch" if bad else ("unknown" if range_unknown else "ok")
    if range_unknown and not bad:
        v = ("CANNOT TELL: the direction is right, but the gripper is outside OpenVLA's range and lampic "
             "could not read whether your config normalizes it (see the range line)")
    elif not bad:
        if r.warnings:
            nw = len(r.warnings)
            v = (f"OK, {nw} warning{'s' if nw != 1 else ''}: "
                 f"the gripper reaches the model and the robot the right way round")
        else:
            v = ("OK: the gripper reaches the model and the robot the right way round" if env_ok else
                 "OK: the model is taught the gripper the right way round (deploy side not checked)")
    elif collapsed and train_ok:
        v = "GRIPPER LOST: the model can't tell open from closed after your config's scaling (see fix)"
    elif env_ok is False and not train_ok:
        v = "GRIPPER FLIPPED: the model learns it backwards and the robot opens when the demonstrator closed"
    elif env_ok is False and robot is not None and robot[0] < robot[1]:
        v = "GRIPPER FLIPPED at deploy: training is right, the eval code flips the command the robot gets"
    elif env_ok is False:
        v = "GRIPPER WRONG at deploy: the robot doesn't get the demonstrator's open/close (see frames)"
    elif env_ok:
        v = ("MISMATCH with pretrained OpenVLA: the model is taught the opposite of its pretrained gripper "
             "convention; the eval code flips it back, so the robot side comes out right")
    else:
        v = "GRIPPER FLIPPED: the model learns it backwards (deploy side not checked)"
    r.lines.append("verdict    " + v)
    return r
