"""Will this recording train correctly with this exact training setup?

Gripper path, end to end, using the stack's own code:
  recording (which value closes, read from the physics) -> the stack's train transform ->
  what the model is taught while closing -> the stack's deploy code -> what the robot receives.
Two questions are answered separately:
  1. Does the taught value match the pretrained model's convention? (matters when fine-tuning)
  2. Does a demonstrator's "close" come back out as the robot's "close"? (matters always)"""
from __future__ import annotations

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
    data: dict = field(default_factory=dict)


def _fmt(v: float) -> str:
    return f"{v:+.3g}" if v < 0 else f"{v:.3g}"


def check_openvla(ds: Dataset, repo: str, key: str, env: str | None = None,
                  explicit_gripper: list[str] | None = None) -> SetupResult:
    r = SetupResult("unknown")
    ov = OpenVLA(repo, env)
    reg = ov.registry().get(key)
    if reg is None:
        near = sorted(k for k in ov.registry() if key.split("_")[0] in k)[:6]
        r.lines.append(f"dataset key {key!r} is not in OXE_STANDARDIZATION_TRANSFORMS ({ov.rel(ov.transforms.path)})"
                       + (f"; similar keys: {', '.join(near)}" if near else ""))
        return r
    r.lines.append(f"setup      OpenVLA, dataset key {key!r}: {reg.file}:{reg.line} -> {reg.func} (line {reg.def_line})")

    # 1. which way the recording closes, from the physics (fingers stop on the object)
    info = G.infer(ds, build_context(ds), explicit_gripper)
    eps = [e for e in ds.episodes if e.action is not None and e.length > 20]
    last = eps[0].action.shape[1] - 1 if eps else -1
    g = next((v for v in info.values() if v.get("action_joint") == last), None)
    if g is None or not g["closing"]:
        why = "no gripper joint found" if g is None else f"not enough clear grasps ({g['up']} vs {g['down']} votes)"
        r.lines.append(f"recording  cannot tell which way this recording closes the gripper: {why}")
        return r
    closing = g["closing"]  # +1: a bigger command closes
    lo, hi = g["lo"], g["hi"]
    mid = (lo + hi) / 2
    close_val = hi if closing > 0 else lo
    open_val = lo if closing > 0 else hi
    nv = len([v for v in g["votes"] if v.agree >= 0.7])
    r.lines.append(f"recording  the gripper command '{g['action_name']}' closes at {_fmt(close_val)} and opens at "
                   f"{_fmt(open_val)} (read from {nv} grasps where the fingers stop on the object)")

    # 2. the stack's own train transform, replayed on the recording
    taught_c, taught_o, steps = [], [], []
    try:
        for e in eps:
            out, steps = ov.train_gripper(key, e.action, e.state)
            u = e.action[:, last]
            cm = (u > mid) if closing > 0 else (u < mid)
            if cm.any():
                taught_c.append(np.median(out[cm]))
            if (~cm).any():
                taught_o.append(np.median(out[~cm]))
    except Unsupported as ex:
        r.lines.append(f"train      could not replay {reg.func}: {ex}")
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
    if min(tc, to) < want_c - 0.05 or max(tc, to) > want_o + 0.05:
        r.lines.append(f"range      the gripper reaches training as {_fmt(min(tc, to))}..{_fmt(max(tc, to))}, not "
                       f"{_fmt(want_c)}..{_fmt(want_o)} like pretrained OpenVLA: fine only if your config normalizes "
                       f"the gripper dimension (action_normalization_mask), otherwise rescale it in the transform")
        r.data["gripper_range_differs"] = True
    fn_src = ov.transforms.lines[reg.def_line - 1: reg.def_line + 15]
    note = next((ln.strip() for ln in fn_src if ln.strip().startswith("#") and "gripper" in ln), None)
    if not train_ok:
        where = steps[-1].line if steps else reg.def_line
        r.fixes.append(f"{reg.file}:{where}: the model would learn the gripper backwards (closing taught as "
                       f"{_fmt(tc)}; OpenVLA's convention is {_fmt(want_c)} = close). Flip it there: "
                       f"invert_gripper_actions(...) gives 1 - x"
                       + (f". The transform's own note says: {note!r}, which this recording does not follow"
                          if note else ""))

    # 3. the stack's deploy code: what reaches the robot when the model says close / open
    env_ok = None
    if ov.eval is not None and env in ENV_CONVENTION:
        try:
            robot, calls = ov.deploy([tc, to])
        except Unsupported as ex:
            r.lines.append(f"deploy     could not replay the eval script: {ex}")
            calls, robot = [], None
        if robot is not None:
            ec = G.CONVENTIONS[ENV_CONVENTION[env]]
            env_close_bigger = not ec.higher_is_open
            env_ok = bool((robot[0] > robot[1]) == env_close_bigger)
            r.lines.append("deploy     " + "; ".join(f"{c.file}:{c.line} {c.text}" for c in calls))
            r.lines.append(f"           -> when the demonstrator closed, the robot is sent {_fmt(robot[0])}; when open, "
                           f"{_fmt(robot[1])}. The {env} env closes at "
                           f"{_fmt(ec.hi if env_close_bigger else ec.lo)} ({ec.source})")
            r.data.update(robot_close=float(robot[0]), robot_open=float(robot[1]), end_to_end_ok=env_ok,
                          deploy_lines=[c.line for c in calls], deploy_file=calls[0].file if calls else None)
            if not env_ok:
                r.fixes.append("end to end the robot opens when the demonstrator closed: fix the train transform above"
                               if not train_ok else
                               f"{calls[-1].file}:{calls[-1].line}: the deploy code flips the gripper again "
                               f"(`{calls[-1].text}`) after training already matched OpenVLA's convention")
    bad = (not train_ok) or env_ok is False
    r.status = "mismatch" if bad else "ok"
    if not bad:
        v = ("OK: the gripper reaches the model and the robot the right way round" if env_ok else
             "OK: the model is taught the gripper the right way round (deploy side not checked)")
    elif env_ok is False and not train_ok:
        v = "GRIPPER FLIPPED: the model learns it backwards and the robot opens when the demonstrator closed"
    elif env_ok is False:
        v = "GRIPPER FLIPPED at deploy: training is right, the eval code flips the command the robot gets"
    elif env_ok:
        v = ("MISMATCH with pretrained OpenVLA: the model is taught the opposite of its pretrained gripper "
             "convention; the eval code flips it back, so the robot side comes out right")
    else:
        v = "GRIPPER FLIPPED: the model learns it backwards (deploy side not checked)"
    r.lines.append("verdict    " + v)
    return r
