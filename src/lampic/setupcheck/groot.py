"""GR00T setup-check adapter: modality.json gripper slice + LIBERO eval wrapper deploy replay.

Never imports torch or gr00t. Training-side transforms are explicitly reported as
"train side not checked".
"""
from __future__ import annotations

import ast
import json
import os
from typing import Any

import numpy as np

from ..checks import gripper as G
from ..context import build_context
from ..schema import Dataset
from .check import SetupResult, _fmt
from .pyreplay import Module, Replayer, Step, Unsupported

LIBERO_ENV_REL = os.path.join("gr00t", "eval", "sim", "LIBERO", "libero_env.py")
EMBODIMENT_REL = os.path.join("gr00t", "configs", "data", "embodiment_configs.py")
LIBERO_MODALITY_REL = os.path.join("examples", "LIBERO", "modality.json")


def find_groot_repo(start: str, levels: int = 6) -> str | None:
    """Return the Isaac-GR00T checkout containing START (or START itself), or None."""
    d = os.path.abspath(start)
    for _ in range(levels):
        if os.path.isfile(os.path.join(d, LIBERO_ENV_REL)) or os.path.isfile(os.path.join(d, EMBODIMENT_REL)):
            return d
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    return None


class GR00T:
    def __init__(self, repo: str):
        self.repo = os.path.abspath(repo)
        self.libero_env_path = os.path.join(self.repo, LIBERO_ENV_REL)
        if not os.path.isfile(self.libero_env_path):
            raise FileNotFoundError(f"not a GR00T checkout (missing {LIBERO_ENV_REL}): {self.repo}")
        self.env_mod = Module.parse(self.libero_env_path)

    def rel(self, path: str) -> str:
        try:
            return os.path.relpath(path, self.repo)
        except ValueError:
            return path

    def read_modality(self, dataset_root: str) -> tuple[dict[str, Any] | None, str]:
        """Read meta/modality.json from dataset_root, or fall back to repo's examples/LIBERO/modality.json."""
        ds_mod = os.path.join(dataset_root, "meta", "modality.json")
        if os.path.isfile(ds_mod):
            with open(ds_mod, encoding="utf-8") as f:
                return json.load(f), ds_mod
        repo_mod = os.path.join(self.repo, LIBERO_MODALITY_REL)
        if os.path.isfile(repo_mod):
            with open(repo_mod, encoding="utf-8") as f:
                return json.load(f), self.rel(repo_mod)
        return None, ""

    def replay_libero_deploy(self, close_val: float, open_val: float) -> tuple[float, float, list[Step]]:
        """Replay the action_vector transforms inside LiberoEnv.step() before self._env.step()."""
        step_fn: ast.FunctionDef | None = None
        for node in self.env_mod.tree.body:
            if isinstance(node, ast.ClassDef) and node.name == "LiberoEnv":
                for sub in node.body:
                    if isinstance(sub, ast.FunctionDef) and sub.name == "step":
                        step_fn = sub
                        break
        if step_fn is None:
            raise Unsupported("LiberoEnv.step() not found", self.rel(self.libero_env_path), 1)

        # Collect statements in LiberoEnv.step() between `action_vector = np.concatenate(...)` and `self._env.step(...)`
        body_stmts: list[ast.stmt] = []
        started = False
        for st in step_fn.body:
            src_line = self.env_mod.src(st)
            if not started:
                if "action_vector" in src_line and "concatenate" in src_line:
                    started = True
                continue
            if "self._env.step" in src_line:
                break
            body_stmts.append(st)

        if not started:
            raise Unsupported("action_vector assembly in LiberoEnv.step()", self.rel(self.libero_env_path), step_fn.lineno)

        rep = Replayer([self.env_mod])
        out_vals = []
        steps: list[Step] = []
        for v in (close_val, open_val):
            rep.steps = []
            vec = np.zeros(7, dtype=np.float64)
            vec[-1] = v
            env = {"action_vector": vec}
            rep.block(self.env_mod, body_stmts, env)
            out_vec = np.asarray(env["action_vector"], dtype=np.float64)
            out_vals.append(float(out_vec[-1]))
            steps = list(rep.steps)
        return out_vals[0], out_vals[1], steps


def check_groot(
    ds: Dataset,
    repo: str,
    explicit_gripper: list[str] | None = None,
    closes_at: float | None = None,
    ask=None,
) -> SetupResult:
    """Check GR00T LIBERO deploy-side gripper handling + modality.json slice."""
    r = SetupResult("unknown")
    try:
        gr = GR00T(repo)
    except FileNotFoundError as ex:
        msg = ex.args[0] if ex.args else str(ex)
        r.lines.append(msg)
        r.lines.append(f"verdict    CANNOT TELL: {msg}")
        return r

    modality, mod_src = gr.read_modality(ds.root)
    g_idx: int | None = None
    if modality and isinstance(modality.get("action"), dict) and isinstance(modality["action"].get("gripper"), dict):
        g_spec = modality["action"]["gripper"]
        start = int(g_spec.get("start", 6))
        end = int(g_spec.get("end", start + 1))
        g_idx = start
        r.lines.append(f"setup      GR00T LIBERO ({gr.rel(gr.libero_env_path)}), modality action.gripper=[{start}:{end}] ({mod_src})")
    else:
        r.lines.append(f"setup      GR00T LIBERO ({gr.rel(gr.libero_env_path)}), no modality.json found")

    eps = [e for e in ds.episodes if e.action is not None and e.length > 20]
    if not eps:
        r.lines.append("verdict    CANNOT TELL: no episodes with actions.")
        return r

    act_dim = eps[0].action.shape[1]
    if g_idx is None or g_idx >= act_dim:
        g_idx = act_dim - 1

    info = G.infer(ds, build_context(ds), explicit_gripper)
    g = next((v for v in info.values() if v.get("action_joint") == g_idx), None) or (next(iter(info.values())) if info else None)
    measured = g is not None and bool(g.get("closing"))
    if g is not None:
        lo, hi, name = g["lo"], g["hi"], g["action_name"]
    else:
        a = np.concatenate([e.action[:, g_idx] for e in eps])
        lo, hi = float(np.nanmin(a)), float(np.nanmax(a))
        name = (eps[0].names.get("action") or [f"action[{g_idx}]"] * act_dim)[g_idx]

    if not measured and closes_at is None and ask is not None and hi > lo:
        closes_at = ask(name, lo, hi)
    if not measured and closes_at is None:
        why = "no gripper joint found" if g is None else f"not enough clear grasps ({g['up']} vs {g['down']} votes)"
        r.lines.append(f"recording  cannot tell which way this recording closes the gripper: {why}.")
        r.lines.append(f"verdict    CANNOT TELL: {why}. Pass --closes-at VALUE.")
        return r

    mid = (lo + hi) / 2.0
    closing = (1 if closes_at >= mid else -1) if closes_at is not None else int(g["closing"])
    close_val = hi if closing > 0 else lo
    open_val = lo if closing > 0 else hi
    r.lines.append(f"recording  gripper '{name}' (dim {g_idx}) closes at {_fmt(close_val)} and opens at {_fmt(open_val)}")
    r.lines.append("train      not checked (GR00T training transforms require torch)")

    # Replay deploy wrapper on recording's close/open values
    try:
        dc, do, steps = gr.replay_libero_deploy(close_val, open_val)
    except Unsupported as ex:
        r.lines.append(f"deploy     could not replay {gr.rel(gr.libero_env_path)}: {ex}")
        r.lines.append(f"verdict    CANNOT TELL: {ex}")
        return r

    step_str = "; ".join(f"line {s.line}: {s.text}" for s in steps) or "(pass-through)"
    r.lines.append(f"deploy     {gr.rel(gr.libero_env_path)}: {step_str}")
    r.lines.append(f"           -> LIBERO env.step receives {_fmt(dc)} for close, {_fmt(do)} for open (expects +1 close, -1 open)")

    r.data.update({
        "stack": "groot",
        "train_checked": False,
        "close_val": close_val,
        "open_val": open_val,
        "deploy_close": dc,
        "deploy_open": do,
    })

    if dc < do:
        r.status = "mismatch"
        inv_steps = [s for s in steps if "invert_gripper_action" in s.text]
        loc = f"{gr.rel(gr.libero_env_path)}:{inv_steps[-1].line}" if inv_steps else gr.rel(gr.libero_env_path)
        r.fixes.append(f"check {loc} (deploy sends {_fmt(dc)} for close and {_fmt(do)} for open)")
        r.lines.append(
            f"verdict    GRIPPER FLIPPED at deploy ({loc}): LIBERO receives {_fmt(dc)} for close and {_fmt(do)} "
            f"for open, backwards for LIBERO (-1 open, +1 close) (train side not checked)."
        )
        return r

    r.status = "ok"
    r.lines.append("verdict    OK (deploy side): LIBERO receives the gripper the right way round (train side not checked).")
    return r
