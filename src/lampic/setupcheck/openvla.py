"""OpenVLA: read the user's own checkout and replay its gripper path on a recording.

Train side: the dataset key -> OXE_STANDARDIZATION_TRANSFORMS entry -> that transform function,
run on the recording's actions (prismatic/vla/datasets/rlds/oxe/transforms.py).
Deploy side: the `action = f(action)` calls the eval script makes before env.step, for
model_family == "openvla" (experiments/robot/<env>/run_<env>_eval.py, robot_utils.py)."""
from __future__ import annotations

import ast
import os
from dataclasses import dataclass

import numpy as np

from .pyreplay import Module, Replayer, Step, Unsupported

TRANSFORMS = "prismatic/vla/datasets/rlds/oxe/transforms.py"
DATA_UTILS = "prismatic/vla/datasets/rlds/utils/data_utils.py"
ROBOT_UTILS = "experiments/robot/robot_utils.py"
CONFIGS = "prismatic/vla/datasets/rlds/oxe/configs.py"
MATERIALIZE = "prismatic/vla/datasets/rlds/oxe/materialize.py"
TOKENIZER = "prismatic/vla/action_tokenizer.py"
ACTION_HEADS = "prismatic/models/action_heads.py"   # OpenVLA-OFT: L1 / diffusion heads, no token clip
EVAL_SCRIPTS = {"libero": "experiments/robot/libero/run_libero_eval.py",
                "bridge": "experiments/robot/bridge/run_bridgev2_eval.py"}


# data_utils.py writes these two with tf.scan/tf.cond; the loops below are the ones their
# docstrings and bodies spell out (prismatic/vla/datasets/rlds/utils/data_utils.py).
def binarize_gripper_actions(actions):
    a = np.asarray(actions, dtype=np.float64)
    open_m, closed_m = a > 0.95, a < 0.05
    out = np.empty_like(a)
    carry = a[-1]
    for i in reversed(range(len(a))):
        if not (open_m[i] or closed_m[i]):
            out[i] = carry
        else:
            carry = float(open_m[i])
            out[i] = carry
    return out


def rel2abs_gripper_actions(actions):
    a = np.asarray(actions, dtype=np.float64)
    th = np.where(a < -0.1, 1, np.where(a > 0.1, -1, 0))
    nz = np.nonzero(th)[0]
    start = -th[nz[0]] if len(nz) else 1
    start = 1 if start == 0 else start
    out = np.empty(len(a))
    carry = start
    for i in range(len(a)):
        if th[i] != 0:
            carry = th[i]
        out[i] = carry
    return out / 2 + 0.5


def _bool_list(node):
    """[True] * 6 + [False] and friends, without eval."""
    if isinstance(node, ast.List) and all(isinstance(e, ast.Constant) for e in node.elts):
        return [e.value for e in node.elts]
    if isinstance(node, ast.BinOp):
        a, b = node.left, node.right
        if isinstance(node.op, ast.Add):
            la, lb = _bool_list(a), _bool_list(b)
            return la + lb if la is not None and lb is not None else None
        if isinstance(node.op, ast.Mult) and isinstance(b, ast.Constant) and isinstance(b.value, int):
            la = _bool_list(a)
            return la * b.value if la is not None else None
    return None


NATIVES = {"binarize_gripper_actions": binarize_gripper_actions,
           "rel2abs_gripper_actions": rel2abs_gripper_actions}


@dataclass
class Registry:
    key: str
    func: str
    file: str
    line: int          # registry entry
    def_line: int      # transform function


@dataclass
class DeployCall:
    func: str
    file: str
    line: int
    text: str


class OpenVLA:
    def __init__(self, repo: str, env: str | None = None):
        self.repo = repo
        p = lambda rel: os.path.join(repo, rel)  # noqa: E731
        missing = [rel for rel in (TRANSFORMS, DATA_UTILS) if not os.path.isfile(p(rel))]
        if missing:
            raise FileNotFoundError(f"not an OpenVLA checkout (missing {', '.join(missing)}): {repo}")
        self.transforms = Module.parse(p(TRANSFORMS))
        self.data_utils = Module.parse(p(DATA_UTILS))
        self.robot_utils = Module.parse(p(ROBOT_UTILS)) if os.path.isfile(p(ROBOT_UTILS)) else None
        self.env = env
        ev = EVAL_SCRIPTS.get(env or "")
        self.eval = Module.parse(p(ev)) if ev and os.path.isfile(p(ev)) else None

    def _opt(self, rel: str):
        path = os.path.join(self.repo, rel)
        return Module.parse(path) if os.path.isfile(path) else None

    # ---- what happens to the gripper value between the transform and the model
    def gripper_normalization(self, key: str) -> tuple[bool | None, str]:
        """Does the user's config normalize the gripper dimension? OXE_DATASET_CONFIGS[key] gives the
        action encoding; materialize.py sets action_normalization_mask per encoding."""
        cfg, mat = self._opt(CONFIGS), self._opt(MATERIALIZE)
        if cfg is None or mat is None:
            return None, "configs.py or materialize.py not found"
        enc = None
        for node in ast.walk(cfg.tree):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict) and any(
                    getattr(t, "id", "") == "OXE_DATASET_CONFIGS" for t in node.targets):
                for k, v in zip(node.value.keys, node.value.values, strict=False):
                    if isinstance(k, ast.Constant) and k.value == key and isinstance(v, ast.Dict):
                        for kk, vv in zip(v.keys, v.values, strict=False):
                            if isinstance(kk, ast.Constant) and kk.value == "action_encoding":
                                enc = getattr(vv, "attr", None)
        if enc is None:
            return None, f"no action_encoding for {key!r} in {CONFIGS}"
        for node in ast.walk(mat.tree):
            if isinstance(node, ast.If) and f"ActionEncoding.{enc}" in ast.unparse(node.test):
                for st in node.body:
                    if (isinstance(st, ast.Assign) and isinstance(st.targets[0], ast.Subscript)
                            and getattr(st.targets[0].slice, "value", None) == "action_normalization_mask"):
                        m = _bool_list(st.value)
                        if m:
                            return bool(m[-1]), f"{MATERIALIZE}:{st.lineno} {ast.unparse(st)} ({enc})"
        return None, f"{MATERIALIZE} sets no action_normalization_mask for {enc}"

    def token_range(self) -> tuple[float, float, str] | None:
        """The action tokenizer clips every action dimension to [min_action, max_action]."""
        tok = self._opt(TOKENIZER)
        cls = tok and next((n for n in ast.walk(tok.tree) if isinstance(n, ast.ClassDef)
                            and n.name == "ActionTokenizer"), None)
        init = cls and next((n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
        if not init:
            return None
        names = [a.arg for a in init.args.args]
        defaults = dict(zip(names[len(names) - len(init.args.defaults):], init.args.defaults, strict=False))
        lo, hi = defaults.get("min_action"), defaults.get("max_action")
        if not isinstance(lo, ast.Constant) and isinstance(lo, ast.UnaryOp) and isinstance(lo.operand, ast.Constant):
            lo = ast.Constant(-lo.operand.value)
        if not (isinstance(lo, ast.Constant) and isinstance(hi, ast.Constant)):
            return None
        clip = next((n for n in ast.walk(cls) if isinstance(n, ast.Call) and "clip" in ast.unparse(n.func)), None)
        return float(lo.value), float(hi.value), f"{TOKENIZER}:{clip.lineno if clip else init.lineno}"

    def has_regression_head(self) -> bool:
        return os.path.isfile(os.path.join(self.repo, ACTION_HEADS))

    def rel(self, path: str) -> str:
        return os.path.relpath(path, self.repo)

    # ---- train side
    def registry(self) -> dict[str, Registry]:
        out: dict[str, Registry] = {}
        for node in ast.walk(self.transforms.tree):
            if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "OXE_STANDARDIZATION_TRANSFORMS"
                                                    for t in node.targets) and isinstance(node.value, ast.Dict):
                for k, v in zip(node.value.keys, node.value.values, strict=False):
                    if isinstance(k, ast.Constant) and isinstance(v, ast.Name):
                        fn = self.transforms.funcs.get(v.id)
                        out[k.value] = Registry(k.value, v.id, self.rel(self.transforms.path), k.lineno,
                                                fn.lineno if fn else 0)
        return out

    def train_gripper(self, key: str, action: np.ndarray, state: np.ndarray | None) -> tuple[np.ndarray, list[Step]]:
        reg = self.registry().get(key)
        if reg is None:
            raise KeyError(key)
        rp = Replayer([self.transforms, self.data_utils], NATIVES)
        traj = {"action": np.array(action, dtype=np.float64),
                "observation": {"state": None if state is None else np.array(state, dtype=np.float64)}}
        rp.call_function(reg.func, [traj])
        out = np.asarray(traj["action"], dtype=np.float64)
        if out.ndim != 2:
            raise Unsupported("an action that is not a 2-D array after the transform", reg.file, reg.def_line)
        fn = self.transforms.funcs[reg.func]
        end = max(getattr(n, "lineno", 0) for n in ast.walk(fn))
        steps, seen = [], set()
        for s in rp.steps:
            if s.file == self.transforms.path and fn.lineno <= s.line <= end and (s.line, s.text) not in seen:
                seen.add((s.line, s.text))
                steps.append(s)
        return out[:, -1], steps

    # ---- deploy side
    def deploy_calls(self) -> list[DeployCall]:
        """`action = f(action, ...)` in the eval script, in source order, where f is a robot_utils
        function and the call is not inside a branch for another model family."""
        if self.eval is None or self.robot_utils is None:
            return []
        calls: list[DeployCall] = []

        def visit(nodes, blocked):
            for st in nodes:
                if isinstance(st, ast.If):
                    t = ast.unparse(st.test)
                    other = "model_family" in t and '"openvla"' not in t and "'openvla'" not in t
                    visit(st.body, blocked or other)
                    visit(st.orelse, blocked)
                    continue
                if (not blocked and isinstance(st, ast.Assign) and isinstance(st.value, ast.Call)
                        and getattr(st.value.func, "id", None) in self.robot_utils.funcs
                        and st.value.args and getattr(st.value.args[0], "id", None) == "action"
                        and any(getattr(t, "id", None) == "action" for t in st.targets)):
                    calls.append(DeployCall(st.value.func.id, self.rel(self.eval.path), st.lineno, self.eval.src(st)))
                for name in ("body", "orelse", "finalbody", "handlers"):
                    sub = getattr(st, name, None)
                    if isinstance(sub, list) and sub and not isinstance(st, ast.If):
                        visit(sub, blocked)
        visit(self.eval.tree.body, False)
        return calls

    def deploy(self, model_values: list[float], width: int = 7) -> tuple[np.ndarray, list[DeployCall]]:
        calls = self.deploy_calls()
        a = np.zeros((len(model_values), width))
        a[:, -1] = model_values
        rp = Replayer([self.robot_utils], NATIVES)
        for c in calls:
            st = next(n for n in ast.walk(self.eval.tree) if isinstance(n, ast.Assign) and n.lineno == c.line)
            kwargs = {k.arg: rp.expr(self.eval, k.value, {}) for k in st.value.keywords if k.arg}
            a = rp.call_function(c.func, [a], kwargs)
        return a[:, -1], calls
