"""OpenVLA: read the user's own checkout and replay its gripper path on a recording.

Train side: the dataset key -> OXE_STANDARDIZATION_TRANSFORMS entry -> that transform function,
run on the recording's actions (prismatic/vla/datasets/rlds/oxe/transforms.py).
Deploy side: everything the eval script does to the action between the model and env.step, for
model_family == "openvla" (experiments/robot/<env>/run_<env>_eval.py, robot_utils.py)."""
from __future__ import annotations

import ast
import os
from dataclasses import dataclass

import numpy as np

from .evalpath import Edit, EvalPath
from .pyreplay import Module, Replayer, StandIn, Step, Unsupported, body_hash, relative, stored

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
# The published functions that the two above stand for (body_hash). An edited one is not them.
PUBLISHED = {"binarize_gripper_actions": "c7404d5efde4c341", "rel2abs_gripper_actions": "655c71c80469f17d"}
REGISTRY = "OXE_STANDARDIZATION_TRANSFORMS"


@dataclass
class Registry:
    key: str
    func: str
    file: str
    line: int          # registry entry
    def_line: int      # transform function


class OpenVLA:
    def __init__(self, repo: str, env: str | None = None):
        self.repo = repo
        missing = [rel for rel in (TRANSFORMS, DATA_UTILS) if not self._has(rel)]
        if missing:
            raise FileNotFoundError(f"not an OpenVLA checkout (missing {', '.join(missing)}): {repo}")
        self.transforms = self._read(TRANSFORMS)
        self.data_utils = self._read(DATA_UTILS)
        self.natives = {n: f for n, f in NATIVES.items() if all(
            body_hash(m.funcs[n]) == PUBLISHED[n] for m in (self.transforms, self.data_utils) if n in m.funcs)}
        self.env = env
        script = EVAL_SCRIPTS.get(env or "")
        self.eval_script = script if script and self._has(script) else None
        self._path: EvalPath | None = None

    def _has(self, rel: str) -> bool:
        return os.path.isfile(os.path.join(self.repo, rel))

    def _read(self, rel: str) -> Module:
        return Module.parse(os.path.join(self.repo, rel), self.repo)

    def _opt(self, rel: str) -> Module | None:
        return self._read(rel) if self._has(rel) else None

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
        return self._has(ACTION_HEADS)

    def rel(self, path: str) -> str:
        return relative(path, self.repo)

    # ---- train side
    def registry(self) -> dict[str, Registry]:
        """What each dataset key stands for once the file has been read to its end."""
        out: dict[str, Registry] = {}
        rel, m = self.rel(self.transforms.path), self.transforms

        def put(k: ast.expr | None, v: ast.expr) -> None:
            if not isinstance(k, ast.Constant):
                raise Unsupported(f"this line, which adds to {REGISTRY}", rel, v.lineno)
            fn = m.funcs.get(v.id) if isinstance(v, ast.Name) else None
            out[k.value] = Registry(k.value, ast.unparse(v), rel, k.lineno, fn.lineno if fn else 0)

        for st in m.tree.body:
            if REGISTRY not in stored(st) and not (
                    isinstance(st, ast.Expr) and any(isinstance(n, ast.Name) and n.id == REGISTRY for n in ast.walk(st))
                    and not (isinstance(st.value, ast.Call) and ast.unparse(st.value.func) == "print")):
                continue
            target = st.targets[0] if isinstance(st, ast.Assign) else getattr(st, "target", None)
            call = st.value if isinstance(st, ast.Expr) else None
            if isinstance(target, ast.Name) and isinstance(st.value, ast.Dict):
                if not isinstance(st, ast.AugAssign):
                    out.clear()
                table = st.value
            elif isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
                put(target.slice, st.value)
                continue
            elif isinstance(call, ast.Call) and ast.unparse(call.func) == f"{REGISTRY}.update" and len(call.args) == 1 \
                    and not call.keywords and isinstance(call.args[0], ast.Dict):
                table = call.args[0]
            else:
                raise Unsupported(f"this line, which changes {REGISTRY}", rel, st.lineno)
            for k, v in zip(table.keys, table.values, strict=True):
                put(k, v)
        return out

    def train_gripper(self, key: str, action: np.ndarray, state: np.ndarray | None) -> tuple[np.ndarray, list[Step]]:
        out, steps = self.train_action(key, action, state)
        return out[:, -1], steps

    def train_action(self, key: str, action: np.ndarray, state: np.ndarray | None) -> tuple[np.ndarray, list[Step]]:
        """What the model is taught, every column of it, and the lines that made it."""
        reg = self.registry().get(key)
        if reg is None:
            raise KeyError(key)
        fn = self.transforms.funcs.get(reg.func)
        if fn is None:
            raise Unsupported(f"{reg.func}, which is not a function of this file", reg.file, reg.line)
        rp = Replayer([self.transforms, self.data_utils], self.natives, tensors=True)
        traj = {"action": np.array(action, dtype=np.float64),
                "observation": {} if state is None else {"state": np.array(state, dtype=np.float64)}}
        traj = rp.call_function(reg.func, [traj])      # the pipeline goes on with what it returns
        if not isinstance(traj, dict) or not isinstance(traj.get("action"), np.ndarray):
            raise Unsupported(f'{reg.func}(), which returns no trajectory with an "action"', reg.file, reg.def_line)
        out = np.asarray(traj["action"], dtype=np.float64)
        if out.ndim != 2:
            raise Unsupported("an action that is not a 2-D array after the transform", reg.file, reg.def_line)
        if len(out) != len(action) or not np.isfinite(out[:, -1]).all():
            raise Unsupported("a transform that drops frames or gives a gripper value that is not a number",
                              reg.file, reg.def_line)
        end = max(getattr(n, "lineno", 0) for n in ast.walk(fn))
        steps, seen = [], set()
        for s in rp.steps:
            if s.file == self.transforms.path and fn.lineno <= s.line <= end and (s.line, s.text) not in seen:
                seen.add((s.line, s.text))
                steps.append(s)
        return out, steps

    # ---- deploy side
    def deploy_edits(self, value: float, width: int = 7) -> tuple[float, list[Edit]]:
        """(the gripper command env.step() gets when the model says VALUE, the lines that made it)."""
        a = np.zeros(width)
        a[-1] = value
        out, edits = self.deploy_action(a)
        return float(out[-1]), edits

    def deploy_action(self, action: np.ndarray) -> tuple[np.ndarray, list[Edit]]:
        """(what env.step() gets when the model says ACTION, the lines that made it)."""
        if self._path is None:
            assert self.eval_script is not None
            helpers = [m for m in [self._opt(ROBOT_UTILS)] if m is not None]
            cfg = StandIn(model_family="openvla")
            self._path = EvalPath(self._read(self.eval_script), helpers, {"cfg": cfg, "args": cfg}, self.natives)
        return self._path.run(np.array(action, dtype=np.float64))

    def deploy(self, values: np.ndarray, most: int = 2000) -> np.ndarray:
        """The gripper command for each of VALUES. The script handles one action at a time, so each different value
        is replayed once; with more than MOST of them, each takes the result of the nearest of MOST steps."""
        values = np.asarray(values, dtype=np.float64)
        distinct, back = np.unique(values, return_inverse=True)
        if len(distinct) > most:
            distinct = np.linspace(distinct[0], distinct[-1], most)
            back = np.rint((values - distinct[0]) / (distinct[1] - distinct[0])).astype(int)
        return np.array([self.deploy_edits(v)[0] for v in distinct])[back.reshape(-1)]
