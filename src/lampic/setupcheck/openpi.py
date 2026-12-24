"""OpenPI setup-check adapter: read TrainConfig, DataConfig, policy Inputs/Outputs, and eval script via AST + pyreplay.

Never imports jax, flax, torch, or openpi. Anything that cannot be read from the user's code
raises Unsupported with the exact file and line (exit 2).
"""
from __future__ import annotations

import ast
import operator
import os
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..checks.gripper import is_gripper
from ..checks.norm import load_norm_stats
from ..schema import Dataset
from .evalpath import EvalPath
from .groot import libero_fault
from .pyreplay import Module, Replayer, StandIn, Step, Unsupported, find_up, relative
from .recording import Gripper, NotTold, closes_line, how_known, read_gripper
from .result import SetupResult
from .result import fmt as _fmt

CONFIG_REL = "src/openpi/training/config.py"
POLICIES_DIR_REL = "src/openpi/policies"
LIBERO_EVAL_REL = "examples/libero/main.py"


def find_openpi_repo(start: str) -> str | None:
    """Return the OpenPI checkout containing START (or START itself), or None."""
    return find_up(start, lambda d: os.path.isfile(os.path.join(d, CONFIG_REL)))


def make_bool_mask(*dims: int) -> tuple[bool, ...]:
    """OpenPI's _transforms.make_bool_mask: positive k -> k Trues, negative -k -> k Falses."""
    out: list[bool] = []
    for d in dims:
        if d > 0:
            out.extend([True] * d)
        else:
            out.extend([False] * (-d))
    return tuple(out)


class _Unknown:
    """A setting whose value Lampic can't read."""

    def __bool__(self) -> bool:
        return False


UNKNOWN = _Unknown()
_COMPARE = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Is: operator.eq, ast.IsNot: operator.ne,
            ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b,
            ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge}


@dataclass
class TrainConfigSpec:
    name: str
    line: int
    data_cls: str
    data_line: int
    data_kwargs: dict[str, Any] = field(default_factory=dict)
    data_node: ast.Call | None = None
    model: tuple[str, Any, bool] = ("PI0", UNKNOWN, True)


@dataclass
class PipelineSpec:
    config_name: str
    config_file: str
    config_line: int
    data_cls: str
    data_line: int
    repo_id: str | None
    policy_module: str | None
    inputs_cls: str | None
    outputs_cls: str | None
    inputs_kwargs: dict[str, Any] = field(default_factory=dict)
    outputs_kwargs: dict[str, Any] = field(default_factory=dict)
    delta_mask: tuple[bool, ...] | None = None
    delta_line: int | None = None
    repack_actions_key: str = "actions"
    repack_state_key: str = "state"
    unread: list[str] = field(default_factory=list)     # transforms behind a condition lampic can't evaluate
    undone: bool = True         # does AbsoluteActions turn the differences back into commands at deploy?


_MODEL_TYPES = ("PI0", "PI05", "PI0_FAST")
# transforms that leave the numbers of the action alone, or that are read on their own
_KNOWN_TRANSFORMS = {"DeltaActions", "AbsoluteActions", "RepackTransform", "PadStatesAndActions", "ResizeImages",
                     "InjectDefaultPrompt", "TokenizePrompt"}


def _literal(node: ast.AST) -> tuple[bool, Any]:
    """(is it a plain value written out in the code, the value)."""
    try:
        return True, ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return False, None


class OpenPI:
    def __init__(self, repo: str):
        self.repo = os.path.abspath(repo)
        self.config_path = os.path.join(self.repo, CONFIG_REL)
        if not os.path.isfile(self.config_path):
            raise FileNotFoundError(f"not an OpenPI checkout (missing {CONFIG_REL}): {self.repo}")
        self.config_mod = Module.parse(self.config_path, self.repo)
        self._configs: dict[str, TrainConfigSpec] | None = None
        self._classes: dict[str, ast.ClassDef] | None = None
        given: dict[str, int] = {}
        for n in ast.walk(self.config_mod.tree):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                given[n.id] = given.get(n.id, 0) + 1
        self.constants = {t.id: v for st in self.config_mod.tree.body if isinstance(st, ast.Assign) and len(st.targets) == 1
                          and isinstance(t := st.targets[0], ast.Name) and given[t.id] == 1
                          for ok, v in [_literal(st.value)] if ok}

    def _setting(self, node: ast.expr, fields: dict[str, Any], model: tuple[str, Any, bool] = ("PI0", UNKNOWN, True)) -> Any:
        """The value of NODE where a config is put together, or UNKNOWN. MODEL: see _model."""
        ok, v = _literal(node)
        if ok:
            return v
        if isinstance(node, ast.Name):
            return self.constants.get(node.id, UNKNOWN)
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id == "self":
                return fields.get(node.attr, UNKNOWN)
            if node.attr in _MODEL_TYPES and ast.unparse(node.value).endswith("ModelType"):
                return node.attr
            if node.attr in ("model_type", "action_dim"):
                return model[node.attr == "action_dim"]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            v = self._setting(node.operand, fields, model)
            return UNKNOWN if v is UNKNOWN else not v
        if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            values = [self._setting(e, fields, model) for e in node.elts]
            return UNKNOWN if UNKNOWN in values else tuple(values) if isinstance(node, ast.Tuple) else values
        if isinstance(node, ast.BoolOp):
            ends = isinstance(node.op, ast.Or)      # the value that settles it: one True for `or`, one False for `and`
            values = [self._setting(v, fields, model) for v in node.values]
            settled = next((v for v in values if v is not UNKNOWN and bool(v) == ends), UNKNOWN)
            return settled if settled is not UNKNOWN or UNKNOWN in values else values[-1]
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _COMPARE:
            if not model[2] and any(isinstance(n, ast.Attribute) and n.attr in ("model_type", "action_dim") for n in ast.walk(node)):
                return UNKNOWN
            a, b = (self._setting(v, fields, model) for v in (node.left, node.comparators[0]))
            if a is UNKNOWN or b is UNKNOWN:
                return UNKNOWN
            try:
                return _COMPARE[type(node.ops[0])](a, b)
            except TypeError:       # "delta" < 3
                return UNKNOWN
        return UNKNOWN

    @staticmethod
    def _model(node: ast.AST | None) -> tuple[str, Any, bool]:
        """(which of OpenPI's models a TrainConfig trains, how many numbers its actions have, is that sure?)."""
        if not isinstance(node, ast.Call):
            return "PI0", UNKNOWN, node is None
        sure = all(k.arg and _literal(k.value)[0] for k in node.keywords)
        kw = {k.arg: _literal(k.value)[1] for k in node.keywords if k.arg}
        kind = "PI0_FAST" if "FAST" in ast.unparse(node.func) else "PI05" if kw.get("pi05") else "PI0"
        return kind, kw.get("action_dim") or 32, sure

    def rel(self, path: str) -> str:
        return relative(path, self.repo)

    def classes(self) -> dict[str, ast.ClassDef]:
        if self._classes is None:
            self._classes = {
                n.name: n for n in self.config_mod.tree.body if isinstance(n, ast.ClassDef)
            }
        return self._classes

    def configs(self) -> dict[str, TrainConfigSpec]:
        if self._configs is not None:
            return self._configs
        out: dict[str, TrainConfigSpec] = {}
        for node in ast.walk(self.config_mod.tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            fn_name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else None)
            if fn_name != "TrainConfig":
                continue
            kw = {k.arg: k.value for k in node.keywords if k.arg}
            if "name" not in kw:
                continue
            ok, cname = _literal(kw["name"])
            if not ok or not isinstance(cname, str):
                continue
            data_node = kw.get("data")
            data_cls = ""
            data_line = node.lineno
            data_kwargs: dict[str, Any] = {}
            if isinstance(data_node, ast.Call):
                df = data_node.func
                data_cls = df.id if isinstance(df, ast.Name) else (df.attr if isinstance(df, ast.Attribute) else "")
                data_line = data_node.lineno
                for dk in data_node.keywords:
                    if dk.arg:
                        data_kwargs[dk.arg] = self._setting(dk.value, {})
            out[cname] = TrainConfigSpec(
                name=cname,
                line=node.lineno,
                data_cls=data_cls,
                data_line=data_line,
                data_kwargs=data_kwargs,
                data_node=data_node if isinstance(data_node, ast.Call) else None,
                model=self._model(kw.get("model")),
            )
        self._configs = out
        return out

    def match_config(self, source: str) -> tuple[str | None, list[str]]:
        """Try to match SOURCE against TrainConfig repo_id or name."""
        cfgs = self.configs()
        src_l = source.strip().lower()
        exact = [name for name, sp in cfgs.items() if str(sp.data_kwargs.get("repo_id") or "").lower() == src_l]
        if len(exact) == 1:
            return exact[0], []
        if len(exact) > 1:
            return None, sorted(exact)
        # Fallback: token overlap on libero / aloha / droid
        cands = []
        for tok in ("libero", "aloha", "droid"):
            if tok in src_l:
                cands = sorted(n for n in cfgs if tok in n.lower())
                break
        return None, cands or sorted(cfgs)[:10]

    def resolve_pipeline(self, config_name: str) -> PipelineSpec:
        cfgs = self.configs()
        if config_name not in cfgs:
            near = sorted(k for k in cfgs if any(p in k for p in config_name.split("_") if p))[:8]
            raise KeyError(
                f"config {config_name!r} not found in {self.rel(self.config_path)}"
                + (f"; similar: {', '.join(near)}" if near else "")
            )
        spec = cfgs[config_name]
        rel_cfg = self.rel(self.config_path)
        cls_map = self.classes()

        if spec.data_node is not None and (spec.data_node.args or any(k.arg is None for k in spec.data_node.keywords)):
            raise Unsupported(f"{ast.unparse(spec.data_node.func)}(...) with settings that have no name", rel_cfg, spec.data_line)

        # SimpleDataConfig with inline data_transforms=lambda ...
        if spec.data_cls == "SimpleDataConfig" and spec.data_node is not None:
            return self._resolve_simple_data_config(spec)

        if spec.data_cls not in cls_map:
            raise Unsupported(f"DataConfig class {spec.data_cls!r}", rel_cfg, spec.data_line)

        cdef = cls_map[spec.data_cls]
        # 1. Collect dataclass field defaults
        fields: dict[str, Any] = {}
        repack_actions = "actions"
        repack_state = "state"
        for st in cdef.body:
            if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.value is not None:
                fields[st.target.id] = self._setting(st.value, {})
                if st.target.id == "repack_transforms":
                    ra, rs = self._extract_repack_keys(st.value)
                    if ra:
                        repack_actions = ra
                    if rs:
                        repack_state = rs
        fields.update(spec.data_kwargs)

        # 2. Inspect create() method
        create_fn = next((n for n in cdef.body if isinstance(n, ast.FunctionDef) and n.name == "create"), None)
        if create_fn is None:
            raise Unsupported(f"{spec.data_cls}.create() not found", rel_cfg, cdef.lineno)

        pipe = self._read_transforms(create_fn.body, fields, spec, rel_cfg)
        if not pipe.inputs_cls or not pipe.policy_module:
            raise Unsupported(
                f"could not find policy Inputs transform in {spec.data_cls}.create()",
                rel_cfg,
                create_fn.lineno,
            )
        pipe.data_line = cdef.lineno
        pipe.repo_id = str(fields["repo_id"]) if fields.get("repo_id") else None
        pipe.repack_actions_key = pipe.repack_actions_key or repack_actions
        pipe.repack_state_key = pipe.repack_state_key or repack_state
        return pipe

    def _resolve_simple_data_config(self, spec: TrainConfigSpec) -> PipelineSpec:
        rel_cfg = self.rel(self.config_path)
        assert spec.data_node is not None
        pipe = self._read_transforms([ast.copy_location(ast.Expr(spec.data_node), spec.data_node)], {}, spec, rel_cfg)
        if not pipe.inputs_cls or not pipe.policy_module:
            raise Unsupported("SimpleDataConfig without readable policy Group", rel_cfg, spec.data_line)
        pipe.repo_id = str(spec.data_kwargs["repo_id"]) if spec.data_kwargs.get("repo_id") else None
        pipe.repack_actions_key = pipe.repack_actions_key or "actions"
        pipe.repack_state_key = pipe.repack_state_key or "state"
        return pipe

    def _read_transforms(self, body: list[ast.stmt], fields: dict[str, Any], spec: TrainConfigSpec, rel_cfg: str) -> PipelineSpec:
        """The transforms that BODY puts together, in order."""
        pipe = PipelineSpec(spec.name, rel_cfg, spec.line, spec.data_cls, spec.data_line, None, None, None, None,
                            repack_actions_key="", repack_state_key="")
        masks: dict[str, tuple[bool, ...]] = {}         # names given a make_bool_mask(...)

        def mask_of(call: ast.Call) -> tuple[bool, ...]:
            node = call.args[0] if len(call.args) == 1 and not call.keywords else next((k.value for k in call.keywords), None)
            if isinstance(node, ast.Name) and node.id in masks:
                return masks[node.id]
            if isinstance(node, ast.Call) and self._call_name(node) == "make_bool_mask":
                dims = [self._setting(a, fields, spec.model) for a in node.args]
                if dims and all(isinstance(d, int) for d in dims):
                    return make_bool_mask(*dims)
            v = self._setting(node, fields, spec.model) if node is not None else UNKNOWN
            if isinstance(v, (list, tuple)):
                return tuple(bool(x) for x in v)
            raise Unsupported(f"{ast.unparse(call)}: its mask", rel_cfg, call.lineno)

        back: tuple[bool, ...] | None = None

        def scan(stmts: list[ast.stmt]) -> None:
            nonlocal back
            for st in stmts:
                if isinstance(st, ast.If):
                    cond = self._setting(st.test, fields, spec.model)
                    if cond is not UNKNOWN:
                        scan(st.body if cond else st.orelse)
                        continue
                    made = {self._call_name(c) for c in ast.walk(st) if isinstance(c, ast.Call)}
                    if "Group" in made and any(n.endswith("Inputs") or n.endswith("Outputs") for n in made):
                        raise Unsupported(f"transforms that depend on {ast.unparse(st.test)}", rel_cfg, st.lineno)
                    if made & {"DeltaActions", "AbsoluteActions", "make_bool_mask", "RepackTransform", "push"}:
                        pipe.unread.append(f"{rel_cfg}:{st.lineno}: if {ast.unparse(st.test)}: ...")
                    continue
                if isinstance(st, ast.Assign) and isinstance(st.value, ast.Call) and self._call_name(st.value) == "make_bool_mask":
                    masks.update({t.id: mask_of(ast.copy_location(ast.Call(st.value.func, [st.value], []), st))
                                  for t in st.targets if isinstance(t, ast.Name)})
                for call in self._calls_made(st, fields, spec, rel_cfg):
                    cname = self._call_name(call)
                    if cname == "RepackTransform":
                        ra, rs = self._extract_repack_keys(call)
                        pipe.repack_actions_key = ra or pipe.repack_actions_key
                        pipe.repack_state_key = rs or pipe.repack_state_key
                    elif cname in ("Group", "push"):
                        self._read_group(call, fields, spec, rel_cfg, pipe)
                    elif cname == "DeltaActions":
                        if pipe.delta_mask is not None:
                            raise Unsupported("a second DeltaActions", rel_cfg, call.lineno)
                        pipe.delta_mask, pipe.delta_line = mask_of(call), call.lineno
                    elif cname == "AbsoluteActions":
                        back = mask_of(call)

        scan(body)
        if pipe.delta_mask is not None and not any(pipe.delta_mask):
            pipe.delta_mask = None
        pipe.undone = (pipe.delta_mask or ()) == (back or ()) or pipe.delta_mask is None and not any(back or ())
        if back is not None and pipe.delta_mask is None and any(back):
            raise Unsupported("AbsoluteActions without DeltaActions", rel_cfg, spec.data_line)
        return pipe

    def _calls_made(self, node: ast.AST, fields: dict[str, Any], spec: TrainConfigSpec, rel_cfg: str) -> Iterator[ast.Call]:
        """Every call in NODE, except for those on the side of `X if TEST else Y` that this config doesn't take."""
        if isinstance(node, ast.IfExp):
            cond = self._setting(node.test, fields, spec.model)
            if cond is UNKNOWN and any(self._call_name(c) in ("DeltaActions", "AbsoluteActions")
                                       for c in ast.walk(node) if isinstance(c, ast.Call)):
                raise Unsupported(f"transforms that depend on {ast.unparse(node.test)}", rel_cfg, node.lineno)
            parts = [node.test, node.body, node.orelse] if cond is UNKNOWN else [node.body if cond else node.orelse]
        else:
            parts = list(ast.iter_child_nodes(node))
            if isinstance(node, ast.Call):
                yield node
        for part in parts:
            yield from self._calls_made(part, fields, spec, rel_cfg)

    def _call_name(self, call: ast.Call) -> str:
        if isinstance(call.func, ast.Name):
            return call.func.id
        if isinstance(call.func, ast.Attribute):
            return call.func.attr
        return ""

    def _extract_repack_keys(self, node: ast.AST) -> tuple[str | None, str | None]:
        act = state = None
        for call in ast.walk(node):
            if isinstance(call, ast.Call) and self._call_name(call) == "RepackTransform" and call.args:
                ok, mapping = _literal(call.args[0])
                if ok and isinstance(mapping, dict):
                    if isinstance(mapping.get("actions"), str):
                        act = mapping["actions"]
                    if isinstance(mapping.get("state"), str):
                        state = mapping["state"]
                    elif isinstance(mapping.get("observation/state"), str):
                        state = mapping["observation/state"]
        return act, state

    def _read_group(self, call: ast.Call, fields: dict[str, Any], spec: TrainConfigSpec, rel_cfg: str, pipe: PipelineSpec) -> None:
        """The policy's own Inputs and Outputs in Group(inputs=[...], outputs=[...]), into PIPE."""
        for kw in call.keywords:
            if kw.arg not in ("inputs", "outputs"):
                continue
            if not isinstance(kw.value, (ast.List, ast.Tuple)):
                if any(isinstance(n, ast.Call) and self._call_name(n) in _KNOWN_TRANSFORMS for n in ast.walk(kw.value)):
                    continue
                raise Unsupported(f"{kw.arg}={ast.unparse(kw.value)}", rel_cfg, kw.value.lineno)
            for elt in kw.value.elts:
                cname = self._call_name(elt) if isinstance(elt, ast.Call) else ""
                if cname in _KNOWN_TRANSFORMS:
                    continue
                func = elt.func if isinstance(elt, ast.Call) else elt
                mod = func.value.id if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) else ""
                # Must be a policy module call like libero_policy.LiberoInputs(...)
                if not cname or not mod.endswith("_policy"):
                    raise Unsupported(f"transform {ast.unparse(func)}", rel_cfg, elt.lineno)
                if any(k.arg is None for k in elt.keywords):
                    raise Unsupported(f"{cname}(**...)", rel_cfg, elt.lineno)
                if (pipe.inputs_cls if kw.arg == "inputs" else pipe.outputs_cls) or pipe.policy_module not in (None, mod):
                    raise Unsupported(f"transform {ast.unparse(func)}, which comes on top of another one", rel_cfg, elt.lineno)
                settings = {k.arg: self._setting(k.value, fields, spec.model) for k in elt.keywords if k.arg}
                settings |= {i: self._setting(a, fields, spec.model) for i, a in enumerate(elt.args)}   # by position
                pipe.policy_module = mod
                if kw.arg == "inputs":
                    pipe.inputs_cls, pipe.inputs_kwargs = cname, settings
                else:
                    pipe.outputs_cls, pipe.outputs_kwargs = cname, settings

    def _policy_module(self, pipe: PipelineSpec) -> Module:
        assert pipe.policy_module
        path = os.path.join(self.repo, POLICIES_DIR_REL, f"{pipe.policy_module}.py")
        if not os.path.isfile(path):
            raise Unsupported(f"policy file {self.rel(path)} not found", pipe.config_file, pipe.data_line)
        return Module.parse(path, self.repo)

    def _find_class_method(self, mod: Module, cls_name: str, method: str = "__call__") -> tuple[ast.ClassDef, ast.FunctionDef]:
        for n in mod.tree.body:
            if isinstance(n, ast.ClassDef) and n.name == cls_name:
                for sub in n.body:
                    if isinstance(sub, ast.FunctionDef) and sub.name == method:
                        return n, sub
        raise Unsupported(f"{cls_name}.{method}() not found", self.rel(mod.path), 1)

    def _self(self, cdef: ast.ClassDef, given: dict[Any, Any]) -> StandIn:
        """The `self` of the policy class: its defaults and what the config GIVES it, by name or by position. A setting
        whose value isn't known is left out, so a line that needs it can't be replayed."""
        fields = [st for st in cdef.body if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name)]
        order = [st.target.id for st in fields if "ClassVar" not in ast.unparse(st.annotation)]
        out = {st.target.id: v for st in fields if st.value is not None for ok, v in [_literal(st.value)] if ok}
        out.setdefault("model_type", "PI0")
        out |= {order[k] if isinstance(k, int) else k: v for k, v in given.items() if not isinstance(k, int) or k < len(order)}
        return StandIn(**{k: v for k, v in out.items() if v is not UNKNOWN})

    def replay_inputs(
        self,
        pipe: PipelineSpec,
        state: np.ndarray,
        actions: np.ndarray,
        need_state: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[Step]]:
        """Replay policy Inputs + DeltaActions on (state, actions) using the user's policy source: (the states, the actions
        that the model is taught, the same before DeltaActions, the lines that touched them). Without NEED_STATE the states
        may be left as they were recorded, which is quicker."""
        mod = self._policy_module(pipe)
        assert pipe.inputs_cls
        cdef, call_fn = self._find_class_method(mod, pipe.inputs_cls, "__call__")
        me = self._self(cdef, pipe.inputs_kwargs)
        dummy_img = np.zeros((4, 4, 3), dtype=np.uint8)
        natives = {
            "_parse_image": lambda x: np.asarray(x, dtype=np.uint8),
            "rearrange": lambda x, *a, **k: x,
        }
        rep = Replayer([mod], natives=natives)
        env = {"_model": StandIn(ModelType=StandIn(**{t: t for t in _MODEL_TYPES}))}
        state, actions = np.asarray(state, dtype=np.float64), np.asarray(actions, dtype=np.float64)
        cameras = ("cam_high", "cam_low", "cam_left_wrist", "cam_right_wrist")

        def call(state: np.ndarray, actions: np.ndarray):
            return rep._run_func(mod, call_fn, [me, {
                "observation/image": dummy_img,
                "observation/wrist_image": dummy_img,
                "observation/state": state.copy(),
                "images": {c: dummy_img for c in cameras},
                "state": state.copy(),
                "actions": actions.copy(),
                "prompt": "task",
            }], extra_env=env)

        if pipe.policy_module == "aloha_policy":        # its code indexes the state of one frame: state[[6, 13]]
            ac_out = self._array(call(state[0], actions), "actions", mod, call_fn)
            steps = list(rep.steps)
            st_out = state
            if need_state:
                st_out = self._array({"state": [call(row, actions[:1])["state"] for row in state]}, "state", mod, call_fn)
        else:
            res = call(state, actions)
            st_out, ac_out = (self._array(res, key, mod, call_fn) for key in ("state", "actions"))
            steps = rep.steps

        # Apply DeltaActions(mask) if configured
        plain = ac_out
        if pipe.delta_mask is not None:
            m = min(len(pipe.delta_mask), ac_out.shape[-1], st_out.shape[-1])
            mask_arr = np.asarray(pipe.delta_mask[:m], dtype=bool)
            ac_out = ac_out.copy()
            ac_out[..., :m] = np.where(mask_arr, ac_out[..., :m] - st_out[..., :m], ac_out[..., :m])
            steps.append(
                Step(
                    self.config_path,
                    pipe.delta_line or pipe.data_line,
                    f"DeltaActions(mask={list(pipe.delta_mask)})",
                )
            )
        return st_out, ac_out, plain, steps

    def replay_outputs(self, pipe: PipelineSpec, actions: np.ndarray) -> tuple[np.ndarray, list[Step]]:
        """Replay policy Outputs.__call__ on model-predicted actions."""
        if not pipe.outputs_cls:
            return np.asarray(actions, dtype=np.float64), []
        mod = self._policy_module(pipe)
        cdef, call_fn = self._find_class_method(mod, pipe.outputs_cls, "__call__")
        rep = Replayer([mod])
        res = rep._run_func(mod, call_fn, [self._self(cdef, pipe.outputs_kwargs), {"actions": np.asarray(actions, dtype=np.float64).copy()}])
        return self._array(res, "actions", mod, call_fn), rep.steps

    @staticmethod
    def _array(res: Any, key: str, mod: Module, fn: ast.FunctionDef) -> np.ndarray:
        """RES[KEY] of the policy, one row per frame and only numbers."""
        try:
            out = np.asarray(res[key], dtype=np.float64)
        except (KeyError, TypeError, ValueError):
            out = None
        if out is None or out.ndim != 2 or not np.isfinite(out).all():
            raise Unsupported(f"{fn.name}(): it returns no usable {key!r}", mod.name, fn.lineno)
        return out

    def libero_command(self, action: np.ndarray) -> tuple[float, str]:
        """(the gripper command LIBERO's env.step() gets for one ACTION of the policy, how examples/libero/main.py
        makes it). Raises Unsupported when the script changes the action in a way that can't be replayed."""
        path = os.path.join(self.repo, LIBERO_EVAL_REL)
        if not os.path.isfile(path):
            raise Unsupported("the eval script: file not found", LIBERO_EVAL_REL, 1)
        way = EvalPath(Module.parse(path, self.repo), [], {})
        out, edits = way.run(action)
        if np.array_equal(out, action):
            return float(out[-1]), f"{LIBERO_EVAL_REL}:{way.step.lineno} sends the policy action to env.step unchanged"
        return float(out[-1]), "; ".join(f"{e.file}:{e.line} {e.text}" for e in edits)


def check_openpi(
    ds: Dataset,
    repo: str,
    config_name: str,
    explicit_gripper: list[str] | None = None,
    closes_at: float | None = None,
    norm_stats_path: str | None = None,
    ask=None,
) -> SetupResult:
    """Run OpenPI setup-check on DS using the user's OpenPI checkout and TrainConfig."""
    r = SetupResult("unknown")
    try:
        opi = OpenPI(repo)
        pipe = opi.resolve_pipeline(config_name)
    except (FileNotFoundError, KeyError) as ex:
        msg = ex.args[0] if ex.args else str(ex)
        r.lines.append(msg)
        return r.cannot_tell(msg)
    except Unsupported as ex:
        r.lines.append(f"setup      could not read OpenPI config {config_name!r}: {ex}")
        return r.cannot_tell(ex)
    try:
        return _check(ds, r, opi, pipe, explicit_gripper, closes_at, norm_stats_path, ask)
    except (NotTold, Unsupported) as ex:
        return r.cannot_tell(ex)


def _check(ds: Dataset, r: SetupResult, opi: OpenPI, pipe: PipelineSpec, explicit: list[str] | None,
           closes_at: float | None, norm_stats_path: str | None, ask) -> SetupResult:
    r.lines.append(
        f"setup      OpenPI config {pipe.config_name!r} ({pipe.config_file}:{pipe.config_line}) -> "
        f"{pipe.data_cls} ({pipe.policy_module}.{pipe.inputs_cls})"
    )
    if pipe.delta_mask is not None:
        r.lines.append(f"           DeltaActions mask: {['delta' if b else 'abs' for b in pipe.delta_mask]}")
    r.lines += [f"           not followed, its condition is not known: {u}" for u in pipe.unread]

    # 1. which way the recording closes, from the physics
    aloha = pipe.policy_module == "aloha_policy"
    g = read_gripper(ds, r, lambda width: 6 if aloha and width >= 14 else width - 1, explicit, need_state=True,
                     others=lambda by: None if not by else by.get(6) or by[min(by)])
    closes_at = g.settle(closes_at, ask)
    if g.closing:
        r.lines.append(closes_line(g, how_known(g, closes_at)))
    elif not (aloha and norm_stats_path):
        r.lines.append(f"recording  cannot tell which way this recording closes the gripper: {g.why}.")
        raise NotTold(f"{g.why}. Pass --closes-at VALUE")

    # 2. the policy's Inputs and DeltaActions, replayed on every episode
    need_state = bool(norm_stats_path) or pipe.delta_mask is not None and not pipe.undone
    try:
        states, actions, plain, steps = zip(*(opi.replay_inputs(pipe, e.state, e.action, need_state) for e in g.episodes),
                                            strict=True)
    except Unsupported as ex:
        r.lines.append(f"train      could not replay {pipe.inputs_cls}: {ex}")
        raise
    if any(a.shape[1] <= g.column for a in actions):
        raise Unsupported(f"{pipe.inputs_cls}: it drops the gripper column {g.column}", pipe.config_file, pipe.data_line)
    act_steps = [s for s in steps[-1] if "_parse_image" not in s.text]
    r.lines.append("train      " + ("; ".join(f"{opi.rel(s.file)}:{s.line}: {s.text}" for s in act_steps[:4])
                                    or "(pass-through)"))
    r.data.update(stack="openpi", config=pipe.config_name)
    stats_ok = _norm_stats(r, pipe, g, ds, states, actions, norm_stats_path) if norm_stats_path else None
    if not g.closing:
        return _other_verdict(r, pipe, g, None, stats_ok, norm_stats_path)

    # 3. what the model is taught, and what the policy's Outputs make of it at deploy
    delta = pipe.delta_mask or ()
    if any(delta) and pipe.undone:
        actions = plain         # AbsoluteActions adds the state again before the policy's Outputs get them
    tc, to = g.per_state([a[:, g.column] for a in actions], "what the model is taught")
    r.lines.append(f"           -> model is taught {_fmt(tc)} while closing, {_fmt(to)} while open"
                   + (", as differences from the state that deploy adds again" if any(delta[g.column:g.column + 1]) and pipe.undone
                      else ""))
    probe = np.zeros((2, actions[0].shape[1]))
    probe[:, g.column] = tc, to
    try:
        sent, _ = opi.replay_outputs(pipe, probe)
        if len(sent) != 2:      # it leaves some of the commands out
            sent = np.concatenate([opi.replay_outputs(pipe, probe[i:i + 1])[0] for i in (0, 1)])
        if len(sent) != 2:
            raise Unsupported(f"{pipe.outputs_cls}, which doesn't send the first command", pipe.config_file, pipe.data_line)
    except Unsupported as ex:
        r.lines.append(f"deploy     could not replay {pipe.outputs_cls}: {ex}")
        raise
    if g.column >= sent.shape[1]:
        return r.end("mismatch", f"GRIPPER LOST at deploy: {pipe.outputs_cls} sends the first {sent.shape[1]} action values "
                                 f"to the robot, and this recording's gripper is '{g.name}' in column {g.column}.")
    dc, do = (float(v) for v in sent[:, g.column])
    r.lines.append(f"deploy     {pipe.outputs_cls} -> robot receives {_fmt(dc)} for close, {_fmt(do)} for open")
    r.data.update(taught_close=tc, taught_open=to, deploy_close=dc, deploy_open=do)
    if any(delta) and not pipe.undone and not delta[g.column:g.column + 1] == (True,):
        raise Unsupported(f"DeltaActions: no AbsoluteActions with the same mask in the outputs, so the robot gets the "
                          f"differences of columns {', '.join(str(i) for i, d in enumerate(delta) if d)} and not the commands",
                          pipe.config_file, pipe.delta_line or pipe.data_line)
    if pipe.policy_module == "libero_policy":
        return _libero_verdict(r, opi, pipe, g, act_steps, sent)
    return _other_verdict(r, pipe, g, (dc, do), stats_ok, norm_stats_path) if (dc > do) != (g.close > g.open) or (
        abs(dc - do) < 0.25 * abs(g.close - g.open)) else _round_trip(r, opi, pipe, g, plain) or _other_verdict(
        r, pipe, g, (dc, do), stats_ok, norm_stats_path)


def _round_trip(r: SetupResult, opi: OpenPI, pipe: PipelineSpec, g: Gripper, plain) -> SetupResult | None:
    """Every column of the recorded commands must come back out of the policy's Outputs as it went into its Inputs.
    None when it does."""
    went_in, plain = np.concatenate([e.action for e in g.episodes]), np.concatenate(plain)
    came_out, _ = opi.replay_outputs(pipe, plain)
    if len(came_out) != len(went_in):       # it sends the first few of the commands that the model gives at once
        few = max(1, len(came_out))
        whole = np.concatenate([plain, np.repeat(plain[-1:], -len(plain) % few, axis=0)])      # the last chunk, filled up
        came_out = np.concatenate([opi.replay_outputs(pipe, whole[i:i + few])[0] for i in range(0, len(whole), few)])[:len(plain)]
        if len(came_out) != len(went_in):
            return None
    names = g.episodes[0].names.get("action") or [str(i) for i in range(went_in.shape[1])]
    n = min(went_in.shape[1], came_out.shape[1])
    a, b = went_in[:, :n], came_out[:, :n]
    span = np.ptp(a, axis=0)
    off = np.flatnonzero(np.abs(a - b).max(axis=0) > np.maximum(0.02 * span, 1e-6 * np.maximum(np.abs(a).max(axis=0), 1)))
    grips = [c for c in off if is_gripper(names[c]) and span[c] > 0]
    for c in grips:
        turned = np.sum((a[:, c] - a[:, c].mean()) * (b[:, c] - b[:, c].mean())) < 0
        if turned:
            return r.end("mismatch", f"GRIPPER FLIPPED: '{names[c]}' (column {c}) comes out of {pipe.outputs_cls} the other way "
                                     f"round than it was recorded.")
    if len(off):
        c = int(grips[0] if grips else off[0])
        more = f", and {len(off) - 1} more column{'s' if len(off) > 2 else ''}" if len(off) > 1 else ""
        return r.cannot_tell(
            f"what goes into {pipe.inputs_cls} doesn't come out of {pipe.outputs_cls}: '{names[c]}' (column {c}) was recorded from "
            f"{_fmt(a[:, c].min())} to {_fmt(a[:, c].max())} and the robot gets {_fmt(b[:, c].min())} to {_fmt(b[:, c].max())}{more}. "
            f"That is right only if your robot takes another unit than the recording has.")
    if went_in.shape[1] > n:
        r.warnings.append(f"{pipe.outputs_cls} sends {n} of the {went_in.shape[1]} recorded action columns: "
                          f"{', '.join(names[n:])} never reach the robot")
    return None


def _norm_stats(r: SetupResult, pipe: PipelineSpec, g: Gripper, ds: Dataset, states, actions, path: str) -> bool | None:
    """Do the actions fit the supplied stats? OpenPI computes them after its input transforms, so the transformed
    ones are compared. None: they could not be compared."""
    try:
        ns = load_norm_stats(path)
    except (OSError, ValueError, KeyError) as ex:
        r.warnings.append(f"could not compare --norm-stats: {ex}")
        return None
    fits = None
    taught = np.concatenate(actions)
    if "mean" in ns.get("action", {}):
        mean, std = ns["action"]["mean"], ns["action"].get("std")
        width = g.episodes[0].action.shape[1]
        d = min(len(mean), taught.shape[1])
        if len(mean) < min(width, taught.shape[1]):
            r.warnings.append(f"norm_stats has {len(mean)} action numbers and this recording has {width}: it belongs to another robot")
            return False
        gap = np.abs(taught[:, :d].mean(axis=0) - mean[:d])
        raw = np.concatenate([e.action for e in g.episodes])[:, :d].mean(axis=0)
        raw_diff, diff = float(np.max(np.abs(raw - mean[:d]))), float(np.max(gap))
        r.data["norm_stats_actions_raw_max_mean_diff"] = round(raw_diff, 4)
        r.data["norm_stats_actions_transformed_max_mean_diff"] = round(diff, 4)
        r.lines.append(f"norm-stats actions mean max|diff|: raw={raw_diff:.3f} -> after {pipe.inputs_cls}={diff:.3f}")
        if std is not None and len(std) >= d:
            # a channel that never moves has no spread to measure with: a thousandth of a unit stands in for it
            z = float(np.max(gap / np.maximum(std[:d], 1e-3)))
            r.data["norm_stats_actions_max_z"] = round(z, 3)
            fits = z <= 3.0
            if not fits:
                r.warnings.append(f"transformed actions mean differs from norm_stats by {z:.1f} sigma")
            spread = taught[:, :d].std(axis=0)
            moves = spread > 1e-3
            if moves.any():     # one joint may move less here than in the data of a shared file. All of them don't
                ratio = float(np.median(np.maximum(std[:d], 1e-9)[moves] / spread[moves]))
                r.data["norm_stats_actions_spread_ratio"] = round(ratio, 3)
                read, all_ = len(ds.episodes), ds.total_episodes or 0
                if ratio > 10 and all_ > read:
                    r.warnings.append(f"the spread (std) in norm_stats is {ratio:.3g} times that of the transformed actions. Only {read} "
                                      f"of {all_} episodes were read, so that is right if the robot moves more in the others")
                elif not 0.1 <= ratio <= 10:
                    fits = False
                    r.warnings.append(f"the spread (std) in norm_stats is {ratio:.3g} times that of the transformed actions")
    if "mean" in ns.get("observation.state", {}):
        mean, state = ns["observation.state"]["mean"], np.concatenate(states)
        d = min(len(mean), state.shape[1])
        diff = float(np.max(np.abs(state[:, :d].mean(axis=0) - mean[:d])))
        r.data["norm_stats_state_transformed_max_mean_diff"] = round(diff, 4)
        r.lines.append(f"norm-stats state mean max|diff| after {pipe.inputs_cls}={diff:.3f}")
    return fits


def _libero_verdict(r: SetupResult, opi: OpenPI, pipe: PipelineSpec, g: Gripper, steps: list[Step],
                    sent: np.ndarray) -> SetupResult:
    tc, to = r.data["taught_close"], r.data["taught_open"]
    lost = abs(tc - to) < 0.05
    if lost or tc < to:
        # did a line of the policy file do it, or is the recording itself the other way round?
        ours = (g.close > g.open) if lost else (tc > to) != (g.close > g.open)
        line = next((s for s in steps if s.file.endswith("libero_policy.py") and "action" in s.text.lower()),
                    None) if ours or lost else None
        loc = f"{opi.rel(line.file)}:{line.line}" if line else ""
        if line:
            r.fixes.append(f"check {loc}: {line.text}")
        if lost:
            return r.end("mismatch", f"GRIPPER LOST{f': {loc}' if loc else ''}: the model is taught {_fmt(tc)} while closing "
                                     f"and {_fmt(to)} while open, so it can't tell them apart.")
        if line:
            return r.end("mismatch", f"GRIPPER FLIPPED: {loc} flips the gripper so the model is taught {_fmt(tc)} "
                                     f"for close and {_fmt(to)} for open (LIBERO expects -1 open, +1 close).")
        r.fixes.append(f"convert gripper actions to LIBERO convention (-1 open, +1 close) before training with "
                       f"{pipe.config_name}")
        return r.end("mismatch", f"GRIPPER FLIPPED: the model is taught {_fmt(tc)} while closing and {_fmt(to)} "
                                 f"while open, backwards for LIBERO (-1 open, +1 close).")
    try:
        (close, how), (open_, _) = (opi.libero_command(a) for a in sent)
    except Unsupported as ex:
        r.lines.append(f"eval       not checked: {ex}")
        r.fixes.append(f"check {ex.file}:{ex.line}: {ex.what}")
        return r.cannot_tell(f"the model is taught the gripper the right way round, but what LIBERO receives was not "
                             f"checked: {ex}")
    r.lines.append(f"eval       {how} (LIBERO expects -1 open, +1 close)")
    r.data.update(deploy_close=close, deploy_open=open_)
    if close > 0 > open_:
        return r.end("ok", "OK: the gripper reaches the model and LIBERO the right way round."
                     + (f" (not checked: transforms behind {'; '.join(pipe.unread)})" if pipe.unread else ""))
    by = LIBERO_EVAL_REL if sent[0, -1] > 0 > sent[1, -1] else pipe.outputs_cls
    r.fixes.append(f"convert gripper actions to LIBERO convention (-1 open, +1 close) before training with "
                   f"{pipe.config_name}" if np.isclose(close, g.close) and np.isclose(open_, g.open) else
                   f"check what {by} does to the gripper")
    return r.end("mismatch", libero_fault(close, open_, f"at deploy ({by})") + ".")


def _other_verdict(r: SetupResult, pipe: PipelineSpec, g: Gripper, sent: tuple[float, float] | None,
                   stats_ok: bool | None, norm_stats_path: str | None) -> SetupResult:
    """ALOHA, DROID and other policies: the gripper must come back out the way it went in."""
    if sent is not None:
        close, open_ = sent
        if abs(close - open_) < 0.25 * abs(g.close - g.open):
            return r.end("mismatch", f"GRIPPER LOST: the recording closes at {_fmt(g.close)} and opens at {_fmt(g.open)}, "
                                     f"but deploy outputs {_fmt(close)} and {_fmt(open_)}: too close to tell apart.")
        if (close > open_) != (g.close > g.open):
            return r.end("mismatch", f"GRIPPER FLIPPED: recording closes at {_fmt(g.close)} (opens {_fmt(g.open)}), "
                                     f"but deploy outputs {_fmt(close)} for close and {_fmt(open_)} for open.")
    if stats_ok is False:
        return r.end("mismatch", "NORM STATS MISMATCH: transformed actions do not match the supplied norm_stats.json.")
    checked = ["the gripper comes back out of the policy the way the recording closes it"] if sent is not None else []
    not_checked = [f"transforms behind {u}" for u in pipe.unread]
    not_checked += [] if sent is not None else ["gripper direction (no clear grasps; pass --closes-at VALUE)"]
    if stats_ok:
        checked.append("the transformed actions match the supplied norm_stats.json")
    else:
        not_checked.append("norm stats (the file has no action mean and std to compare with)" if norm_stats_path else
                           "norm stats (pass --norm-stats FILE)")
    if not checked:
        raise NotTold(f"nothing could be compared: {', '.join(not_checked)}")
    return r.end("ok", "OK: " + "; ".join(checked)
                 + (f" (not checked: {', '.join(not_checked)})" if not_checked else "") + ".")
