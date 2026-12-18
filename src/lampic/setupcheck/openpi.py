"""OpenPI setup-check adapter: read TrainConfig, DataConfig, policy Inputs/Outputs, and eval script via AST + pyreplay.

Never imports jax, flax, torch, or openpi. Anything that cannot be read from the user's code
raises Unsupported with the exact file and line (exit 2).
"""
from __future__ import annotations

import ast
import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..checks import gripper as G
from ..checks.norm import load_norm_stats
from ..context import build_context
from ..schema import Dataset
from .check import SetupResult, _fmt
from .pyreplay import Module, Replayer, Step, Unsupported

CONFIG_REL = os.path.join("src", "openpi", "training", "config.py")
POLICIES_DIR_REL = os.path.join("src", "openpi", "policies")
LIBERO_EVAL_REL = os.path.join("examples", "libero", "main.py")


def find_openpi_repo(start: str, levels: int = 6) -> str | None:
    """Return the OpenPI checkout containing START (or START itself), or None."""
    d = os.path.abspath(start)
    for _ in range(levels):
        if os.path.isfile(os.path.join(d, CONFIG_REL)):
            return d
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    return None


def make_bool_mask(*dims: int) -> tuple[bool, ...]:
    """OpenPI's _transforms.make_bool_mask: positive k -> k Trues, negative -k -> k Falses."""
    out: list[bool] = []
    for d in dims:
        if d > 0:
            out.extend([True] * d)
        else:
            out.extend([False] * (-d))
    return tuple(out)


@dataclass
class TrainConfigSpec:
    name: str
    line: int
    data_cls: str
    data_line: int
    data_kwargs: dict[str, Any] = field(default_factory=dict)
    data_node: ast.Call | None = None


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


def _literal(node: ast.AST) -> tuple[bool, Any]:
    """Safely evaluate simple AST literals (constants, unary minus, lists/tuples/dicts)."""
    if isinstance(node, ast.Constant):
        return True, node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        ok, v = _literal(node.operand)
        if ok and isinstance(v, (int, float)):
            return True, -v
    if isinstance(node, (ast.List, ast.Tuple)):
        items = []
        for e in node.elts:
            ok, v = _literal(e)
            if not ok:
                return False, None
            items.append(v)
        return True, tuple(items) if isinstance(node, ast.Tuple) else items
    if isinstance(node, ast.Dict):
        d = {}
        for k, v in zip(node.keys, node.values, strict=False):
            if k is None:
                return False, None
            ok1, kv = _literal(k)
            ok2, vv = _literal(v)
            if not (ok1 and ok2):
                return False, None
            d[kv] = vv
        return True, d
    return False, None


class OpenPI:
    def __init__(self, repo: str):
        self.repo = os.path.abspath(repo)
        self.config_path = os.path.join(self.repo, CONFIG_REL)
        if not os.path.isfile(self.config_path):
            raise FileNotFoundError(f"not an OpenPI checkout (missing {CONFIG_REL}): {self.repo}")
        self.config_mod = Module.parse(self.config_path)
        self._configs: dict[str, TrainConfigSpec] | None = None
        self._classes: dict[str, ast.ClassDef] | None = None

    def rel(self, path: str) -> str:
        try:
            return os.path.relpath(path, self.repo)
        except ValueError:
            return path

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
                    if not dk.arg:
                        continue
                    dok, dv = _literal(dk.value)
                    if dok:
                        data_kwargs[dk.arg] = dv
            out[cname] = TrainConfigSpec(
                name=cname,
                line=node.lineno,
                data_cls=data_cls,
                data_line=data_line,
                data_kwargs=data_kwargs,
                data_node=data_node if isinstance(data_node, ast.Call) else None,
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
                ok, val = _literal(st.value)
                if ok:
                    fields[st.target.id] = val
                elif st.target.id == "repack_transforms":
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

        policy_mod: str | None = None
        inputs_cls: str | None = None
        outputs_cls: str | None = None
        inputs_kw: dict[str, Any] = {}
        outputs_kw: dict[str, Any] = {}
        delta_mask: tuple[bool, ...] | None = None
        delta_line: int | None = None

        # Walk create() statements in order
        def _eval_flag(test: ast.expr) -> bool | None:
            if isinstance(test, ast.Attribute) and isinstance(test.value, ast.Name) and test.value.id == "self":
                val = fields.get(test.attr)
                return bool(val) if val is not None else None
            if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
                sub = _eval_flag(test.operand)
                return (not sub) if sub is not None else None
            ok, v = _literal(test)
            return bool(v) if ok else None

        def _scan_block(stmts: list[ast.stmt]) -> None:
            nonlocal policy_mod, inputs_cls, outputs_cls, inputs_kw, outputs_kw
            nonlocal delta_mask, delta_line, repack_actions, repack_state
            for st in stmts:
                if isinstance(st, ast.If):
                    cond = _eval_flag(st.test)
                    if cond is True:
                        _scan_block(st.body)
                    elif cond is False:
                        _scan_block(st.orelse)
                    continue
                # Check for RepackTransform inside create()
                for call in ast.walk(st):
                    if not isinstance(call, ast.Call):
                        continue
                    cname = self._call_name(call)
                    if cname == "RepackTransform":
                        ra, rs = self._extract_repack_keys(call)
                        if ra:
                            repack_actions = ra
                        if rs:
                            repack_state = rs
                    elif cname == "Group":
                        self._extract_group_transforms(call, fields, rel_cfg)
                        pm, ic, ik, oc, okw = self._extract_group_transforms(call, fields, rel_cfg)
                        if pm:
                            policy_mod = pm
                        if ic:
                            inputs_cls, inputs_kw = ic, ik
                        if oc:
                            outputs_cls, outputs_kw = oc, okw
                    elif cname == "make_bool_mask":
                        dims = []
                        for a in call.args:
                            ok, v = _literal(a)
                            if ok and isinstance(v, int):
                                dims.append(v)
                        if dims:
                            delta_mask = make_bool_mask(*dims)
                            delta_line = call.lineno
                    elif cname == "DeltaActions" and call.args:
                        # Direct DeltaActions(make_bool_mask(...)) already handled above, or explicit tuple
                        ok, v = _literal(call.args[0])
                        if ok and isinstance(v, (list, tuple)):
                            delta_mask = tuple(bool(x) for x in v)
                            delta_line = call.lineno

        _scan_block(create_fn.body)

        if not inputs_cls or not policy_mod:
            raise Unsupported(
                f"could not find policy Inputs transform in {spec.data_cls}.create()",
                rel_cfg,
                create_fn.lineno,
            )

        return PipelineSpec(
            config_name=spec.name,
            config_file=rel_cfg,
            config_line=spec.line,
            data_cls=spec.data_cls,
            data_line=cdef.lineno,
            repo_id=str(fields["repo_id"]) if fields.get("repo_id") else None,
            policy_module=policy_mod,
            inputs_cls=inputs_cls,
            outputs_cls=outputs_cls,
            inputs_kwargs=inputs_kw,
            outputs_kwargs=outputs_kw,
            delta_mask=delta_mask,
            delta_line=delta_line,
            repack_actions_key=repack_actions,
            repack_state_key=repack_state,
        )

    def _resolve_simple_data_config(self, spec: TrainConfigSpec) -> PipelineSpec:
        rel_cfg = self.rel(self.config_path)
        assert spec.data_node is not None
        pm = ic = oc = None
        ik: dict[str, Any] = {}
        okw: dict[str, Any] = {}
        for call in ast.walk(spec.data_node):
            if isinstance(call, ast.Call) and self._call_name(call) == "Group":
                pm, ic, ik, oc, okw = self._extract_group_transforms(call, {}, rel_cfg)
        if not ic or not pm:
            raise Unsupported("SimpleDataConfig without readable policy Group", rel_cfg, spec.data_line)
        return PipelineSpec(
            config_name=spec.name,
            config_file=rel_cfg,
            config_line=spec.line,
            data_cls=spec.data_cls,
            data_line=spec.data_line,
            repo_id=str(spec.data_kwargs["repo_id"]) if spec.data_kwargs.get("repo_id") else None,
            policy_module=pm,
            inputs_cls=ic,
            outputs_cls=oc,
            inputs_kwargs=ik,
            outputs_kwargs=okw,
        )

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

    def _extract_group_transforms(
        self, call: ast.Call, fields: dict[str, Any], rel_cfg: str
    ) -> tuple[str | None, str | None, dict[str, Any], str | None, dict[str, Any]]:
        pm = ic = oc = None
        ik: dict[str, Any] = {}
        okw: dict[str, Any] = {}
        for kw in call.keywords:
            if kw.arg not in ("inputs", "outputs") or not isinstance(kw.value, (ast.List, ast.Tuple)):
                continue
            for elt in kw.value.elts:
                if not isinstance(elt, ast.Call):
                    continue
                cname = self._call_name(elt)
                mod = elt.func.value.id if (isinstance(elt.func, ast.Attribute) and isinstance(elt.func.value, ast.Name)) else None
                if cname in ("DeltaActions", "AbsoluteActions", "RepackTransform", "PadStatesAndActions"):
                    continue
                # Must be a policy module call like libero_policy.LiberoInputs(...)
                if not mod or not mod.endswith("_policy"):
                    raise Unsupported(f"transform {ast.unparse(elt.func)}", rel_cfg, elt.lineno)
                t_kw: dict[str, Any] = {}
                for k in elt.keywords:
                    if not k.arg:
                        continue
                    ok, val = _literal(k.value)
                    if ok:
                        t_kw[k.arg] = val
                    elif (
                        isinstance(k.value, ast.Attribute)
                        and isinstance(k.value.value, ast.Name)
                        and k.value.value.id == "self"
                        and k.value.attr in fields
                    ):
                        t_kw[k.arg] = fields[k.value.attr]
                pm = mod
                if kw.arg == "inputs":
                    ic, ik = cname, t_kw
                else:
                    oc, okw = cname, t_kw
        return pm, ic, ik, oc, okw

    def _policy_module(self, pipe: PipelineSpec) -> Module:
        assert pipe.policy_module
        path = os.path.join(self.repo, POLICIES_DIR_REL, f"{pipe.policy_module}.py")
        if not os.path.isfile(path):
            raise Unsupported(f"policy file {self.rel(path)} not found", pipe.config_file, pipe.data_line)
        return Module.parse(path)

    def _find_class_method(self, mod: Module, cls_name: str, method: str = "__call__") -> tuple[ast.ClassDef, ast.FunctionDef]:
        for n in mod.tree.body:
            if isinstance(n, ast.ClassDef) and n.name == cls_name:
                for sub in n.body:
                    if isinstance(sub, ast.FunctionDef) and sub.name == method:
                        return n, sub
        raise Unsupported(f"{cls_name}.{method}() not found", self.rel(mod.path), 1)

    def _class_defaults(self, cdef: ast.ClassDef) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for st in cdef.body:
            if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.value is not None:
                ok, v = _literal(st.value)
                if ok:
                    out[st.target.id] = v
        return out

    def replay_inputs(
        self,
        pipe: PipelineSpec,
        state: np.ndarray,
        actions: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, list[Step]]:
        """Replay policy Inputs + DeltaActions on (state, actions) using the user's policy source."""
        mod = self._policy_module(pipe)
        assert pipe.inputs_cls
        cdef, call_fn = self._find_class_method(mod, pipe.inputs_cls, "__call__")
        attrs = self._class_defaults(cdef)
        attrs.update(pipe.inputs_kwargs)
        attrs.setdefault("model_type", "PI0")

        class _SelfObj:
            def __init__(self, d: dict[str, Any]):
                for k, v in d.items():
                    setattr(self, k, v)

        dummy_img = np.zeros((4, 4, 3), dtype=np.uint8)
        if pipe.policy_module == "aloha_policy":
            # Replay _decode_state and _encode_actions_inv from user's aloha_policy.py
            adapt = bool(attrs.get("adapt_to_pi", True))
            rep = Replayer([mod])
            st_out = np.asarray(state, dtype=np.float64).copy()
            ac_out = np.asarray(actions, dtype=np.float64).copy()
            # Apply per-frame _decode_state and batched _encode_actions_inv
            st_rows = [rep.call_function("_decode_state", [st_out[i].copy()], {"adapt_to_pi": adapt}) for i in range(len(st_out))]
            st_out = np.asarray(st_rows, dtype=np.float64)
            ac_out = np.asarray(rep.call_function("_encode_actions_inv", [ac_out.copy()], {"adapt_to_pi": adapt}), dtype=np.float64)
            steps = rep.steps
        else:
            # Generic replay of Inputs.__call__ (e.g. LiberoInputs)
            natives = {
                "_parse_image": lambda x: np.asarray(x, dtype=np.uint8),
                "rearrange": lambda x, *a, **k: x,
            }
            rep = Replayer([mod], natives=natives)
            data_in = {
                "observation/image": dummy_img,
                "observation/wrist_image": dummy_img,
                "observation/state": np.asarray(state, dtype=np.float64).copy(),
                "state": np.asarray(state, dtype=np.float64).copy(),
                "actions": np.asarray(actions, dtype=np.float64).copy(),
                "prompt": "task",
            }
            res = rep._run_func(
                mod,
                call_fn,
                [_SelfObj(attrs), data_in],
                extra_env={"_model": type("_M", (), {"ModelType": type("_MT", (), {"PI0_FAST": "PI0_FAST", "PI0": "PI0"})})()},
            )
            st_out = np.asarray(res["state"], dtype=np.float64)
            ac_out = np.asarray(res["actions"], dtype=np.float64)
            steps = rep.steps

        # Apply DeltaActions(mask) if configured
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
        return st_out, ac_out, steps

    def replay_outputs(self, pipe: PipelineSpec, actions: np.ndarray) -> tuple[np.ndarray, list[Step]]:
        """Replay policy Outputs.__call__ on model-predicted actions."""
        if not pipe.outputs_cls:
            return np.asarray(actions, dtype=np.float64), []
        mod = self._policy_module(pipe)
        cdef, call_fn = self._find_class_method(mod, pipe.outputs_cls, "__call__")
        attrs = self._class_defaults(cdef)
        attrs.update(pipe.outputs_kwargs)

        class _SelfObj:
            def __init__(self, d: dict[str, Any]):
                for k, v in d.items():
                    setattr(self, k, v)

        rep = Replayer([mod])
        res = rep._run_func(mod, call_fn, [_SelfObj(attrs), {"actions": np.asarray(actions, dtype=np.float64).copy()}])
        return np.asarray(res["actions"], dtype=np.float64), rep.steps

    def check_libero_eval_passthrough(self) -> tuple[bool, str, int, str]:
        """Is the policy action sent to env.step unchanged in examples/libero/main.py?

        Returns (unchanged, file, line, why). Unchanged only when env.step gets NAME or NAME.tolist(),
        NAME is only ever assigned from a .popleft() of the action plan, and nothing in the file
        edits the action chunk, the plan or NAME in place (subscript stores, augmented assignment,
        or rebinding from anything else).
        """
        p = os.path.join(self.repo, LIBERO_EVAL_REL)
        rel = self.rel(p)
        if not os.path.isfile(p):
            return False, rel, 0, "file not found"
        m = Module.parse(p)
        step_call = None
        for node in ast.walk(m.tree):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "step"
                    and isinstance(node.func.value, ast.Name) and node.func.value.id == "env" and node.args):
                step_call = node
                break
        if step_call is None:
            return False, rel, 0, "no env.step(...) call found"
        arg = step_call.args[0]
        if (isinstance(arg, ast.Call) and isinstance(arg.func, ast.Attribute) and arg.func.attr == "tolist"
                and not arg.args):
            arg = arg.func.value
        if not isinstance(arg, ast.Name):
            return False, rel, step_call.lineno, f"env.step gets {ast.unparse(step_call.args[0])}"
        name = arg.id
        watched = {name}
        for node in ast.walk(m.tree):
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
                v = node.value
                if not (isinstance(v, ast.Call) and isinstance(v.func, ast.Attribute) and v.func.attr == "popleft"):
                    return False, rel, node.lineno, f"{name} is set from {ast.unparse(v)}"
                if isinstance(v.func.value, ast.Name):
                    watched.add(v.func.value.id)
        for node in ast.walk(m.tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ("extend", "append") \
                    and isinstance(node.func.value, ast.Name) and node.func.value.id in watched:
                for a in node.args:
                    for sub in ast.walk(a):
                        if isinstance(sub, ast.Name):
                            watched.add(sub.id)
        for node in ast.walk(m.tree):
            targets = []
            if isinstance(node, ast.AugAssign):
                targets = [node.target]
            elif isinstance(node, ast.Assign):
                targets = node.targets
            for t in targets:
                base = t
                while isinstance(base, (ast.Subscript, ast.Attribute)):
                    base = base.value
                if isinstance(base, ast.Name) and base.id in watched and (t is not base or isinstance(node, ast.AugAssign)):
                    return False, rel, node.lineno, f"{ast.unparse(t)} is changed before env.step"
        return True, rel, step_call.lineno, ""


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
        r.lines.append(f"verdict    CANNOT TELL: {msg}")
        return r
    except Unsupported as ex:
        r.lines.append(f"setup      could not read OpenPI config {config_name!r}: {ex}")
        r.lines.append(f"verdict    CANNOT TELL: {ex}")
        return r

    r.lines.append(
        f"setup      OpenPI config {pipe.config_name!r} ({pipe.config_file}:{pipe.config_line}) -> "
        f"{pipe.data_cls} ({pipe.policy_module}.{pipe.inputs_cls})"
    )
    if pipe.delta_mask is not None:
        r.lines.append(f"           DeltaActions mask: {['delta' if b else 'abs' for b in pipe.delta_mask]}")

    # 1. Measure recording's gripper convention from physics
    eps = [e for e in ds.episodes if e.action is not None and e.state is not None and e.length > 20]
    if not eps:
        r.lines.append("verdict    CANNOT TELL: no episodes with both state and action.")
        return r

    info = G.infer(ds, build_context(ds), explicit_gripper)
    is_aloha = pipe.policy_module == "aloha_policy"
    act_dim = eps[0].action.shape[1]
    g_idx = 6 if (is_aloha and act_dim >= 14) else (act_dim - 1)
    # Prefer the expected gripper dim (6 for LIBERO/ALOHA, last dim otherwise)
    g = next((v for v in info.values() if v.get("action_joint") == g_idx), None)
    if g is None and not is_aloha and act_dim >= 7:
        g = next((v for v in info.values() if v.get("action_joint") == 6), None)
    if g is None and info:
        g = next(iter(info.values()))
    if g is not None and g.get("action_joint") is not None:
        g_idx = int(g["action_joint"])
    measured = g is not None and bool(g.get("closing"))
    if g is not None:
        lo, hi, name = g["lo"], g["hi"], g["action_name"]
    else:
        a_all = np.concatenate([e.action[:, g_idx] for e in eps])
        lo, hi = float(np.nanmin(a_all)), float(np.nanmax(a_all))
        name = (eps[0].names.get("action") or [f"action[{g_idx}]"] * act_dim)[g_idx]

    if not measured and closes_at is None and ask is not None and hi > lo:
        closes_at = ask(name, lo, hi)
    if not measured and closes_at is None and not (is_aloha and norm_stats_path):
        why = "no gripper joint found" if g is None else f"not enough clear grasps ({g['up']} vs {g['down']} votes)"
        r.lines.append(f"recording  cannot tell which way this recording closes the gripper: {why}.")
        r.lines.append(f"verdict    CANNOT TELL: {why}. Pass --closes-at VALUE.")
        return r

    mid = (lo + hi) / 2.0
    if closes_at is not None:
        closing = 1 if closes_at >= mid else -1
    elif measured:
        closing = int(g["closing"])
    else:
        closing = 1  # fallback only when ALOHA norm-stats check runs with unmeasured grasps
    close_val = hi if closing > 0 else lo
    open_val = lo if closing > 0 else hi
    if measured or closes_at is not None:
        r.lines.append(
            f"recording  gripper '{name}' (dim {g_idx}) closes at {_fmt(close_val)} and opens at {_fmt(open_val)}"
        )

    # 2. Replay train Inputs + DeltaActions across episodes
    taught_c, taught_o = [], []
    all_raw_a, all_tf_a, all_tf_s = [], [], []
    train_steps: list[Step] = []
    try:
        for e in eps:
            st_tf, ac_tf, steps = opi.replay_inputs(pipe, e.state, e.action)
            train_steps = steps
            all_raw_a.append(e.action)
            all_tf_a.append(ac_tf)
            all_tf_s.append(st_tf)
            u = e.action[:, g_idx]
            cm = (u > mid) if closing > 0 else (u < mid)
            if cm.any():
                taught_c.append(float(np.median(ac_tf[cm, g_idx])))
            if (~cm).any():
                taught_o.append(float(np.median(ac_tf[~cm, g_idx])))
    except Unsupported as ex:
        r.lines.append(f"train      could not replay {pipe.inputs_cls}: {ex}")
        r.lines.append(f"verdict    CANNOT TELL: {ex}")
        return r

    tc = float(np.median(taught_c)) if taught_c else float(close_val)
    to = float(np.median(taught_o)) if taught_o else float(open_val)
    act_steps = [s for s in train_steps if "_parse_image" not in s.text]
    step_str = "; ".join(f"{opi.rel(s.file)}:{s.line}: {s.text}" for s in act_steps[:4]) or "(pass-through)"
    r.lines.append(f"train      {step_str}")
    r.lines.append(f"           -> model is taught {_fmt(tc)} while closing, {_fmt(to)} while open")

    # 3. Replay Outputs (deploy)
    try:
        probe = np.zeros((2, all_tf_a[0].shape[1]), dtype=np.float64)
        probe[0, g_idx] = tc
        probe[1, g_idx] = to
        dep_out, _dep_steps = opi.replay_outputs(pipe, probe)
        dep_idx = g_idx if g_idx < dep_out.shape[1] else (dep_out.shape[1] - 1)
        dc, do = float(dep_out[0, dep_idx]), float(dep_out[1, dep_idx])
    except Unsupported as ex:
        r.lines.append(f"deploy     could not replay {pipe.outputs_cls}: {ex}")
        r.lines.append(f"verdict    CANNOT TELL: {ex}")
        return r
    r.lines.append(f"deploy     {pipe.outputs_cls} -> robot receives {_fmt(dc)} for close, {_fmt(do)} for open")

    # 4. Norm stats comparison (after replaying OpenPI input transforms!)
    norm_bad = False
    if norm_stats_path:
        try:
            ns = load_norm_stats(norm_stats_path)
            raw_a = np.concatenate(all_raw_a, axis=0)
            tf_a = np.concatenate(all_tf_a, axis=0)
            tf_s = np.concatenate(all_tf_s, axis=0)
            if "action" in ns and "mean" in ns["action"]:
                em = ns["action"]["mean"]
                es = ns["action"].get("std")
                d = min(len(em), tf_a.shape[1])
                raw_diff = float(np.max(np.abs(raw_a[:, :d].mean(axis=0) - em[:d])))
                tf_diff = float(np.max(np.abs(tf_a[:, :d].mean(axis=0) - em[:d])))
                r.data["norm_stats_actions_raw_max_mean_diff"] = round(raw_diff, 4)
                r.data["norm_stats_actions_transformed_max_mean_diff"] = round(tf_diff, 4)
                r.lines.append(
                    f"norm-stats actions mean max|diff|: raw={raw_diff:.3f} -> after {pipe.inputs_cls}={tf_diff:.3f}"
                )
                if es is not None and len(es) >= d:
                    z = np.abs(tf_a[:, :d].mean(axis=0) - em[:d]) / np.maximum(es[:d], 1e-6)
                    max_z = float(np.max(z))
                    r.data["norm_stats_actions_max_z"] = round(max_z, 3)
                    if max_z > 3.0:
                        norm_bad = True
                        r.warnings.append(f"transformed actions mean differs from norm_stats by {max_z:.1f} sigma")
            if "observation.state" in ns and "mean" in ns["observation.state"]:
                em_s = ns["observation.state"]["mean"]
                d_s = min(len(em_s), tf_s.shape[1])
                st_diff = float(np.max(np.abs(tf_s[:, :d_s].mean(axis=0) - em_s[:d_s])))
                r.data["norm_stats_state_transformed_max_mean_diff"] = round(st_diff, 4)
                r.lines.append(f"norm-stats state mean max|diff| after {pipe.inputs_cls}={st_diff:.3f}")
        except (OSError, ValueError, KeyError) as ex:
            r.warnings.append(f"could not compare --norm-stats: {ex}")

    # 5. Verdict
    r.data.update({
        "stack": "openpi",
        "config": pipe.config_name,
        "taught_close": tc,
        "taught_open": to,
        "deploy_close": dc,
        "deploy_open": do,
    })

    if pipe.policy_module == "libero_policy":
        ok_eval, eval_rel, eval_line, eval_why = opi.check_libero_eval_passthrough()
        if ok_eval:
            r.lines.append(f"eval       {eval_rel}:{eval_line} sends the policy action to env.step unchanged (LIBERO expects -1 open, +1 close)")
        else:
            where = f"{eval_rel}:{eval_line}" if eval_line else eval_rel
            r.lines.append(f"eval       not checked: {where}: {eval_why}")
        # LIBERO expects close > open (-1 open, +1 close)
        if tc < to:
            r.status = "mismatch"
            # Check if a policy step in libero_policy.py itself flipped the gripper
            policy_flipped = (tc > to) != (close_val > open_val)
            mut = next(
                (s for s in act_steps if s.file.endswith("libero_policy.py") and "action" in s.text.lower()),
                None,
            ) if policy_flipped else None
            if mut is not None:
                loc = f"{opi.rel(mut.file)}:{mut.line}"
                r.fixes.append(f"check {loc}: {mut.text}")
                r.lines.append(
                    f"verdict    GRIPPER FLIPPED: {loc} flips the gripper so the model is taught {_fmt(tc)} "
                    f"for close and {_fmt(to)} for open (LIBERO expects -1 open, +1 close)."
                )
            else:
                r.fixes.append(
                    f"convert gripper actions to LIBERO convention (-1 open, +1 close) before training with {pipe.config_name}"
                )
                r.lines.append(
                    f"verdict    GRIPPER FLIPPED: the model is taught {_fmt(tc)} while closing and {_fmt(to)} "
                    f"while open, backwards for LIBERO (-1 open, +1 close)."
                )
            return r
        if dc < do:
            r.status = "mismatch"
            r.lines.append(
                f"verdict    GRIPPER FLIPPED at deploy: {pipe.outputs_cls} flips the gripper ({_fmt(dc)} close, {_fmt(do)} open)."
            )
            return r
        if not ok_eval:
            where = f"{eval_rel}:{eval_line}" if eval_line else eval_rel
            r.status = "unknown"
            r.fixes.append(f"check {where}: {eval_why}")
            r.lines.append("verdict    CANNOT TELL: the model is taught the gripper the right way round, but "
                           f"{where}: {eval_why}, so what LIBERO receives was not checked.")
            return r
        r.status = "ok"
        r.lines.append("verdict    OK: the gripper reaches the model and LIBERO the right way round.")
        return r

    # ALOHA / other OpenPI policies: verify round-trip direction consistency + norm stats
    direction_known = measured or closes_at is not None
    same_dir = (dc > do) == (close_val > open_val) if (direction_known and dc != do and close_val != open_val) else True
    if not same_dir:
        r.status = "mismatch"
        r.lines.append(
            f"verdict    GRIPPER FLIPPED: recording closes at {_fmt(close_val)} (opens {_fmt(open_val)}), "
            f"but deploy outputs {_fmt(dc)} for close and {_fmt(do)} for open."
        )
        return r
    if norm_bad:
        r.status = "mismatch"
        r.lines.append("verdict    NORM STATS MISMATCH: transformed actions do not match the supplied norm_stats.json.")
        return r
    r.status = "ok"
    checked = []
    if direction_known:
        checked.append("the gripper comes back out of the policy the way the recording closes it")
    if norm_stats_path and "norm_stats_actions_transformed_max_mean_diff" in r.data:
        checked.append("the transformed actions match the supplied norm_stats.json")
    not_checked = [] if direction_known else ["gripper direction (no clear grasps; pass --closes-at VALUE)"]
    if not norm_stats_path:
        not_checked.append("norm stats (pass --norm-stats FILE)")
    msg = "verdict    OK: " + ("; ".join(checked) if checked else "nothing contradicts the setup")
    if not_checked:
        msg += f" (not checked: {', '.join(not_checked)})"
    r.lines.append(msg + ".")
    return r
