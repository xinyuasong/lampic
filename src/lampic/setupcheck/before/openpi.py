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

from ...checks.norm import load_norm_stats
from ...schema import Dataset
from ..recording import Gripper, NotTold, closes_line, how_known, read_gripper
from ..result import SetupResult
from ..result import fmt as _fmt
from .evalpath import EvalPath
from .groot import libero_fault
from .pyreplay import Module, Replayer, StandIn, Step, Unsupported, find_up, relative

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
    unread: list[str] = field(default_factory=list)     # transforms behind a condition lampic can't evaluate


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
        unread: list[str] = []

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
                    else:
                        made = {self._call_name(c) for c in ast.walk(st) if isinstance(c, ast.Call)}
                        if "Group" in made and any(n.endswith("Inputs") or n.endswith("Outputs") for n in made):
                            raise Unsupported(f"transforms that depend on {ast.unparse(st.test)}", rel_cfg, st.lineno)
                        if made & {"DeltaActions", "make_bool_mask", "RepackTransform"}:
                            unread.append(f"{rel_cfg}:{st.lineno}: if {ast.unparse(st.test)}: ...")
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
            unread=unread,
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
        return Module.parse(path, self.repo)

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
            model_types = {t: t for t in ("PI0", "PI05", "PI0_FAST")}
            res = rep._run_func(mod, call_fn, [StandIn(**attrs), data_in],
                                extra_env={"_model": StandIn(ModelType=StandIn(**model_types))})
            st_out, ac_out = (self._array(res, key, mod, call_fn) for key in ("state", "actions"))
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

        rep = Replayer([mod])
        res = rep._run_func(mod, call_fn, [StandIn(**attrs), {"actions": np.asarray(actions, dtype=np.float64).copy()}])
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
    try:
        states, actions, steps = zip(*(opi.replay_inputs(pipe, e.state, e.action) for e in g.episodes), strict=True)
    except Unsupported as ex:
        r.lines.append(f"train      could not replay {pipe.inputs_cls}: {ex}")
        raise
    if any(a.shape[1] <= g.column for a in actions):
        raise Unsupported(f"{pipe.inputs_cls}: it drops the gripper column {g.column}", pipe.config_file, pipe.data_line)
    act_steps = [s for s in steps[-1] if "_parse_image" not in s.text]
    r.lines.append("train      " + ("; ".join(f"{opi.rel(s.file)}:{s.line}: {s.text}" for s in act_steps[:4])
                                    or "(pass-through)"))
    r.data.update(stack="openpi", config=pipe.config_name)
    stats_ok = _norm_stats(r, pipe, g, states, actions, norm_stats_path) if norm_stats_path else None
    if not g.closing:
        return _other_verdict(r, pipe, g, None, stats_ok, norm_stats_path)

    # 3. what the model is taught, and what the policy's Outputs make of it at deploy
    tc, to = g.per_state([a[:, g.column] for a in actions], "what the model is taught")
    r.lines.append(f"           -> model is taught {_fmt(tc)} while closing, {_fmt(to)} while open")
    probe = np.zeros((2, actions[0].shape[1]))
    probe[:, g.column] = tc, to
    try:
        sent, _ = opi.replay_outputs(pipe, probe)
    except Unsupported as ex:
        r.lines.append(f"deploy     could not replay {pipe.outputs_cls}: {ex}")
        raise
    if g.column >= sent.shape[1]:
        return r.end("mismatch", f"GRIPPER LOST at deploy: {pipe.outputs_cls} sends the first {sent.shape[1]} action values "
                                 f"to the robot, and this recording's gripper is '{g.name}' in column {g.column}.")
    dc, do = (float(v) for v in sent[:, g.column])
    r.lines.append(f"deploy     {pipe.outputs_cls} -> robot receives {_fmt(dc)} for close, {_fmt(do)} for open")
    r.data.update(taught_close=tc, taught_open=to, deploy_close=dc, deploy_open=do)
    if pipe.policy_module == "libero_policy":
        return _libero_verdict(r, opi, pipe, g, act_steps, sent)
    return _other_verdict(r, pipe, g, (dc, do), stats_ok, norm_stats_path)


def _norm_stats(r: SetupResult, pipe: PipelineSpec, g: Gripper, states, actions, path: str) -> bool | None:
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
        d = min(len(mean), taught.shape[1])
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
        return r.end("ok", "OK: the gripper reaches the model and LIBERO the right way round.")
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
    not_checked = [] if sent is not None else ["gripper direction (no clear grasps; pass --closes-at VALUE)"]
    if stats_ok:
        checked.append("the transformed actions match the supplied norm_stats.json")
    else:
        not_checked.append("norm stats (the file has no action mean and std to compare with)" if norm_stats_path else
                           "norm stats (pass --norm-stats FILE)")
    if not checked:
        raise NotTold(f"nothing could be compared: {', '.join(not_checked)}")
    return r.end("ok", "OK: " + "; ".join(checked)
                 + (f" (not checked: {', '.join(not_checked)})" if not_checked else "") + ".")
