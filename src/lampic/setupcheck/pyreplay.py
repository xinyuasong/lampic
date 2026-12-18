"""Replay a small, numeric subset of Python on numpy arrays, straight from a project's source.

Used to run a training stack's own data-transform and deploy code on a real recording without
installing the stack (TensorFlow, JAX, torch). It supports what gripper/action transforms are
written with: assignments, subscripts and slices, arithmetic, `if` on known values, returns, and
calls to tf/np functions or to other functions in the parsed files. Anything else raises
Unsupported with the file and line, so a result is never guessed."""
from __future__ import annotations

import ast
import operator
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np


class Unsupported(Exception):
    def __init__(self, what: str, file: str, line: int):
        super().__init__(f"{file}:{line}: cannot replay {what}")
        self.what, self.file, self.line = what, file, line


@dataclass
class Step:
    """One operation that touched the traced value, with where it is in the source."""
    file: str
    line: int
    text: str


@dataclass
class Module:
    path: str
    tree: ast.Module
    lines: list[str]
    funcs: dict[str, ast.FunctionDef] = field(default_factory=dict)

    @classmethod
    def parse(cls, path: str) -> Module:
        with open(path, encoding="utf-8") as f:
            src = f.read()
        tree = ast.parse(src, filename=path)
        m = cls(path, tree, src.splitlines())
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                m.funcs[node.name] = node
        return m

    def src(self, node: ast.AST) -> str:
        return " ".join(self.lines[node.lineno - 1].split())


def _tf_concat(values, axis=0):
    return np.concatenate([np.asarray(v, dtype=np.float64) for v in values], axis=axis)


def _cast(x, *_a, **_k):
    return np.asarray(x, dtype=np.float64)


def _where(c, a=None, b=None):
    return np.where(c, a, b)


# tf/np functions used in action transforms, mapped to numpy. Keys are the last attribute name.
# side-effect-free ndarray methods (x.copy(), ...)
ARRAY_METHODS = {"copy", "astype", "reshape", "squeeze", "flatten"}

BUILTINS: dict[str, Callable] = {
    "clip_by_value": lambda x, lo, hi: np.clip(x, lo, hi),
    "clip": lambda x, lo, hi: np.clip(x, lo, hi),
    "concat": _tf_concat,
    "concatenate": _tf_concat,
    "cast": _cast,
    "where": _where,
    "sign": np.sign,
    "abs": np.abs,
    "round": np.round,
    "maximum": np.maximum,
    "minimum": np.minimum,
    "logical_not": np.logical_not,
    "asarray": lambda x, *a, **k: np.asarray(x, dtype=np.float64),
    "array": lambda x, *a, **k: np.asarray(x, dtype=np.float64),
    "float32": np.float32,
    "arcsin": np.arcsin,
    "arctan2": np.arctan2,
    "zeros_like": np.zeros_like,
    "zeros": np.zeros,
    "ones": np.ones,
    "sqrt": np.sqrt,
    "isfinite": np.isfinite,
}

_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Pow: operator.pow}
_CMP = {ast.Gt: operator.gt, ast.GtE: operator.ge, ast.Lt: operator.lt, ast.LtE: operator.le,
        ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b}


class _Return(Exception):
    def __init__(self, value):
        self.value = value


class Replayer:
    """Runs functions from the given modules. `natives` replaces functions whose bodies use
    tf.scan/tf.cond (written out in numpy following their source), by name."""

    def __init__(self, modules: list[Module], natives: dict[str, Callable] | None = None):
        self.modules = modules
        self.natives = natives or {}
        self.steps: list[Step] = []

    def find(self, name: str) -> tuple[Module, ast.FunctionDef] | None:
        for m in self.modules:
            if name in m.funcs:
                return m, m.funcs[name]
        return None

    # ---- statements
    def _run_func(self, m: Module, fn: ast.FunctionDef, args: list, kwargs: dict | None = None,
                  extra_env: dict[str, Any] | None = None):
        env: dict[str, Any] = dict(extra_env or {})
        params = [a.arg for a in fn.args.args]
        defaults = fn.args.defaults
        for p, d in zip(params[len(params) - len(defaults):], defaults, strict=False):
            env[p] = self.expr(m, d, env)
        for p, d in zip(fn.args.kwonlyargs, fn.args.kw_defaults, strict=False):
            if d is not None:
                env[p.arg] = self.expr(m, d, env)
        for p, v in zip(params, args, strict=False):
            env[p] = v
        env.update(kwargs or {})
        try:
            self.block(m, fn.body, env)
        except _Return as r:
            return r.value
        return None

    def call_function(self, name: str, args: list, kwargs: dict | None = None):
        if name in self.natives:
            return self.natives[name](*args, **(kwargs or {}))
        hit = self.find(name)
        if hit is None:
            raise KeyError(name)
        m, fn = hit
        return self._run_func(m, fn, args, kwargs)

    def block(self, m: Module, body: list[ast.stmt], env: dict):
        for st in body:
            self.stmt(m, st, env)

    def stmt(self, m: Module, st: ast.stmt, env: dict):
        if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant):
            return  # docstring
        if isinstance(st, ast.Assign):
            v = self.expr(m, st.value, env)
            for t in st.targets:
                self.assign(m, t, v, env)
            return
        if isinstance(st, ast.FunctionDef):
            env[st.name] = (m, st)
            return
        if isinstance(st, ast.AugAssign):
            cur = self.expr(m, st.target, env)
            op = _BIN.get(type(st.op))
            if op is None:
                raise Unsupported(type(st.op).__name__, m.path, st.lineno)
            self.steps.append(Step(m.path, st.lineno, m.src(st)))
            self.assign(m, st.target, op(cur, self.expr(m, st.value, env)), env)
            return
        if isinstance(st, ast.Return):
            raise _Return(self.expr(m, st.value, env) if st.value is not None else None)
        if isinstance(st, ast.If):
            self.block(m, st.body if self.expr(m, st.test, env) else st.orelse, env)
            return
        if isinstance(st, (ast.Assert, ast.Pass)):
            return
        raise Unsupported(type(st).__name__, m.path, st.lineno)

    def assign(self, m: Module, target: ast.expr, value, env: dict):
        if isinstance(target, ast.Name):
            env[target.id] = value
            return
        if isinstance(target, (ast.Tuple, ast.List)):
            vals = list(value)
            if len(vals) != len(target.elts):
                raise Unsupported("unpacking of a different length", m.path, target.lineno)
            for t, v in zip(target.elts, vals, strict=False):
                self.assign(m, t, v, env)
            return
        if isinstance(target, ast.Subscript):
            obj = self.expr(m, target.value, env)
            key = self.index(m, target.slice, env)
            if isinstance(obj, np.ndarray):
                self.steps.append(Step(m.path, target.lineno, m.src(target)))
                obj[key] = value
            else:
                obj[key] = value
            return
        raise Unsupported(f"assignment to {type(target).__name__}", m.path, target.lineno)

    # ---- expressions
    def index(self, m: Module, node: ast.expr, env: dict):
        if isinstance(node, ast.Slice):
            f = lambda n: None if n is None else self.expr(m, n, env)  # noqa: E731
            return slice(f(node.lower), f(node.upper), f(node.step))
        if isinstance(node, ast.Tuple):
            return tuple(self.index(m, e, env) for e in node.elts)
        return self.expr(m, node, env)

    def expr(self, m: Module, node: ast.expr, env: dict):
        if isinstance(node, ast.Constant):
            return Ellipsis if node.value is Ellipsis else node.value
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            if node.id in ("True", "False", "None"):
                return {"True": True, "False": False, "None": None}[node.id]
            raise Unsupported(f"unknown name {node.id!r}", m.path, node.lineno)
        if isinstance(node, ast.Attribute):
            base = self.expr(m, node.value, env) if not (isinstance(node.value, ast.Name) and node.value.id not in env) else None
            if base is not None and hasattr(base, node.attr):
                return getattr(base, node.attr)
            if node.attr in ("float32", "float64", "int32", "int64", "bool", "uint8"):
                return node.attr
            if node.attr == "True_":
                return True
            if node.attr == "False_":
                return False
            raise Unsupported(f"attribute {ast.unparse(node)}", m.path, node.lineno)
        if isinstance(node, ast.Subscript):
            obj = self.expr(m, node.value, env)
            return obj[self.index(m, node.slice, env)]
        if isinstance(node, ast.BinOp):
            op = _BIN.get(type(node.op))
            if op is None:
                raise Unsupported(type(node.op).__name__, m.path, node.lineno)
            return op(self.expr(m, node.left, env), self.expr(m, node.right, env))
        if isinstance(node, ast.UnaryOp):
            v = self.expr(m, node.operand, env)
            if isinstance(node.op, ast.USub):
                return -v
            if isinstance(node.op, ast.UAdd):
                return v
            if isinstance(node.op, ast.Not):
                return not v
            raise Unsupported(type(node.op).__name__, m.path, node.lineno)
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            op = _CMP.get(type(node.ops[0]))
            if op is None:
                raise Unsupported(type(node.ops[0]).__name__, m.path, node.lineno)
            return op(self.expr(m, node.left, env), self.expr(m, node.comparators[0], env))
        if isinstance(node, (ast.List, ast.Tuple)):
            return [self.expr(m, e, env) for e in node.elts]
        if isinstance(node, ast.Dict):
            return {self.expr(m, k, env): self.expr(m, v, env) for k, v in zip(node.keys, node.values, strict=False) if k is not None}
        if isinstance(node, ast.IfExp):
            return self.expr(m, node.body, env) if self.expr(m, node.test, env) else self.expr(m, node.orelse, env)
        if isinstance(node, ast.Call):
            name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", None)
            args = [self.expr(m, a, env) for a in node.args]
            kwargs = {k.arg: self.expr(m, k.value, env) for k in node.keywords if k.arg}
            if isinstance(node.func, ast.Name) and node.func.id in env and isinstance(env[node.func.id], tuple):
                nm, nfn = env[node.func.id]
                if isinstance(nfn, ast.FunctionDef):
                    self.steps.append(Step(m.path, node.lineno, m.src(node)))
                    return self._run_func(nm, nfn, args, kwargs)
            if name in self.natives or (name and self.find(name)):
                self.steps.append(Step(m.path, node.lineno, m.src(node)))
                return self.call_function(name, args, kwargs)
            if (isinstance(node.func, ast.Attribute) and name in ARRAY_METHODS
                    and not (isinstance(node.func.value, ast.Name) and node.func.value.id not in env)):
                base = self.expr(m, node.func.value, env)
                if isinstance(base, np.ndarray):
                    return getattr(base, name)(*args, **kwargs)
            if name in BUILTINS:
                if name in ("clip_by_value", "clip", "sign", "where"):
                    self.steps.append(Step(m.path, node.lineno, m.src(node)))
                return BUILTINS[name](*args, **kwargs)
            raise Unsupported(f"call to {ast.unparse(node.func)}", m.path, node.lineno)
        raise Unsupported(type(node).__name__, m.path, getattr(node, "lineno", 0))
