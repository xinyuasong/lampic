"""Replay a small, numeric subset of Python on numpy arrays, straight from a project's source.

Used to run a training stack's own data-transform and deploy code on a real recording without
installing the stack (TensorFlow, JAX, torch). It supports what gripper/action transforms are
written with: assignments, subscripts and slices, arithmetic, `if` on known values, returns, and
calls to tf/np functions or to other functions in the parsed files. Anything else raises
Unsupported with the file and line, so a result is never guessed."""
from __future__ import annotations

import ast
import hashlib
import io
import operator
import os
import tokenize
import types
from collections.abc import Callable, Iterator
from contextlib import contextmanager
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
    name: str = ""       # how messages name the file: its path inside the checkout
    imports: dict[str, tuple[str, str]] = field(default_factory=dict)    # name here -> (module, name there)

    @classmethod
    def parse(cls, path: str, root: str | None = None) -> Module:
        """Read PATH the way Python does (a byte order mark and a coding line count). Raises Unsupported when
        Python couldn't read it either."""
        name = relative(path, root) if root else path
        with open(path, "rb") as f:
            raw = f.read()
        try:
            tree = ast.parse(raw, filename=path)
            encoding, _ = tokenize.detect_encoding(io.BytesIO(raw).readline)
            text = io.TextIOWrapper(io.BytesIO(raw), encoding).read()
        except SyntaxError as e:
            raise Unsupported(f"this file: {e.msg}", name, e.lineno or 1) from None
        except (ValueError, LookupError, RecursionError, MemoryError) as e:
            raise Unsupported(f"this file: {e}", name, 1) from None
        m = cls(path, tree, text.split("\n"), name=name)
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                m.funcs[node.name] = node
            else:       # a name that is given something else further down is no longer that function
                for name in stored(node) & set(m.funcs):
                    del m.funcs[name]
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                m.imports.update({a.asname or a.name: (node.module or "", a.name) for a in node.names})
        return m

    def src(self, node: ast.AST) -> str:
        return " ".join(self.lines[node.lineno - 1].split())


def base(node: ast.AST) -> ast.AST:
    """The `x` of x[0], x.y and x.y[0]."""
    while isinstance(node, (ast.Subscript, ast.Attribute, ast.Starred)):
        node = node.value
    return node


def stored(node: ast.AST) -> set[str]:
    """Every name that running NODE may set or change: x = 1, x[0] = 1, x.y = 1, for x in ..., def x(), import x."""
    out: set[str] = set()
    for n in ast.walk(node):
        if isinstance(getattr(n, "ctx", None), ast.Store) and isinstance(b := base(n), ast.Name):
            out.add(b.id)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(n.name)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            out |= {(a.asname or a.name).split(".")[0] for a in n.names}
    return out


def body_hash(fn: ast.FunctionDef) -> str:
    """The same for two functions that differ only in layout, comments, docstring and annotations, on every Python."""
    def flat(x) -> str:
        if isinstance(x, ast.AST):
            inside = ((k, flat(v)) for k, v in ast.iter_fields(x) if k not in ("ctx", "kind", "annotation", "returns"))
            return f"{type(x).__name__}({','.join(f'{k}={v}' for k, v in inside if v)})"
        if isinstance(x, list):
            return ";".join(map(flat, x))
        return "" if x is None else repr(x)
    body = fn.body[1:] if ast.get_docstring(fn) is not None else fn.body
    return hashlib.sha256(flat([fn.args, *fn.decorator_list, *body]).encode()).hexdigest()[:16]


def relative(path: str, root: str) -> str:
    """PATH inside the checkout ROOT, always with forward slashes."""
    try:
        return os.path.relpath(path, root).replace(os.sep, "/")
    except ValueError:  # another drive on Windows
        return path


def find_up(start: str, ok: Callable[[str], bool], levels: int = 6) -> str | None:
    """START or the closest folder above it for which OK(folder)."""
    d = os.path.abspath(start)
    for _ in range(levels):
        if ok(d):
            return d
        if os.path.dirname(d) == d:
            break
        d = os.path.dirname(d)
    return None


# A training checkout can come from anywhere, so nothing in it may ask for unbounded memory or time.
MAX_CELLS = 50_000_000
MAX_ITEMS = 100_000
MAX_BITS = 4096
MAX_POW = 64
MAX_DEPTH = 40
MAX_TURNS = 200_000


def _fits(shape) -> None:
    n = 1
    for k in np.atleast_1d(np.asarray(shape, dtype=object)):
        n *= int(k)
    if n > MAX_CELLS:
        raise OverflowError("an array too large to replay")


_FLOATS = {"float16", "float32", "float64"}
_DTYPES = {"int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "bool"} | _FLOATS


def _cast(x, dtype=None):
    """np.asarray / tf.cast. Every float is kept in double precision."""
    if dtype is None:
        return np.asarray(x)
    name = str(dtype)
    if name not in _DTYPES:
        raise ValueError(f"unknown dtype {name[:40]}")
    return np.asarray(x).astype(np.float64 if name in _FLOATS else name)


def _array(x, dtype=None):
    """np.array: always a copy, so a change to it leaves the original alone."""
    return np.array(_cast(x, dtype))


def _clip(x, lo=None, hi=None, **k):
    lo = k.pop("a_min", k.pop("min", k.pop("clip_value_min", lo)))
    hi = k.pop("a_max", k.pop("max", k.pop("clip_value_max", hi)))
    if k:
        raise TypeError(f"clip() with {', '.join(k)}")
    return np.clip(x, lo, hi)


def _concat(values, axis=0):
    values = [np.asarray(v) for v in values]
    _fits(sum(v.size for v in values))
    return np.concatenate(values, axis=axis)


def _filled(make):
    def f(shape, dtype="float64"):
        _fits(shape)
        return _cast(make(shape), dtype)
    return f


# Array methods with no effect on the array itself.
ARRAY_METHODS: types.MappingProxyType[str, Callable] = types.MappingProxyType({
    "astype": lambda x, dtype, copy=True: _cast(x, dtype),
    "clip": _clip,
    "copy": lambda x: x.copy(),
    "flatten": lambda x: x.flatten(),
    "reshape": lambda x, *shape: x.reshape(*shape),
    "round": lambda x, decimals=0: np.round(x, decimals),
    "squeeze": lambda x, axis=None: x.squeeze(axis),
    "tolist": lambda x: x.tolist(),
})

DICT_METHODS: types.MappingProxyType[str, Callable] = types.MappingProxyType({
    "copy": lambda x: x.copy(),
    "get": lambda x, key, other=None: x.get(key, other),
    "items": lambda x: [[k, v] for k, v in x.items()],
    "keys": lambda x: list(x),
    "values": lambda x: list(x.values()),
})
_KINDS = {"floating": np.floating, "integer": np.integer}


def _copy(x, deep=False):
    """copy.copy, copy.deepcopy and np.copy of an array or of a dict with arrays."""
    if not isinstance(x, (dict, np.ndarray)):
        raise TypeError(f"a copy of a {type(x).__name__}")
    return {k: _copy(v, True) for k, v in x.items()} if deep and isinstance(x, dict) else x.copy()


def _pad_to_dim(x, target_dim, axis=-1, value=0.0):
    """OpenPI's transforms.pad_to_dim."""
    x = np.asarray(x)
    more = target_dim - x.shape[axis]
    _fits(x.size + max(more, 0) * x.size // max(x.shape[axis], 1))
    widths = [(0, 0)] * x.ndim
    widths[axis] = (0, max(more, 0))
    return np.pad(x, widths, constant_values=value)


# tf/np functions used in action transforms, mapped to numpy. Keys are the last attribute name.
BUILTINS: types.MappingProxyType[str, Callable] = types.MappingProxyType({
    "clip_by_value": _clip,
    "clip": _clip,
    "concat": _concat,
    "concatenate": _concat,
    "cast": _cast,
    "where": lambda c, *ab: np.where(c, *ab),
    "sign": np.sign,
    "abs": np.abs,
    "round": np.round,
    "maximum": np.maximum,
    "minimum": np.minimum,
    "logical_not": np.logical_not,
    "asarray": _cast,
    "array": _array,
    "float32": lambda x: _cast(x, "float32"),
    "arcsin": np.arcsin,
    "arctan2": np.arctan2,
    "zeros_like": np.zeros_like,
    "zeros": _filled(np.zeros),
    "ones": _filled(np.ones),
    "sqrt": np.sqrt,
    "isfinite": np.isfinite,
    "issubdtype": lambda a, kind: np.issubdtype(a, _KINDS[kind]),
    "pad_to_dim": _pad_to_dim,
    "set": lambda x=(): set(_known(x)),
    "list": lambda x=(): list(_known(x)),
    "tuple": lambda x=(): list(_known(x)),
    "dict": lambda x=(), **more: dict(x, **more),
    "copy": lambda x: _copy(x),
    "deepcopy": lambda x: _copy(x, deep=True),
    "len": len,
    "float": float,
})

# Attributes replayed code may read on arrays. Everything else, and any name starting with "_", stops the replay,
# so code from a training checkout can never reach Python internals (obj.__init__.__globals__ ...).
ARRAY_ATTRS = {"shape", "ndim", "T", "size", "dtype"}


def _known(x):
    """X, if it is something with a known and small number of items."""
    if not isinstance(x, (list, tuple, dict, set, np.ndarray)) or len(x) > MAX_ITEMS:
        raise TypeError(f"a loop over {type(x).__name__}")
    return x


def _readable(base, attr: str) -> bool:
    if attr.startswith("_"):
        return False
    if isinstance(base, (np.ndarray, np.generic)):
        return attr in ARRAY_ATTRS
    if isinstance(base, StandIn) and attr in vars(base):
        v = vars(base)[attr]
        return isinstance(v, (str, int, float, bool, tuple, list, dict, np.ndarray, np.generic, type(None), StandIn))
    return False


class StandIn:
    """An object of the training code (`self`, `cfg`) with only the plain values Lampic knows."""

    def __init__(self, **values):
        self.__dict__.update(values)


def _bounded(op: Callable) -> Callable:
    """OP on two values, refused when the result would be out of all proportion."""
    def f(a, b):
        if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
            _fits(np.broadcast_shapes(a.shape, b.shape))
        elif isinstance(a, int) and isinstance(b, int):
            bits = a.bit_length() * b if op is operator.pow else a.bit_length() + b.bit_length()
            if bits > MAX_BITS:
                raise OverflowError("a number too large to replay")
        elif op is operator.mul and isinstance(a, int):
            a, b = b, a
        if isinstance(a, (str, bytes, list, tuple)):
            n = len(a) * b if isinstance(b, int) else len(a) + len(b) if hasattr(b, "__len__") else 0
            if n > MAX_ITEMS:
                raise OverflowError("a sequence too long to replay")
        if op is operator.pow and isinstance(b, (int, float, np.number)) and abs(float(b)) > MAX_POW:
            raise OverflowError("an exponent too large to replay")
        return op(a, b)
    return f


_BIN = {node: _bounded(op) for node, op in (
    (ast.Add, operator.add), (ast.Sub, operator.sub), (ast.Mult, operator.mul), (ast.Div, operator.truediv),
    (ast.FloorDiv, operator.floordiv), (ast.Mod, operator.mod), (ast.Pow, operator.pow))}
_CMP = {ast.Gt: operator.gt, ast.GtE: operator.ge, ast.Lt: operator.lt, ast.LtE: operator.le,
        ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Is: operator.is_, ast.IsNot: operator.is_not,
        ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b}


@contextmanager
def _line(m: Module, node: ast.AST) -> Iterator[None]:
    """Whatever goes wrong while replaying NODE is said with its file and line."""
    try:
        yield
    except (Unsupported, _Return):
        raise
    except KeyError as e:
        raise Unsupported(f"this line: there is no {e} here", m.name, node.lineno) from None
    except (ArithmeticError, LookupError, TypeError, ValueError, AttributeError, MemoryError, RecursionError) as e:
        raise Unsupported(f"this line: {str(e)[:200] or type(e).__name__}", m.name, node.lineno) from None


# Decorators that leave what a function gives alone.
_PLAIN_DECORATORS = {"staticmethod", "no_grad", "inference_mode", "cache", "lru_cache", "override", "wraps"}


class _Return(Exception):
    def __init__(self, value):
        self.value = value


class Replayer:
    """Runs functions from the given modules. `natives` replaces functions whose bodies use
    tf.scan/tf.cond (written out in numpy following their source), by name. Everything that can't be replayed,
    for whatever reason, raises Unsupported.

    With `tensors`, arrays follow TensorFlow's rule instead of numpy's: `x *= 2` makes a new x, and other names for
    the old one keep it."""

    def __init__(self, modules: list[Module], natives: dict[str, Callable] | None = None,
                 on_assign: Callable[[Module, ast.stmt, Any], None] | None = None, tensors: bool = False):
        self.modules = modules
        self.on_assign = on_assign or (lambda m, st, value: None)     # told the array after each line that changes one
        self.natives = natives or {}
        self.steps: list[Step] = []
        self.depth = 0
        self.turns = 0
        self.tensors = tensors

    def find(self, name: str, here: Module | None = None) -> tuple[Module, ast.FunctionDef] | None:
        """The function that NAME stands for in the module HERE."""
        if here is not None and name in here.funcs:
            return here, here.funcs[name]
        modules = self.modules
        if here is not None and name in here.imports:
            where, name = here.imports[name]
            stem = where.rsplit(".", 1)[-1]
            modules = [m for m in modules if stem in ("", os.path.splitext(os.path.basename(m.path))[0])]
        return next(((m, m.funcs[name]) for m in modules if name in m.funcs), None)

    # ---- statements
    def _run_func(self, m: Module, fn: ast.FunctionDef, args: list, kwargs: dict | None = None,
                  extra_env: dict[str, Any] | None = None):
        if self.depth >= MAX_DEPTH:
            raise RecursionError("calls nested too deep to replay")
        for d in fn.decorator_list:
            f = d.func if isinstance(d, ast.Call) else d
            if (f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")) not in _PLAIN_DECORATORS:
                raise Unsupported(f"{fn.name}(), which has the decorator @{ast.unparse(d)}", m.name, fn.lineno)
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
        self.depth += 1
        try:
            with np.errstate(all="ignore"):
                self.block(m, fn.body, env)
        except _Return as r:
            return r.value
        finally:
            self.depth -= 1
        return None

    def call_function(self, name: str, args: list, kwargs: dict | None = None, here: Module | None = None):
        if native := self.native(name, here):
            return native(*args, **(kwargs or {}))
        hit = self.find(name, here)
        if hit is None:
            raise KeyError(name)
        m, fn = hit
        return self._run_func(m, fn, args, kwargs)

    def native(self, name: str | None, here: Module | None = None) -> Callable | None:
        """Lampic's own version of the function NAME, unless the module HERE has another one under that name."""
        if here is not None and name in here.imports:
            name = here.imports[name][1]
        return self.natives.get(name)

    def block(self, m: Module, body: list[ast.stmt], env: dict):
        for st in body:
            self.stmt(m, st, env)

    def stmt(self, m: Module, st: ast.stmt, env: dict):
        with _line(m, st):
            self._stmt(m, st, env)

    def value(self, m: Module, node: ast.expr, env: dict):
        """What the expression NODE gives."""
        with _line(m, node):
            return self.expr(m, node, env)

    def _stmt(self, m: Module, st: ast.stmt, env: dict):
        if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant):
            return  # docstring
        if isinstance(st, ast.Assign):
            v = self.expr(m, st.value, env)
            for t in st.targets:
                self.assign(m, t, v, env)
            self._tell(m, st, st.targets[0], env)
            return
        if isinstance(st, ast.AnnAssign):
            if st.value is not None:
                self.assign(m, st.target, self.expr(m, st.value, env), env)
                self._tell(m, st, st.target, env)
            return
        if isinstance(st, ast.FunctionDef):
            env[st.name] = (m, st)
            return
        if isinstance(st, ast.AugAssign):
            cur = self.expr(m, st.target, env)
            op = _BIN.get(type(st.op))
            if op is None:
                raise Unsupported(type(st.op).__name__, m.name, st.lineno)
            self.steps.append(Step(m.path, st.lineno, m.src(st)))
            new = op(cur, self.expr(m, st.value, env))
            if isinstance(cur, np.ndarray) and not self.tensors:    # in place: every other name for it sees the change
                cur[...] = new
                new = cur
            self.assign(m, st.target, new, env)
            self._tell(m, st, st.target, env)
            return
        if isinstance(st, ast.Return):
            raise _Return(self.expr(m, st.value, env) if st.value is not None else None)
        if isinstance(st, ast.If):
            self.block(m, st.body if self.expr(m, st.test, env) else st.orelse, env)
            return
        if isinstance(st, (ast.Assert, ast.Pass)):
            return
        if isinstance(st, ast.For) and not st.orelse:
            for v in self._loop(m, st.iter, env):
                self.assign(m, st.target, v, env)
                self.block(m, st.body, env)
            return
        if isinstance(st, ast.Raise):
            raise Unsupported("code that stops here with an error", m.name, st.lineno)
        raise Unsupported(type(st).__name__, m.name, st.lineno)

    def _loop(self, m: Module, node: ast.expr, env: dict) -> Iterator:
        for v in list(_known(self.expr(m, node, env))):
            self.turns += 1
            if self.turns > MAX_TURNS:
                raise OverflowError("a loop too long to replay")
            yield v

    def _tell(self, m: Module, st: ast.stmt, target: ast.expr, env: dict):
        while isinstance(target, ast.Subscript):
            target = target.value
        if isinstance(target, ast.Name):
            self.on_assign(m, st, env.get(target.id))

    def assign(self, m: Module, target: ast.expr, value, env: dict):
        if isinstance(target, ast.Name):
            env[target.id] = value
            return
        if isinstance(target, (ast.Tuple, ast.List)):
            vals = list(value)
            if len(vals) != len(target.elts):
                raise Unsupported("unpacking of a different length", m.name, target.lineno)
            for t, v in zip(target.elts, vals, strict=False):
                self.assign(m, t, v, env)
            return
        if isinstance(target, ast.Subscript):
            obj = self.expr(m, target.value, env)
            key = self.index(m, target.slice, env)
            if isinstance(obj, np.ndarray):
                self.steps.append(Step(m.path, target.lineno, m.src(target)))
                obj[key] = value
            elif type(obj) in (dict, list):
                obj[key] = value
            else:
                raise Unsupported(f"assignment into {type(obj).__name__}", m.name, target.lineno)
            return
        raise Unsupported(f"assignment to {type(target).__name__}", m.name, target.lineno)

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
            raise Unsupported(f"unknown name {node.id!r}", m.name, node.lineno)
        if isinstance(node, ast.Attribute):
            base = self.expr(m, node.value, env) if not (isinstance(node.value, ast.Name) and node.value.id not in env) else None
            if node.attr.startswith("_"):
                raise Unsupported(f"attribute {ast.unparse(node)}", m.name, node.lineno)
            if base is not None and _readable(base, node.attr):
                return getattr(base, node.attr)
            if node.attr in _DTYPES:
                return node.attr
            if node.attr in _KINDS:
                return node.attr
            if node.attr == "True_":
                return True
            if node.attr == "False_":
                return False
            raise Unsupported(f"attribute {ast.unparse(node)}", m.name, node.lineno)
        if isinstance(node, ast.Subscript):
            obj = self.expr(m, node.value, env)
            return obj[self.index(m, node.slice, env)]
        if isinstance(node, ast.BinOp):
            op = _BIN.get(type(node.op))
            if op is None:
                raise Unsupported(type(node.op).__name__, m.name, node.lineno)
            return op(self.expr(m, node.left, env), self.expr(m, node.right, env))
        if isinstance(node, ast.BoolOp):
            stop = isinstance(node.op, ast.Or)
            for e in node.values:
                v = self.expr(m, e, env)
                if bool(v) == stop:
                    break
            return v
        if isinstance(node, ast.UnaryOp):
            v = self.expr(m, node.operand, env)
            if isinstance(node.op, ast.USub):
                return -v
            if isinstance(node.op, ast.UAdd):
                return v
            if isinstance(node.op, ast.Not):
                return not v
            raise Unsupported(type(node.op).__name__, m.name, node.lineno)
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            op = _CMP.get(type(node.ops[0]))
            if op is None:
                raise Unsupported(type(node.ops[0]).__name__, m.name, node.lineno)
            return op(self.expr(m, node.left, env), self.expr(m, node.comparators[0], env))
        if isinstance(node, (ast.List, ast.Tuple)):
            return [self.expr(m, e, env) for e in node.elts]
        if isinstance(node, ast.Dict):
            made: dict = {}
            for k, v in zip(node.keys, node.values, strict=True):
                if k is None:
                    made.update(self.expr(m, v, env))       # {**this, ...}
                else:
                    made[self.expr(m, k, env)] = self.expr(m, v, env)
            return made
        if isinstance(node, (ast.DictComp, ast.ListComp)) and len(node.generators) == 1:
            gen, inner = node.generators[0], dict(env)
            pairs = []
            for v in self._loop(m, gen.iter, env):
                self.assign(m, gen.target, v, inner)
                if all(self.expr(m, c, inner) for c in gen.ifs):
                    pairs.append((self.expr(m, node.key, inner), self.expr(m, node.value, inner))
                                 if isinstance(node, ast.DictComp) else self.expr(m, node.elt, inner))
            return dict(pairs) if isinstance(node, ast.DictComp) else pairs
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
            if self.native(name, m) or (name and self.find(name, m)):
                self.steps.append(Step(m.path, node.lineno, m.src(node)))
                return self.call_function(name, args, kwargs, m)
            if (isinstance(node.func, ast.Attribute) and (name in DICT_METHODS or name in ARRAY_METHODS)
                    and not (isinstance(node.func.value, ast.Name) and node.func.value.id not in env)):
                base = self.expr(m, node.func.value, env)       # once: it may be a call that changes something
                if name in DICT_METHODS and isinstance(base, dict):
                    return DICT_METHODS[name](base, *args, **kwargs)
                if name in ARRAY_METHODS and isinstance(base, (np.ndarray, np.generic)):
                    if name == "clip":
                        self.steps.append(Step(m.path, node.lineno, m.src(node)))
                    return ARRAY_METHODS[name](base, *args, **kwargs)
            if name in BUILTINS:
                if name in ("clip_by_value", "clip", "sign", "where"):
                    self.steps.append(Step(m.path, node.lineno, m.src(node)))
                return BUILTINS[name](*args, **kwargs)
            raise Unsupported(f"call to {ast.unparse(node.func)}", m.name, node.lineno)
        raise Unsupported(type(node).__name__, m.name, getattr(node, "lineno", 0))
