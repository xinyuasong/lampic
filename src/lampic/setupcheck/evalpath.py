"""What an eval script does to the model's action before the robot gets it.

The script is read backwards from `env.step(action)` to the line where the action comes out of the model, and
everything between the two is replayed on one action (see pyreplay). A line that can't be replayed and could change
the action raises Unsupported with its file and line: an edit is never overlooked."""
from __future__ import annotations

import ast
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np

from .pyreplay import Module, Replayer, Unsupported

# calls that hand out a fresh action: get_action(...), policy.predict_action(...), client.infer(...), queue.popleft()
_FROM_MODEL = re.compile(r"^(?!\w*(dummy|noop|zero|default))(popleft|pop|infer|(get|predict|sample|select|infer|next)\w*actions?\w*)$")
# calls that look at an action and leave it alone
_LOOKS = {"print", "append", "appendleft", "extend", "add", "info", "debug", "warning", "write", "log", "len", "str", "repr",
          "save", "put", "assert_allclose"}
# calls that give the same actions back
_SAME = {"tolist", "copy", "list", "array", "asarray", "len", "min", "max", "int"}


@dataclass
class Edit:
    """One line that made the action, and the gripper value after it."""
    file: str
    line: int
    text: str
    value: float


def _name(call: ast.Call) -> str:
    f = call.func
    return f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""


def _calls(node: ast.AST) -> Iterator[ast.Call]:
    return (n for n in ast.walk(node) if isinstance(n, ast.Call))


def _names(node: ast.AST | None) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)} if node is not None else set()


def _base(node: ast.AST) -> ast.AST:
    while isinstance(node, (ast.Subscript, ast.Attribute, ast.Starred)):
        node = node.value
    return node


def _targets(st: ast.AST) -> list[ast.expr]:
    ts = st.targets if isinstance(st, ast.Assign) else [st.target] if isinstance(st, (ast.AugAssign, ast.AnnAssign)) else []
    return [e for t in ts for e in (t.elts if isinstance(t, (ast.Tuple, ast.List)) else [t])]


def _blocks(st: ast.stmt) -> list[list[ast.stmt]]:
    out = [b for f in ("body", "orelse", "finalbody") if (b := getattr(st, f, None))]
    return out + [h.body for h in getattr(st, "handlers", [])] + [c.body for c in getattr(st, "cases", [])]


def _bound(st: ast.stmt) -> set[str]:
    """Plain names given a new value anywhere inside ST."""
    return {t.id for n in ast.walk(st) for t in _targets(n) if isinstance(t, ast.Name)}


class EvalPath:
    """The way of the action through SCRIPT. HELPERS are the files its functions come from."""

    def __init__(self, script: Module, helpers: list[Module], known: dict[str, object],
                 natives: dict[str, Callable] | None = None):
        self.script, self.helpers, self.known, self.natives = script, helpers, known, natives
        found = [w for w in self._find(script.tree.body, [], None) if w is not None]
        if not found:
            raise Unsupported("this file: no env.step(...) that gets the model's action", script.name, 1)
        if len(found) > 1:
            raise Unsupported("a second env.step(...) that gets an action", script.name, found[1][2].lineno)
        self.sources, self.body, self.step = found[0]

    # ---- reading the script
    def _find(self, body: list[ast.stmt], before: list[ast.stmt], fn: ast.FunctionDef | None) -> Iterator:
        """Every env.step(X) under BODY whose X comes from the model, as (the names the model's action gets, the
        statements after that, the call). BEFORE: what ran earlier in the same function."""
        for i, st in enumerate(body):
            seen = before + body[:i]
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                yield from self._find(st.body, [], st)
            elif isinstance(st, ast.ClassDef):
                yield from self._find(st.body, [], None)
            elif blocks := _blocks(st):
                for b in blocks:
                    yield from self._find(b, seen, fn)
            else:
                for c in _calls(st):
                    if (isinstance(c.func, ast.Attribute) and c.func.attr == "step" and c.args
                            and "env" in ast.unparse(c.func.value).lower()):
                        yield self._trace(seen, c, fn)

    def _trace(self, before: list[ast.stmt], step: ast.Call, fn: ast.FunctionDef | None):
        """Back from STEP to the model. None for a fixed action, such as the waiting steps at the start."""
        want = _names(step.args[0])
        for i in range(len(before) - 1, -1, -1):
            st = before[i]
            hit = _bound(st) & want
            if not hit:
                continue
            if _blocks(st):
                # a branch or loop: either every way through it takes a fresh action, or it edits the one there is
                ways = [self._ends_fresh(b, hit) for b in _blocks(st)]
                if all(ways) and (not isinstance(st, ast.If) or st.orelse):
                    for x in ways:
                        self._check_upstream(x, fn)
                    return hit, before[i + 1:], step
                if not any(self._fresh(x, hit) for x in ast.walk(st) if isinstance(x, (ast.Assign, ast.AnnAssign))):
                    continue
                raise Unsupported("an action that is taken from the model only sometimes", self.script.name, st.lineno)
            if self._fresh(st, hit):
                self._check_upstream(st, fn)
                return hit, before[i + 1:], step
            if isinstance(st, ast.Assign) and not (_names(st.value) & hit):
                want = (want - hit) | _names(st.value)
        params = {a.arg for a in fn.args.args + fn.args.kwonlyargs} if fn is not None else set()
        if hit := want & params - {"self", *self.known}:
            return hit, before, step
        return None

    def _ends_fresh(self, body: list[ast.stmt], names: set[str]) -> ast.stmt | None:
        """The statement that takes a fresh action in BODY, if nothing after it there changes the action."""
        st = next((st for st in reversed(body) if self._changes(st, names)), None)
        return st if st is not None and self._fresh(st, names) else None

    def _fresh(self, st: ast.AST, names: set[str]) -> bool:
        """Does ST give NAMES an action straight from the model, a queue or a chunk of actions?"""
        if not isinstance(st, (ast.Assign, ast.AnnAssign)) or st.value is None or _names(st.value) & names:
            return False
        v = st.value
        return any(_FROM_MODEL.match(_name(c)) for c in _calls(v)) or (
            isinstance(v, ast.Subscript) and isinstance(_base(v), ast.Name) and not isinstance(v.slice, ast.Slice))

    def _check_upstream(self, source: ast.stmt, fn: ast.FunctionDef | None) -> None:
        """SOURCE takes an action out of a queue or chunk: nothing may have changed the actions in there."""
        v = source.value
        held = {n.id for c in _calls(v) if _name(c) in ("pop", "popleft") for n in [_base(c.func)] if isinstance(n, ast.Name)}
        if isinstance(v, ast.Subscript) and isinstance(_base(v), ast.Name):
            held.add(_base(v).id)
        inside = list(ast.walk(fn if fn is not None else self.script.tree))
        while True:     # what was put into the queue, and what that was made from
            more = {n for c in inside if isinstance(c, ast.Call) and _name(c) in ("extend", "append")
                    and isinstance(_base(c.func), ast.Name) and _base(c.func).id in held for a in c.args for n in _names(a)}
            if more <= held:
                break
            held |= more
        for st in inside:
            if isinstance(st, (ast.Assign, ast.AnnAssign, ast.AugAssign)) and st is not source:
                for t in _targets(st):
                    b = _base(t)
                    if isinstance(b, ast.Name) and b.id in held and (
                            t is not b or isinstance(st, ast.AugAssign) or _names(st.value) & held):
                        raise Unsupported(f"this line: {ast.unparse(t)} is changed before the action is taken from it",
                                          self.script.name, st.lineno)
            if isinstance(st, ast.Call) and _name(st) in ("extend", "append") and isinstance(_base(st.func), ast.Name) \
                    and _base(st.func).id in held:
                for a in st.args:
                    if any(_name(c) not in _SAME for c in _calls(a)) or any(isinstance(n, (ast.BinOp, ast.UnaryOp))
                                                                            for n in [a, *getattr(a, "elts", [])]):
                        raise Unsupported(f"{ast.unparse(a)}, put into {_base(st.func).id}", self.script.name, st.lineno)

    # ---- replaying it
    def run(self, action: np.ndarray) -> tuple[np.ndarray, list[Edit]]:
        """(what env.step() gets for one ACTION of the model, the lines that made it)."""
        edits: list[Edit] = []

        def note(m: Module, st: ast.stmt, value: object) -> None:
            if m is self.script and isinstance(value, np.ndarray) and value.shape == np.shape(action):
                edits.append(Edit(m.name, st.lineno, m.src(st), float(value.ravel()[-1])))
        rp = Replayer([self.script, *self.helpers], self.natives, note)
        env = {**self.known, **{n: np.array(action, dtype=np.float64) for n in self.sources}}
        self._block(rp, self.body, env, set(self.sources), edits)
        out = np.asarray(rp.value(self.script, self.step.args[0], env), dtype=np.float64)
        if out.shape != np.shape(action):
            raise Unsupported(f"an action whose shape became {out.shape}", self.script.name, self.step.lineno)
        return out, edits

    def _block(self, rp: Replayer, body: list[ast.stmt], env: dict, live: set[str], edits: list[Edit]) -> None:
        for st in body:
            if isinstance(st, ast.If) and self._changes(st, live):
                self._block(rp, st.body if rp.value(self.script, st.test, env) else st.orelse, env, live, edits)
            elif isinstance(st, (ast.With, ast.Try)) and self._changes(st, live):
                self._block(rp, st.body, env, live, edits)
            elif _blocks(st):
                if self._changes(st, live):
                    raise Unsupported(f"a {type(st).__name__.lower()} that changes the action", self.script.name, st.lineno)
            elif isinstance(st, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                self._assign(rp, st, env, live, edits)
            elif isinstance(st, ast.Expr) and self._changes(st, live):
                rp.value(self.script, st.value, env)

    def _assign(self, rp: Replayer, st: ast.stmt, env: dict, live: set[str], edits: list[Edit]) -> None:
        targets = _targets(st)
        ours = self._changes(st, live)
        before = len(edits)
        try:
            rp.stmt(self.script, st, env)
        except Unsupported:
            if ours and not all(isinstance(t, ast.Name) for t in targets):
                raise
            for t in targets:           # its value is not known. That only matters if the action depends on it
                if isinstance(t, ast.Name):
                    env.pop(t.id, None)
                    live.discard(t.id)
            if ours and _bound(st) & (_names(self.step.args[0]) | self.sources):
                raise
            return
        if ours:
            live |= {t.id for t in targets if isinstance(t, ast.Name)}
            if len(edits) - before > 1:     # a function of the script: its own lines say more than the call
                edits.pop()
        else:
            del edits[before:]

    def _changes(self, st: ast.stmt, live: set[str]) -> bool:
        """Could ST change one of the arrays in LIVE, or make a new one from it?"""
        for n in ast.walk(st):
            if isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                if _names(n.value) & live or any(_names(_base(t)) & live for t in _targets(n)):
                    return True
            elif isinstance(n, ast.Expr) and isinstance(n.value, ast.Call) and not self._only_looks(n.value):
                c = n.value
                given = {a.id for a in [*c.args, *(k.value for k in c.keywords)] if isinstance(a, ast.Name)}
                own = _base(c.func)
                if given & live or (isinstance(c.func, ast.Attribute) and isinstance(own, ast.Name) and own.id in live):
                    return True
        return False

    def _only_looks(self, call: ast.Call) -> bool:
        return _name(call) in _LOOKS and not any(_name(call) in m.funcs for m in (self.script, *self.helpers))
