"""What an eval script does to the model's action before the robot gets it.

The script is read backwards from `env.step(action)` to the line where the action comes out of the model, and
everything between the two is replayed on one action (see pyreplay). A line that can't be replayed and could change
the action raises Unsupported with its file and line: an edit is never overlooked."""
from __future__ import annotations

import ast
import copy
import itertools
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np

from .pyreplay import Module, Replayer, StandIn, Unsupported, stored
from .pyreplay import base as _base

# calls that hand out a fresh action: get_action(...), policy.predict_action(...), client.infer(...), queue.popleft()
_FROM_MODEL = re.compile(r"^(?!\w*(dummy|noop|zero|default))(popleft|pop|infer|(get|predict|sample|select|infer|next)\w*actions?\w*)$")
# calls that look at an action and leave it alone
_LOOKS = {"print", "append", "appendleft", "extend", "add", "info", "debug", "warning", "write", "log", "len", "str", "repr",
          "save", "put", "assert_allclose"}
# calls that give the same actions back
_SAME = {"tolist", "copy", "list", "array", "asarray", "len", "min", "max", "int"}
# calls that only put the actions into another container
_KEEPS = {"tolist", "copy", "list", "array", "asarray", "cpu", "numpy", "detach", "to", "float", "astype", "squeeze", "tensor",
          "from_numpy", "result", "item", "contiguous", "deepcopy"}
# numpy and the like make new arrays, except for these functions and for anything with out=
_LIBRARIES = {"np", "numpy", "math", "torch", "tf", "jnp", "json"}
_IN_PLACE = {"put", "place", "putmask", "copyto", "fill_diagonal", "shuffle", "put_along_axis"}
_METHODS_IN_PLACE = {"fill", "sort", "put", "resize", "partition", "itemset", "byteswap", "setfield"}
_MODEL = "the model's action"       # stands for the model's call in a line that does more than call it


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


def _targets(st: ast.AST) -> list[ast.expr]:
    ts = st.targets if isinstance(st, ast.Assign) else [st.target] if isinstance(st, (ast.AugAssign, ast.AnnAssign)) else []
    return [e for t in ts for e in (t.elts if isinstance(t, (ast.Tuple, ast.List)) else [t])]


def _blocks(st: ast.stmt) -> list[list[ast.stmt]]:
    out = [b for f in ("body", "orelse", "finalbody") if (b := getattr(st, f, None))]
    return out + [h.body for h in getattr(st, "handlers", [])] + [c.body for c in getattr(st, "cases", [])]


def _in_first_line(st: ast.stmt) -> list[ast.Call]:
    """The calls in the condition of an if or a while, in what a for runs over, and in what a with opens."""
    if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) or not _blocks(st):
        return []
    return [c for part in ast.iter_child_nodes(st) if isinstance(part, (ast.expr, ast.withitem)) for c in _calls(part)]


def _sends(call: ast.Call) -> bool:
    """Is CALL env.step(action)?"""
    return isinstance(call.func, ast.Attribute) and call.func.attr == "step" and bool(call.args) \
        and "env" in ast.unparse(call.func.value).lower()


def _needs(lines: list[ast.AST]) -> set[str]:
    """The names that LINES read before they give them a value of their own."""
    out: set[str] = set()
    own: set[str] = set()
    for st in lines:
        out |= {n.id for n in ast.walk(st) if isinstance(n, ast.Name) and (isinstance(n.ctx, ast.Load) or isinstance(st, ast.AugAssign))} - own
        if isinstance(st, (ast.Assign, ast.AnnAssign)):
            own |= {t.id for t in _targets(st) if isinstance(t, ast.Name)}
    return out


def _bound(st: ast.stmt) -> set[str]:
    """Plain names given a new value anywhere inside ST."""
    return {t.id for n in ast.walk(st) for t in _targets(n) if isinstance(t, ast.Name)}


def _model_call(node: ast.AST | None) -> ast.Call | None:
    """The call in NODE that gives a fresh action."""
    return next((c for c in _calls(node) if _FROM_MODEL.match(_name(c))), None) if node is not None else None


def _only_unpacks(node: ast.AST, call: ast.Call) -> bool:
    """Is NODE nothing but CALL's result, indexed or put into another container?"""
    while node is not call:
        if isinstance(node, (ast.Subscript, ast.Attribute, ast.Starred, ast.Await)):
            node = node.value
        elif isinstance(node, ast.Call) and _name(node) in _KEEPS:
            inside = [n for n in [node.func, *node.args] if any(c is call for c in _calls(n))]
            if not inside:
                return False
            node = inside[0]
        else:
            return False
    return True


def _shares(node: ast.AST, live: set[str]) -> bool:
    """Could a change to what NODE gives change one of the arrays in LIVE too?"""
    if isinstance(node, ast.Name):
        return node.id in live
    if isinstance(node, ast.Subscript):     # action[-1] is a number of its own, action[-1:] a window on the action
        i = node.slice.operand if isinstance(node.slice, ast.UnaryOp) else node.slice
        return not isinstance(i, ast.Constant) and _shares(node.value, live)
    if isinstance(node, (ast.Attribute, ast.Starred)):
        return _shares(node.value, live)
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return any(_shares(e, live) for e in node.elts)
    if isinstance(node, ast.Dict):
        return any(_shares(e, live) for e in node.values)
    if isinstance(node, ast.Call) and _name(node) in ("reshape", "ravel", "view", "squeeze", "asarray", "numpy", "from_numpy",
                                                      "transpose", "swapaxes"):
        return any(_shares(n, live) for n in [node.func, *node.args])
    return False


class EvalPath:
    """The way of the action through SCRIPT. HELPERS are the files its functions come from."""

    def __init__(self, script: Module, helpers: list[Module], known: dict[str, object],
                 natives: dict[str, Callable] | None = None):
        self.script, self.helpers, self.known, self.natives = script, helpers, known, natives
        self._finder = Replayer([script, *helpers], natives)
        self._following: list[ast.AST] = []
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
                for c in filter(_sends, _in_first_line(st)):
                    if self._trace(seen, c, fn) is not None:
                        raise Unsupported("an action that is sent in the condition of another line", self.script.name, c.lineno)
                for b in blocks:
                    yield from self._find(b, seen, fn)
            else:
                for c in filter(_sends, _calls(st)):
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
                call = _model_call(st.value)
                if call is not None and not _only_unpacks(st.value, call):
                    self._check_upstream(st, fn)
                    return {_MODEL}, [self._after_the_call(st, call), *before[i + 1:]], step
                self._check_upstream(st, fn)
                return hit, before[i + 1:], step
            if isinstance(st, ast.Assign) and not (_names(st.value) & hit):
                want = (want - hit) | _names(st.value)
        params = {a.arg for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs} if fn is not None else set()
        if hit := want & params - {"self", *self.known}:
            callers = [c for c in _calls(self.script.tree) if _name(c) == fn.name]
            if hidden := [c for st in ast.walk(self.script.tree) if isinstance(st, ast.stmt) for c in _in_first_line(st)
                          if _name(c) == fn.name]:
                raise Unsupported(f"{fn.name}(), which sends an action and is called in the condition of another line",
                                  self.script.name, hidden[0].lineno)
            if not callers or fn.name in ("step", "apply_action"):
                return hit, before, step
            ways = []
            if fn not in self._following:       # two functions may call each other
                self._following.append(fn)
                ways = [w for w in self._given(fn, hit) if w[0] is not None]
                self._following.pop()
            if len(ways) != 1:
                raise Unsupported(f"{fn.name}(), which is given the action by another function of this file", self.script.name,
                                  callers[0].lineno)
            (sources, earlier, _), same = ways[0]
            theirs = {n for st in earlier for n in stored(st)} | sources
            if mixed := (_needs([*before, step.args[0]]) & theirs) - hit - same - set(self.known):
                raise Unsupported(f"{fn.name}(), where {min(mixed)!r} isn't the {min(mixed)!r} of the function that calls it",
                                  self.script.name, fn.lineno)
            return sources, [*earlier, *before], step
        return None

    def _given(self, fn: ast.FunctionDef, params: set[str], body: list[ast.stmt] | None = None,
               before: tuple[ast.stmt, ...] = (), inside: ast.FunctionDef | None = None) -> Iterator:
        """For every call of FN in this file: the way of the action to its PARAMS, as _trace gives it, and the names that
        stand for the same thing in FN and at the call."""
        for i, st in enumerate(body if body is not None else self.script.tree.body):
            seen = (*before, *(body or self.script.tree.body)[:i])
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if st is not fn:
                    yield from self._given(fn, params, st.body, (), None if isinstance(st, ast.ClassDef) else st)
            elif blocks := _blocks(st):
                for b in blocks:
                    yield from self._given(fn, params, b, seen, inside)
            else:
                for c in _calls(st):
                    if _name(c) == fn.name:
                        order = [a.arg for a in [*fn.args.posonlyargs, *fn.args.args] if a.arg != "self"]
                        plain = list(itertools.takewhile(lambda a: not isinstance(a, ast.Starred), c.args))
                        got = dict(zip(order, plain, strict=False)) | {k.arg: k.value for k in c.keywords}
                        if not params <= set(got):
                            if None in got or len(plain) < len(c.args):
                                raise Unsupported(f"this line: which action {fn.name}() gets", self.script.name, c.lineno)
                            yield None, set()
                            continue
                        hand_over = [ast.copy_location(ast.Assign([ast.Name(p, ast.Store())], got[p]), c) for p in sorted(params)]
                        end = ast.Call(c.func, [ast.Tuple([ast.Name(p, ast.Load()) for p in sorted(params)], ast.Load())], [])
                        yield (self._trace([*seen, *hand_over], ast.copy_location(end, c), inside),
                               {p for p, v in got.items() if isinstance(v, ast.Name) and v.id == p})

    def _after_the_call(self, st: ast.stmt, call: ast.Call) -> ast.stmt:
        """ST without its call of the model: what is left is an edit like any other. One action stands in for the call, so
        the [0] that takes the first action of a chunk goes with it."""
        class Swap(ast.NodeTransformer):
            def visit(self, node):
                first = isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) and node.slice.value == 0
                if ast.unparse(node.value if first else node) == ast.unparse(call):
                    return ast.copy_location(ast.Name(_MODEL, ast.Load()), node)
                return self.generic_visit(node)
        return Swap().visit(copy.deepcopy(st))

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
        self._check_function(_model_call(v), self.script)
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
            if (isinstance(st, (ast.Assign, ast.AnnAssign)) and st is not source and _bound(st) & held
                    and (call := _model_call(st.value)) is not None):
                self._check_function(call, self.script)
                if not _only_unpacks(st.value, call):
                    raise Unsupported(f"this line: {ast.unparse(call.func)}() is not the last thing that happens to the action "
                                      "before it is taken from here", self.script.name, st.lineno)
            if isinstance(st, ast.Call) and _name(st) in ("extend", "append") and isinstance(_base(st.func), ast.Name) \
                    and _base(st.func).id in held:
                for a in st.args:
                    if any(_name(c) not in _SAME for c in _calls(a)) or any(isinstance(n, (ast.BinOp, ast.UnaryOp))
                                                                            for n in [a, *getattr(a, "elts", [])]):
                        raise Unsupported(f"{ast.unparse(a)}, put into {_base(st.func).id}", self.script.name, st.lineno)

    def _check_function(self, call: ast.Call | None, here: Module, seen: tuple = ()) -> None:
        """CALL gives the model's action. When it calls a function of this checkout that also changes the action, what
        that function does is not on the way that is replayed, so it must not go unsaid."""
        hit = self._finder.find(_name(call), here) if call is not None else None
        if hit is None or hit[1] in seen:
            return
        m, fn = hit
        body = self._taken(m, fn.body)
        want = {n for st in body for r in ast.walk(st) if isinstance(r, ast.Return) and r.value is not None
                for n in self._made_of(r.value)}
        assigns = [n for st in body for n in ast.walk(st) if isinstance(n, (ast.Assign, ast.AnnAssign)) and n.value is not None]
        given = {n for a in assigns if _model_call(a.value) is not None for n in _bound(a)}
        while True:     # what the returned names are made from, windows on those, and what is made from the action
            more = {n for a in assigns for n in (
                self._made_of(a.value) if _bound(a) & want else _bound(a) if _shares(a.value, want) else ())}
            made = {n for a in assigns if _names(a.value) & given for n in _bound(a)}
            if more <= want and made <= given:
                break
            want |= more
            given |= made
        for n in (n for st in body for n in ast.walk(st)):
            if isinstance(n, ast.AnnAssign) and n.value is None:
                continue        # `action: np.ndarray` gives it no value
            if isinstance(n, ast.Return) and n.value is not None or isinstance(n, (ast.Assign, ast.AnnAssign)) and _bound(n) & want:
                bad = self._edits(n.value, want | given)
            elif isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                bad = any(isinstance(b := _base(t), ast.Name) and b.id in want for t in _targets(n))
            else:
                bad = isinstance(n, ast.Expr) and self._changes(n, want)
            if bad:
                raise Unsupported(f"{fn.name}(), which changes the action before it returns it", m.name, n.lineno)
        for c in {id(c): c for st in body for c in _calls(st) if _FROM_MODEL.match(_name(c))}.values():
            self._check_function(c, m, (*seen, fn))

    def _taken(self, m: Module, body: list[ast.stmt]) -> list[ast.stmt]:
        """BODY without the branches that this model doesn't take, as far as that is known."""
        out: list[ast.stmt] = []
        for st in body:
            if isinstance(st, ast.If):
                try:
                    out += self._taken(m, st.body if self._finder.value(m, st.test, dict(self.known)) else st.orelse)
                    continue
                except Unsupported:
                    pass
            out.append(st)
        return out

    def _made_of(self, node: ast.expr) -> set[str]:
        """The names whose arrays NODE gives on, not counting what goes into a call that makes something new."""
        if isinstance(node, ast.Call):
            if _FROM_MODEL.match(_name(node)) or _name(node) not in _KEEPS:
                return set()
            return {n for a in [node.func, *node.args] for n in self._made_of(a)} - _LIBRARIES
        if isinstance(node, ast.Name):
            return {node.id}
        if isinstance(node, (ast.Subscript, ast.Attribute)):
            return self._made_of(node.value)
        return {n for c in ast.iter_child_nodes(node) if isinstance(c, ast.expr) for n in self._made_of(c)}

    def _edits(self, node: ast.expr, names: set[str]) -> bool:
        """Does NODE calculate with an array in NAMES, or with the model's action, or give one to a function that might?"""
        def ours(n: ast.AST) -> bool:
            return bool(self._made_of(n) & names) or (c := _model_call(n)) is not None and _only_unpacks(n, c)
        if isinstance(node, ast.Call):
            if _FROM_MODEL.match(_name(node)):
                return False
            if _name(node) in _KEEPS:
                return any(self._edits(a, names) for a in [node.func, *node.args])
            f = [node.func.value] if isinstance(node.func, ast.Attribute) else []
            return _name(node) not in _SAME and any(ours(a) for a in [*f, *node.args, *(k.value for k in node.keywords)])
        if isinstance(node, (ast.BinOp, ast.UnaryOp)):
            return any(ours(c) for c in ast.iter_child_nodes(node))
        if isinstance(node, ast.Subscript):
            return self._edits(node.value, names)
        return any(self._edits(c, names) for c in ast.iter_child_nodes(node) if isinstance(c, ast.expr))

    # ---- replaying it
    def run(self, action: np.ndarray | dict[str, np.ndarray]) -> tuple[np.ndarray, list[Edit]]:
        """(what env.step() gets for one ACTION of the model, the lines that made it). A model that gives its action in
        parts has a dict."""
        whole = not isinstance(action, dict)
        edits: list[Edit] = []

        def note(m: Module, st: ast.stmt, value: object) -> None:
            if m is self.script and isinstance(value, np.ndarray) and (value.shape == np.shape(action) or not whole and value.size):
                edits.append(Edit(m.name, st.lineno, m.src(st), float(value.ravel()[-1])))
        rp = Replayer([self.script, *self.helpers], self.natives, note)
        self.steps = rp.steps
        env = {**self.known, **{n: np.array(action, dtype=np.float64) if whole else
                                {k: np.array(v, dtype=np.float64) for k, v in action.items()} for n in self.sources}}
        self._block(rp, self.body, env, set(self.sources), edits)
        out = np.asarray(rp.value(self.script, self.step.args[0], env), dtype=np.float64)
        if whole and out.shape != np.shape(action):
            raise Unsupported(f"an action whose shape became {out.shape}", self.script.name, self.step.lineno)
        return out, edits

    def _block(self, rp: Replayer, body: list[ast.stmt], env: dict, live: set[str], edits: list[Edit]) -> None:
        for st in body:
            changes = self._changes(st, live)
            if isinstance(st, ast.If):
                try:
                    way = st.body if rp.value(self.script, st.test, env) else st.orelse
                except Unsupported:
                    if changes:
                        raise
                    self._forget(stored(st), env, live)     # it may have given them another value, or not
                else:
                    self._block(rp, way, env, live, edits)
            elif isinstance(st, (ast.With, ast.Try)) and changes:
                self._block(rp, [*st.body, *getattr(st, "orelse", []), *getattr(st, "finalbody", [])], env, live, edits)
            elif _blocks(st):
                if changes:
                    raise Unsupported(f"a {type(st).__name__.lower()} that changes the action", self.script.name, st.lineno)
                self._forget(stored(st), env, live)
            elif isinstance(st, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                self._assign(rp, st, env, live, edits)
            elif isinstance(st, ast.Expr):
                if changes:
                    rp.value(self.script, st.value, env)
                elif isinstance(st.value, ast.Call) and not self._only_looks(st.value):
                    self._forget({n for n in _names(st.value) if isinstance(env.get(n), (list, dict, np.ndarray))}, env, live)

    def _forget(self, names: set[str], env: dict, live: set[str]) -> None:
        """NAMES may have any value now. A line that needs one of them can't be replayed."""
        for n in names:
            if isinstance(env.get(n), StandIn) and n in self.known:
                continue        # cfg.something = ...: Lampic knows only the values that say which model this is
            env.pop(n, None)
            live.discard(n)

    def _assign(self, rp: Replayer, st: ast.stmt, env: dict, live: set[str], edits: list[Edit]) -> None:
        targets = _targets(st)
        ours = self._changes(st, live)
        before = len(edits)
        was = self._last(env)
        try:
            rp.stmt(self.script, st, env)
        except Unsupported:
            if ours and (not all(isinstance(t, ast.Name) for t in targets) or self._gives_away(st.value, live)):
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
            now = self._last(env)
            if len(edits) == before and (value := next((v for n, v in now.items() if n in was and was[n] != v), None)) is not None:
                edits.append(Edit(self.script.name, st.lineno, self.script.src(st), value))     # through another name
            if len(edits) - before > 1:     # a function of the script: its own lines say more than the call
                edits.pop()
        else:
            del edits[before:]

    def _last(self, env: dict) -> dict[str, float]:
        """The gripper value in each array that the robot may get."""
        return {n: float(v.ravel()[-1]) for n in _names(self.step.args[0]) | self.sources
                if isinstance(v := env.get(n), np.ndarray) and v.size}

    def _gives_away(self, node: ast.AST | None, live: set[str]) -> bool:
        """Does NODE hand an array in LIVE to a call that could change it?"""
        for c in _calls(node) if node is not None else ():
            args = [*c.args, *(k.value for k in c.keywords)]
            owner = c.func.value if isinstance(c.func, ast.Attribute) else None
            if isinstance(owner, ast.Name) and owner.id in _LIBRARIES or isinstance(owner, ast.Attribute) and _names(owner) <= _LIBRARIES:
                if any(k.arg == "out" and _shares(k.value, live) for k in c.keywords) or (
                        _name(c) in _IN_PLACE and any(_shares(a, live) for a in args)):
                    return True
            elif owner is not None and _shares(owner, live):
                if _name(c) in _METHODS_IN_PLACE or _name(c).endswith("_"):
                    return True
            elif not self._only_looks(c) and _name(c) not in _SAME | _KEEPS and any(_shares(a, live) for a in args):
                return True
        return False

    def _changes(self, st: ast.stmt, live: set[str]) -> bool:
        """Could ST change one of the arrays in LIVE, or make a new one from it?"""
        for n in ast.walk(st):
            if isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                if _names(n.value) & live or any(_names(_base(t)) & live for t in _targets(n)):
                    return True
            elif isinstance(n, ast.Expr) and isinstance(n.value, ast.Call) and not self._only_looks(n.value):
                c = n.value
                own = _base(c.func)
                if any(_shares(a, live) for a in [*c.args, *(k.value for k in c.keywords)]) or (
                        isinstance(c.func, ast.Attribute) and isinstance(own, ast.Name) and own.id in live):
                    return True
        return False

    def _only_looks(self, call: ast.Call) -> bool:
        owner = call.func.value if isinstance(call.func, ast.Attribute) else None
        if any(k.arg == "out" for k in call.keywords) or isinstance(owner, ast.Name) and owner.id in _LIBRARIES - {"json"}:
            return False
        return _name(call) in _LOOKS and not any(_name(call) in m.funcs for m in (self.script, *self.helpers))
