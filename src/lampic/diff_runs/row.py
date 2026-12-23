"""One line of the comparison: a setting, what each run has, and whether the two are the same."""
from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

SAME, DIFFERS = "same", "differs"
NOT_COMPARED = "not compared"       # one side is known, or neither
NOT_AVAILABLE = "not available"     # it could not be read
MISSING: Any = type("Missing", (), {"__repr__": lambda self: "not recorded"})()


@dataclass
class Row:
    setting: str
    good: str
    bad: str
    status: str
    source: str
    to_test: str | None = None
    section: str = "core"           # "core", "training_eval" or "other_train_config"
    counts: bool = True             # False: neither run says anything about it, so nothing was missed

    @property
    def compared(self) -> bool:
        return self.status in (SAME, DIFFERS)

    def doc(self) -> dict[str, Any]:
        return {k: v for k, v in vars(self).items() if k != "counts"}


def both_sources(good: str, bad: str) -> str:
    return good if good == bad else f"Good: {good}; Bad: {bad}"


def equal(a: Any, b: Any) -> bool:
    return a == b or (type(a) is type(b) and json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True))   # NaN, NaN


def lookup(doc: dict[str, Any] | None, path: str) -> Any:
    """The value at a.b.c. A part that is null has no parts of its own, so they are null too; MISSING: not recorded."""
    at: Any = doc
    for k in path.split("."):
        if at is None and doc is not None:
            return None
        if not isinstance(at, dict) or k not in at:
            return MISSING
        at = at[k]
    return at


def differing(good: dict[str, Any], bad: dict[str, Any], whole: tuple[str, ...] = (),
              prefix: str = "") -> Iterator[tuple[str, Any, Any]]:
    """(a.b.c, good value, bad value) of everything that differs. The tables in WHOLE are given as one value, cut down
    to the entries that differ."""
    for k in sorted({*good, *bad}, key=str):
        g, b, path = good.get(k, MISSING), bad.get(k, MISSING), f"{prefix}{k}"
        if g is MISSING or b is MISSING:
            yield path, g, b
        elif equal(g, b):
            continue
        elif isinstance(g, dict) and isinstance(b, dict):
            if path in whole:
                same = {x for x in g if x in b and equal(g[x], b[x])}
                g, b = ({x: v for x, v in side.items() if x not in same} for side in (g, b))
                yield path, g, b
            else:
                yield from differing(g, b, whole, path + ".")
        else:
            yield path, g, b


def fmt(v: Any) -> str:
    if v is MISSING:
        return "not recorded"
    if v is None:
        return "none"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, (list, tuple, dict)):
        text = json.dumps(v)
        return text if len(text) <= 300 else text[:300] + " ..."
    return str(v)


def fmt_size(v: Any) -> str:
    return f"{v[0]}x{v[1]}" if isinstance(v, (list, tuple)) and len(v) == 2 else "not set" if v is None else fmt(v)


def listed(items: list[str], most: int = 12, sep: str = ", ") -> str:
    return sep.join(items[:most]) + (f"{sep}and {len(items) - most} more" if len(items) > most else "")
