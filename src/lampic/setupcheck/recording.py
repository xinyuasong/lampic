"""The gripper of a recording as every setup-check needs it: its column, its range and which way it closes."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np

from ..checks import gripper as G
from ..context import build_context
from ..schema import ERROR, Dataset, Episode
from .result import SetupResult, fmt

MIN_FRAMES = 20     # an episode with no more frames than this shows no grasp


class NotTold(Exception):
    """The recording doesn't say what the check needs. Holds the reason, for `CANNOT TELL: ...`."""


@dataclass
class Gripper:
    episodes: list[Episode]     # the ones long enough, without the frames that hold no number
    column: int                 # in the action
    name: str
    lo: float
    hi: float
    closing: int = 0            # +1: a bigger command closes, -1: a smaller one, 0: not known
    measured: int = 0           # the same, read from the grasps
    why: str = ""               # why the grasps don't show it
    votes: list[G.Vote] = field(default_factory=list)
    found: bool = True          # False: no joint is named or moves like a gripper, COLUMN is where one should be
    elsewhere: str = ""         # set when the recording's own grippers are in other columns than the one asked for

    @property
    def mid(self) -> float:
        return (self.lo + self.hi) / 2

    @property
    def close(self) -> float:
        return self.hi if self.closing > 0 else self.lo

    @property
    def open(self) -> float:
        return self.lo if self.closing > 0 else self.hi

    def closed(self, command: np.ndarray) -> np.ndarray:
        """Per frame: is the demonstrator closing the gripper?"""
        return command > self.mid if self.closing > 0 else command < self.mid

    def settle(self, closes_at: float | None, ask: Callable[[str, float, float], float | None] | None) -> float | None:
        """Decide which way it closes: what the person said (CLOSES_AT, or the answer to ASK when the grasps don't
        show it), else the grasps. Returns the value they gave."""
        if closes_at is None and self.elsewhere:
            raise NotTold(self.elsewhere)
        if closes_at is None and not self.measured and ask is not None and self.hi > self.lo:
            closes_at = ask(self.name, self.lo, self.hi)
        self.closing = self.measured if closes_at is None else 1 if closes_at >= self.mid else -1
        return closes_at

    def per_state(self, values: list[np.ndarray], what: str) -> tuple[float, float]:
        """The typical value while closing and while open of VALUES, one array per episode, each episode counting
        the same."""
        closed = [self.closed(e.action[:, self.column]) for e in self.episodes]
        out = []
        for state, want in (("closes", True), ("opens", False)):
            per_ep = [float(np.median(v[c == want])) for v, c in zip(values, closed, strict=True) if (c == want).any()]
            if not per_ep:
                raise NotTold(f"the gripper '{self.name}' never {state} in this recording, so {what} can't be compared")
            out.append(float(np.median(per_ep)))
        return out[0], out[1]


def read_gripper(ds: Dataset, r: SetupResult, column: Callable[[int], int], explicit: list[str] | None = None,
                 need_state: bool = False, others: Callable[[dict[int, dict]], dict | None] | None = None) -> Gripper:
    """The gripper of DS. COLUMN(number of action columns) says where the training code looks for it; when no gripper
    joint commands that column, OTHERS may pick another one from {action column: joint}. What was left out of the
    check goes into R.warnings. Raises NotTold when there is nothing to judge."""
    unread = [f.message for f in ds.load_findings if f.severity == ERROR]
    if unread:
        more = f" (and {len(unread) - 1} more like it)" if len(unread) > 1 else ""
        r.warnings.append(f"part of the recording could not be read and is not in this check: {unread[0]}{more}")
    have = [e for e in ds.episodes if e.action is not None and (e.state is not None or not need_state)]
    if not have:
        raise NotTold("no episode has " + ("both a state and an action" if need_state else "an action"))
    long = [e for e in have if e.length > MIN_FRAMES]
    if not long:
        raise NotTold(f"no episode has more than {MIN_FRAMES} frames")
    width = long[0].action.shape[1]
    eps, left_out, total = [], 0, 0
    for e in long:
        if e.action.shape[1] != width:
            continue
        ok = np.isfinite(e.action).all(axis=1)
        if need_state:
            ok &= np.isfinite(e.state).all(axis=1)
        total += len(ok)
        left_out += int((~ok).sum())
        if ok.sum() > MIN_FRAMES:
            eps.append(e if ok.all() else replace(
                e, t=e.t[ok], signals={k: v[ok] for k, v in e.signals.items()},
                frame_index=None if e.frame_index is None else e.frame_index[ok],
                task_row=None if e.task_row is None else e.task_row[ok]))
    if left_out:
        r.warnings.append(f"{left_out:,} of {total:,} frames have a missing or infinite number and are not in this "
                          f"check; `lampic audit` says where")
    if not eps:
        raise NotTold(f"no episode has more than {MIN_FRAMES} frames with a number in every column")

    names = {key: eps[0].names.get(key) or [] for key in ("action", "observation.state")}
    if explicit:
        known = {n for ns in names.values() for n in ns} | {str(i) for i in range(width)}
        absent = [n for n in explicit if n not in known]
        if absent:
            raise NotTold(f"--gripper {' '.join(absent)} is not in this recording (its action columns: "
                          f"{', '.join(names['action']) or width})")
    by_column = {g["action_joint"]: g for g in reversed(G.infer(ds, build_context(ds), explicit).values())
                 if g["action_joint"] is not None}
    col = column(width)
    g = by_column.get(col) or (others(by_column) if others else None)
    if g is None:
        command = np.concatenate([e.action[:, col] for e in eps])
        name = names["action"][col]
        named = bool(explicit) or any(G.is_gripper(n) for ns in names.values() for n in ns)
        elsewhere = "" if not by_column else (
            f"the training code takes action column {col} ('{name}') as the gripper, but in this recording the gripper is "
            + ", ".join(f"'{x['action_name']}' (column {c})" for c, x in sorted(by_column.items())))
        return Gripper(eps, col, name, float(command.min()), float(command.max()), why="no gripper joint found",
                       found=named or width >= 7, elsewhere=elsewhere)
    why = "" if g["closing"] else f"not enough clear grasps ({g['up']} vs {g['down']} votes)"
    return Gripper(eps, g["action_joint"], g["action_name"], g["lo"], g["hi"], measured=int(g["closing"]), why=why,
                   votes=[v for v in g["votes"] if v.agree >= 0.7])


def closes_line(g: Gripper, how: str) -> str:
    return (f"recording  the gripper command '{g.name}' (dim {g.column}) closes at {fmt(g.close)} and opens at "
            f"{fmt(g.open)} ({how})")


def how_known(g: Gripper, closes_at: float | None) -> str:
    if closes_at is None:
        return f"read from {len(g.votes)} grasps where the fingers stop on the object"
    said = f"you said it closes at {fmt(closes_at)}; "
    if not g.measured:
        return said + f"the grasps here don't show it, {g.why}"
    return said + ("the grasps agree" if g.measured == g.closing else "the grasps say the opposite, check that")
