"""An OK needs two readings of the code. The one in this folder follows more of it than the one of lampic 0.7.7 (before/)
did, and each construct it follows is a new way to be wrong. A wrong OK costs a training run, a "cannot tell" costs a look."""
from __future__ import annotations

import functools
import importlib
from collections.abc import Callable

from .result import SetupResult


def ok_needs_both(check: Callable[..., SetupResult]) -> Callable[..., SetupResult]:
    """CHECK, whose OK stands only when the function of the same name in before/ says OK too. Other answers stay."""
    @functools.wraps(check)
    def both(*args, ask=None, **options) -> SetupResult:
        ask = functools.cache(ask) if ask else None         # one question for both
        r = check(*args, ask=ask, **options)
        if r.status != "ok":
            return r
        older = importlib.import_module(f"{__package__}.before.{check.__module__.rpartition('.')[2]}")
        try:
            second = getattr(older, check.__name__)(*args, ask=ask, **options)
        except Exception as ex:  # noqa: BLE001  the older reading stops with an error on some code
            second = SetupResult("unknown").cannot_tell(f"it stops with {type(ex).__name__}")
        if second.status == "ok":
            return r
        says = second.lines[-1].removeprefix("verdict").strip()
        r.lines.pop()       # the OK
        r.lines.append(f"2nd look   lampic reads your code in a second, simpler way before it says OK. That one says: {says}")
        r.data["second_look"] = says
        return r.cannot_tell("lampic's first look finds the gripper right, its second look doesn't (see 2nd look). "
                             "Try one rollout, or print the gripper value that the robot gets")
    return both
