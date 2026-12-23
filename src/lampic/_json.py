"""JSON that every reader accepts. Python writes NaN and Infinity as bare words, which are not JSON: jq, JavaScript
and most CI tools refuse the whole file."""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np


def _plain(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return _plain(x.tolist())
    if isinstance(x, np.generic):
        x = x.item()
    return None if isinstance(x, float) and not math.isfinite(x) else x


def dumps(doc: Any, indent: int | None = 2) -> str:
    """DOC as text, with null for a number that is not finite."""
    return json.dumps(_plain(doc), indent=indent, allow_nan=False, default=str)


def write(doc: Any, path: str) -> None:
    text = dumps(doc)                       # first, so an error can't leave half a file
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
