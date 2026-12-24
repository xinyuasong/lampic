"""The small JSON file that says what one run used."""
from __future__ import annotations

import difflib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_TEXT, _NUMBER, _TABLE = (str,), (int, float), (dict,)
_KINDS = {_TEXT: "text", _NUMBER: "a number", _TABLE: "a table of names, like {\"a\": \"b\"}",
          (int, list): "a number or a list", (str, list): "text or a list of texts"}
_KEYS: dict[str, dict[str, tuple[type, ...]]] = {
    "lerobot": {"name": _TEXT, "policy": _TEXT, "policy_revision": _TEXT, "dataset": _TEXT, "revision": _TEXT,
                "rename_map": _TABLE, "eval_prompt": _TEXT, "eval_dataset": _TEXT, "videos": _TABLE, "gpus": _NUMBER,
                "eval_harness": _TEXT, "eval_image_size": (int, list), "eval_n_action_steps": _NUMBER},
    "openvla": {"name": _TEXT, "repo": _TEXT, "key": _TEXT, "env": _TEXT, "dataset": _TEXT, "revision": _TEXT,
                "gripper": (str, list), "closes_at": _NUMBER},
}
_NEEDED = {"lerobot": ("policy",), "openvla": ("repo", "key", "dataset")}


@dataclass
class RunFile:
    path: str
    stack: str
    stated: dict[str, Any]                          # what the file says; a null counts as not said
    notes: list[str] = field(default_factory=list)

    def get(self, key: str, default: Any = None) -> Any:
        return self.stated.get(key, default)

    def here(self, value: str) -> str:
        """VALUE as a path: from the current folder, or else from the run file's own. A name on the Hub stays as it is."""
        beside = Path(self.path).resolve().parent / value
        return value if os.path.exists(value) or not beside.exists() else str(beside)

    def path_of(self, key: str) -> str | None:
        return self.here(self.stated[key]) if self.stated.get(key) else None

    def identity(self, key: str) -> str | None:
        """What tells two of them apart: the real folder, or the name on the Hub."""
        at = self.path_of(key)
        return os.path.realpath(at) if at and os.path.exists(at) else at


def read_run_file(path: str) -> RunFile:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"run file not found: {path}")
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (json.JSONDecodeError, UnicodeDecodeError) as ex:
        raise ValueError(f"invalid JSON in {path}: {ex}") from None
    if not isinstance(doc, dict):
        raise ValueError(f"run file {path} must contain a JSON object")
    stack = doc.pop("stack", None)
    if stack not in _KEYS:
        raise ValueError(f"run file {path}: 'stack' must be 'lerobot' or 'openvla' (got {stack!r})")
    keys, notes = _KEYS[stack], []
    stated = {k: v for k, v in doc.items() if v is not None}
    for k, v in stated.items():
        if k not in keys:
            near = difflib.get_close_matches(k, keys, n=1)
            notes.append(f"{os.path.basename(path)}: diff-runs doesn't know the key {k!r}, so it was not compared"
                         + (f" (did you mean {near[0]!r}?)" if near else ""))
        elif not isinstance(v, keys[k]) or isinstance(v, bool):
            raise ValueError(f"run file {path}: {k!r} must be {_KINDS[keys[k]]} (got {json.dumps(v)})")
        elif keys[k] is _TABLE and not all(isinstance(x, str) for x in v.values()):
            raise ValueError(f"run file {path}: {k!r} must be {_KINDS[_TABLE]} (got {json.dumps(v)})")
    if missing := [k for k in _NEEDED[stack] if not stated.get(k)]:
        raise ValueError(f"run file {path} must say {' and '.join(repr(k) for k in missing)}")
    return RunFile(path, stack, stated, notes)
