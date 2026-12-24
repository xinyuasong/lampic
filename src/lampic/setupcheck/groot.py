"""GR00T setup-check adapter: modality.json gripper slice + LIBERO eval wrapper deploy replay.

Never imports torch or gr00t. Training-side transforms are explicitly reported as
"train side not checked".
"""
from __future__ import annotations

import ast
import json
import os

import numpy as np

from ..schema import Dataset
from .evalpath import EvalPath
from .pyreplay import Module, Step, Unsupported, find_up, relative
from .recording import NotTold, closes_line, how_known, read_gripper
from .result import SetupResult
from .result import fmt as _fmt

LIBERO_ENV_REL = "gr00t/eval/sim/LIBERO/libero_env.py"
EMBODIMENT_REL = "gr00t/configs/data/embodiment_configs.py"
LIBERO_MODALITY_REL = "examples/LIBERO/modality.json"


def find_groot_repo(start: str) -> str | None:
    """Return the Isaac-GR00T checkout containing START (or START itself), or None."""
    return find_up(start, lambda d: any(os.path.isfile(os.path.join(d, rel)) for rel in (LIBERO_ENV_REL, EMBODIMENT_REL)))


class GR00T:
    def __init__(self, repo: str):
        self.repo = os.path.abspath(repo)
        self.libero_env_path = os.path.join(self.repo, LIBERO_ENV_REL)
        if not os.path.isfile(self.libero_env_path):
            raise FileNotFoundError(f"not a GR00T checkout (missing {LIBERO_ENV_REL}): {self.repo}")
        self.env_mod = Module.parse(self.libero_env_path, self.repo)

    def rel(self, path: str) -> str:
        return relative(path, self.repo)

    def gripper_slice(self, dataset_root: str) -> tuple[int, int, str] | None:
        """(first, last + 1, where it says so): the action columns of the gripper, from the dataset's
        meta/modality.json or, without one, the checkout's examples/LIBERO/modality.json."""
        for path, shown in ((os.path.join(dataset_root, "meta", "modality.json"), None),
                            (os.path.join(self.repo, LIBERO_MODALITY_REL), LIBERO_MODALITY_REL)):
            if not os.path.isfile(path):
                continue
            try:
                with open(path, encoding="utf-8-sig") as f:
                    spec = json.load(f)["action"]["gripper"]
                start = int(spec["start"])
                return start, int(spec.get("end", start + 1)), shown or path
            except KeyError:
                return None
            except (ValueError, TypeError, AttributeError) as ex:
                raise Unsupported(f"this file: {ex}", shown or path, 1) from None
        return None

    def _elsewhere(self, way: EvalPath, parts: dict[str, int]) -> list[str]:
        """The PARTS that only code beside the WAY of the action reads. A function that a line on the way names is on it."""
        on, seen = [*way.body, way.step], set()
        for node in on:
            for n in ast.walk(node):
                if isinstance(n, ast.Name) and n.id in self.env_mod.funcs and n.id not in seen:
                    seen.add(n.id)
                    on.append(self.env_mod.funcs[n.id])
        there = {n.value for node in on for n in ast.walk(node) if isinstance(n, ast.Constant)}
        return [p for p in parts if p not in there]

    def _part_sizes(self, way: EvalPath) -> dict[str, int]:
        """How many numbers each part has that the script takes out of the action of the model, action["xyz"] for one. The
        checkout's modality.json says it. If not, the parts of the arm share LIBERO's six numbers."""
        rel = self.rel(self.libero_env_path)
        parts = {n.slice.value: n.lineno for n in ast.walk(self.env_mod.tree) if isinstance(n, ast.Subscript)
                 and isinstance(n.slice, ast.Constant) and isinstance(n.slice.value, str)
                 and isinstance(n.value, ast.Name) and n.value.id in way.sources}
        try:
            with open(os.path.join(self.repo, LIBERO_MODALITY_REL), encoding="utf-8-sig") as f:
                spec = json.load(f)["action"]
            said = {k: int(spec[k]["end"]) - int(spec[k]["start"]) for k in spec}
        except (OSError, ValueError, KeyError, TypeError):
            said = {}
        size = {k: said.get(k.removeprefix("action."), 0) for k in parts}
        if parts and min(size.values()) <= 0:
            if other := self._elsewhere(way, parts):
                raise Unsupported(f"an action whose part {other[0]!r} is read in another place, and nothing says how many numbers "
                                  "it has", rel, parts[other[0]])
            arm = [k for k in parts if "gripper" not in k]
            if arm and 6 % len(arm):
                raise Unsupported(f"an action in {len(parts)} parts, and nothing says how many numbers each has", rel,
                                  min(parts.values()))
            size = {k: 6 // len(arm) if k in arm else 1 for k in parts}
        return size

    def replay_libero_deploy(self, close_val: float, open_val: float) -> tuple[float, float, list[Step]]:
        """What LiberoEnv.step(action) does to the gripper before self._env.step() gets it."""
        way = EvalPath(self.env_mod, [], {})
        size = self._part_sizes(way)
        out = []
        for v in (close_val, open_val):
            given = {k: np.full(n, v if "gripper" in k else 0.0) for k, n in size.items()}
            out.append(float(np.ravel(way.run(given)[0])[-1]))
        return out[0], out[1], way.steps


def check_groot(
    ds: Dataset,
    repo: str,
    explicit_gripper: list[str] | None = None,
    closes_at: float | None = None,
    ask=None,
) -> SetupResult:
    """Check GR00T LIBERO deploy-side gripper handling + modality.json slice."""
    r = SetupResult("unknown")
    try:
        return _check(ds, r, GR00T(repo), explicit_gripper, closes_at, ask)
    except (FileNotFoundError, NotTold, Unsupported) as ex:
        return r.cannot_tell(ex)


def _check(ds: Dataset, r: SetupResult, gr: GR00T, explicit: list[str] | None, closes_at: float | None,
           ask) -> SetupResult:
    where = gr.rel(gr.libero_env_path)
    found = gr.gripper_slice(ds.root)
    r.lines.append(f"setup      GR00T LIBERO ({where}), " + (
        f"modality action.gripper=[{found[0]}:{found[1]}] ({found[2]})" if found else "no gripper in a modality.json"))
    example = found is None or found[2] == LIBERO_MODALITY_REL     # the dataset itself doesn't name its gripper
    g = read_gripper(ds, r, lambda width: found[0] if found and found[0] < width else width - 1, explicit,
                     others=(lambda by: by[min(by)] if by else None) if example else None)
    width = g.episodes[0].action.shape[1]
    if found and not example and not 0 <= found[0] < found[1] <= width:
        raise Unsupported(f"meta/modality.json: it says that the gripper is action [{found[0]}:{found[1]}], and this recording "
                          f"has {width} action columns, 0 to {width - 1}", found[2], 1)
    if example and found and g.column != found[0]:
        r.warnings.append(f"the dataset has no meta/modality.json, and the checkout's example reads the gripper from action "
                          f"[{found[0]}:{found[1]}]. This recording has it in column {g.column}, so its modality.json needs "
                          f"[{g.column}:{g.column + 1}]")
    closes_at = g.settle(closes_at, ask)
    if not g.closing:
        r.lines.append(f"recording  cannot tell which way this recording closes the gripper: {g.why}.")
        raise NotTold(f"{g.why}. Pass --closes-at VALUE")
    r.lines.append(closes_line(g, how_known(g, closes_at)))
    r.lines.append("train      not checked (GR00T training transforms require torch)")

    dc, do, steps = gr.replay_libero_deploy(g.close, g.open)
    r.lines.append(f"deploy     {where}: " + ("; ".join(dict.fromkeys(f"line {s.line}: {s.text}" for s in steps)) or "(pass-through)"))
    r.lines.append(f"           -> LIBERO env.step receives {_fmt(dc)} for close, {_fmt(do)} for open "
                   f"(expects +1 close, -1 open)")
    r.data.update({
        "stack": "groot",
        "train_checked": False,
        "close_val": g.close,
        "open_val": g.open,
        "deploy_close": dc,
        "deploy_open": do,
    })
    if dc > 0 > do:
        return r.end("ok", "OK (deploy side): LIBERO receives the gripper the right way round (train side not checked).")
    flips = [s for s in steps if "invert_gripper_action" in s.text]
    loc = f"{where}:{flips[-1].line}" if flips else where
    r.fixes.append(f"check {loc} (deploy sends {_fmt(dc)} for close and {_fmt(do)} for open)")
    return r.end("mismatch", libero_fault(dc, do, f"at deploy ({loc})") + " (train side not checked).")


def libero_fault(close: float, open_: float, where: str) -> str:
    """What is wrong when LIBERO gets CLOSE and OPEN: it opens below 0, closes above 0 and does nothing at 0."""
    got = f"LIBERO receives {_fmt(close)} for close and {_fmt(open_)} for open"
    if abs(close - open_) < 0.05:
        return f"GRIPPER LOST {where}: {got}, so it can't tell them apart"
    if close < 0 < open_:
        return f"GRIPPER FLIPPED {where}: {got}, backwards for LIBERO (-1 open, +1 close)"
    return f"GRIPPER WRONG {where}: {got}, but it opens below 0 and closes above 0"
