"""Work out what `lampic setup-check DATASET` should check when run inside a training checkout.

Everything found here is printed as "detected" so nothing is guessed silently; the flags
(--repo, --key, --env, --closes-at) override each step."""
from __future__ import annotations

import os
import re

from .openvla import DATA_UTILS, EVAL_SCRIPTS, TRANSFORMS

_FILLER = {"no", "noops"}
# words too common in dataset names to point at a key on their own
_GENERIC = _FILLER | {"dataset", "data", "converted", "externally", "to", "rlds", "lerobot", "v1", "v2", "v3",
                      "robot", "the", "of", "and", "1", "0"}


def find_repo(start: str, levels: int = 6) -> str | None:
    """The OpenVLA-layout checkout that contains START (or START itself)."""
    d = os.path.abspath(start)
    for _ in range(levels):
        if all(os.path.isfile(os.path.join(d, rel)) for rel in (TRANSFORMS, DATA_UTILS)):
            return d
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    return None


def _tokens(s: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", s.lower()) if t}


def match_keys(source: str, keys: list[str]) -> tuple[str | None, list[str]]:
    """(the one key this dataset name points to, or None; the candidates to offer otherwise).

    1. a key written out in the name (IPEC-COMMUNITY/libero_10_no_noops_1.0.0_lerobot)
    2. a key whose words are all in the name, ignoring "no"/"noops" (lerobot/LIBERO_10-Cosmos3)
    Several equally good matches are never picked between."""
    flat = re.sub(r"[^a-z0-9]+", "_", source.lower())
    written = [k for k in keys if re.search(rf"(^|_){re.escape(k.lower())}(_|$)", flat)]
    if written:
        best = max(len(k) for k in written)
        top = [k for k in written if len(k) == best]
        return (top[0], []) if len(top) == 1 else (None, sorted(top))
    have = _tokens(source)
    strong = [k for k in keys if (_tokens(k) - _FILLER) and (_tokens(k) - _FILLER) <= have]
    if strong:
        best = max(len(_tokens(k) - _FILLER) for k in strong)
        top = [k for k in strong if len(_tokens(k) - _FILLER) == best]
        if len(top) == 1 and best >= 2:
            return top[0], []
        return None, sorted(top)
    shared = sorted(k for k in keys if (_tokens(k) - _GENERIC) & (have - _GENERIC))
    suites = have & {"10", "goal", "object", "spatial"}
    if len(suites) == 1:
        suite = next(iter(suites))
        shared.sort(key=lambda k: (0 if suite in _tokens(k) else 1, k))
    return None, shared


def detect_env(repo: str, key: str) -> str | None:
    """The eval env whose script is in the checkout and fits the dataset key (LIBERO only for now)."""
    for env, rel in EVAL_SCRIPTS.items():
        if env == "libero" and key.lower().startswith("libero") and os.path.isfile(os.path.join(repo, rel)):
            return env
    return None
