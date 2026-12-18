"""Shallow-clone pinned upstream stack checkouts for `lampic setup-check --stock NAME`."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

# Pinned upstream commits: name -> (github_slug, clone_url, commit, stack)
STOCK_REPOS: dict[str, tuple[str, str, str, str]] = {
    "openvla": (
        "openvla/openvla",
        "https://github.com/openvla/openvla.git",
        "c8f03f48af692657d3060c19588038c7220e9af9",
        "openvla",
    ),
    "openvla-oft": (
        "moojink/openvla-oft",
        "https://github.com/moojink/openvla-oft.git",
        "e4287e94541f459edc4feabc4e181f537cd569a8",
        "openvla",
    ),
    "openvla-mini": (
        "Stanford-ILIAD/openvla-mini",
        "https://github.com/Stanford-ILIAD/openvla-mini.git",
        "0822b36227b5a771be4eb2680e34c559734c8fdc",
        "openvla",
    ),
    "openpi": (
        "Physical-Intelligence/openpi",
        "https://github.com/Physical-Intelligence/openpi.git",
        "215abfb217dbac7d5f1273282331b9b1866c0479",
        "openpi",
    ),
    "isaac-groot": (
        "NVIDIA/Isaac-GR00T",
        "https://github.com/NVIDIA/Isaac-GR00T.git",
        "83485ee431d67abd90f3d7032e917df368bef05f",
        "groot",
    ),
}


def _git(cmd: list[str], cwd: Path) -> str:
    res = subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True)
    return res.stdout.strip()


def ensure_stock_repo(name: str, cache_dir: str | None = None) -> tuple[str, str, str, str]:
    """Ensure pinned stock checkout NAME exists in cache; return (path, repo_slug, short_commit, stack)."""
    if name not in STOCK_REPOS:
        raise ValueError(f"unknown --stock {name!r}; expected one of: {', '.join(STOCK_REPOS)}")
    slug, url, commit, stack = STOCK_REPOS[name]
    short = commit[:7]
    base = Path(cache_dir) if cache_dir else Path(os.path.expanduser("~/.cache/lampic"))
    dest = base / "stock" / name
    if dest.exists():
        try:
            head = _git(["git", "rev-parse", "HEAD"], cwd=dest)
            if head.startswith(short) or commit.startswith(head):
                return str(dest), slug, short, stack
        except (subprocess.CalledProcessError, OSError):
            pass
        shutil.rmtree(dest)

    dest.mkdir(parents=True, exist_ok=True)
    try:
        _git(["git", "init"], cwd=dest)
        _git(["git", "remote", "add", "origin", url], cwd=dest)
        _git(["git", "fetch", "--depth", "1", "origin", commit], cwd=dest)
        _git(["git", "checkout", "--detach", "FETCH_HEAD"], cwd=dest)
    except subprocess.CalledProcessError as ex:
        shutil.rmtree(dest, ignore_errors=True)
        detail = (ex.stderr or ex.stdout or str(ex)).strip()
        raise RuntimeError(f"could not fetch stock {slug}@{short}: {detail}") from ex
    return str(dest), slug, short, stack
