"""Shallow-clone pinned upstream stack checkouts for `lampic setup-check --stock NAME`."""
from __future__ import annotations

import os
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


def _git(cwd: Path, *args: str) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")} | {"GIT_TERMINAL_PROMPT": "0"}
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", env=env).stdout.strip()


def ensure_stock_repo(name: str, cache_dir: str | None = None) -> tuple[str, str, str, str]:
    """The pinned checkout NAME, exactly as published: (path, repo_slug, short_commit, stack). Fetched on first use and
    kept in the cache folder. A folder there with anything else in it is reported, never deleted or overwritten."""
    if name not in STOCK_REPOS:
        raise ValueError(f"unknown --stock {name!r}; expected one of: {', '.join(STOCK_REPOS)}")
    slug, url, commit, stack = STOCK_REPOS[name]
    short = commit[:7]
    dest = (Path(cache_dir) if cache_dir else Path.home() / ".cache" / "lampic") / "stock" / name
    dest.mkdir(parents=True, exist_ok=True)
    try:
        if not (dest / ".git").exists():
            if inside := sorted(p.name for p in dest.iterdir()):
                raise RuntimeError(f"{dest} is not a checkout lampic made (it holds {', '.join(inside[:3])}). Move it away, "
                                   f"or pass --repo to check that folder")
            _git(dest, "init", "-q")
        if changed := _git(dest, "status", "--porcelain", "--untracked-files=all"):
            first = changed.splitlines()[0].split(maxsplit=1)[-1]
            raise RuntimeError(f"the copy of {slug} in {dest} was changed ({first}), so it is not the published code. Pass "
                               f"--repo {dest} to check it as it is, or delete that folder to fetch it again")
        try:
            head = _git(dest, "rev-parse", "--verify", "-q", "HEAD")
        except subprocess.CalledProcessError:       # new, or a first fetch that was interrupted
            head = ""
        if head != commit:
            _git(dest, "fetch", "-q", "--depth", "1", url, commit)
            _git(dest, "checkout", "-q", "--detach", commit)
    except FileNotFoundError as ex:
        raise RuntimeError("--stock needs git, which was not found on this computer") from ex
    except subprocess.CalledProcessError as ex:
        detail = (ex.stderr or ex.stdout or str(ex)).strip()
        raise RuntimeError(f"could not fetch stock {slug}@{short}: {detail}") from ex
    return str(dest), slug, short, stack
