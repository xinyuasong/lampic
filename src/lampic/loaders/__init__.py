"""Format detection and loading."""

from __future__ import annotations

import os
import re

from ..schema import Dataset
from .hdf5_loader import is_hdf5, load_hdf5
from .lerobot import is_lerobot, load_lerobot
from .mcap_loader import is_mcap, load_mcap

HF_ID = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")


def resolve(source: str, cache_dir: str | None = None, revision: str | None = None) -> str:
    """Return a local path for SOURCE, downloading a Hugging Face dataset id if needed."""
    if os.path.exists(source):
        return source
    if source.startswith("hf://"):
        source = source[len("hf://"):]
    if source.startswith("datasets/"):
        source = source[len("datasets/"):]
    if HF_ID.match(source):
        from huggingface_hub import snapshot_download

        local = os.path.join(cache_dir or os.path.expanduser("~/.cache/episode-gate"), source.replace("/", "__"))
        return snapshot_download(source, repo_type="dataset", local_dir=local, revision=revision)
    raise FileNotFoundError(f"{source!r} is not a local path or a Hugging Face dataset id")


def load(path: str, episodes=None, max_episodes=None, **opts) -> Dataset:
    if is_lerobot(path):
        return load_lerobot(path, episodes=episodes, max_episodes=max_episodes)
    if is_mcap(path):
        mcap_opts = {k: v for k, v in opts.items() if k in ("state_topic", "action_topic", "time_source") and v is not None}
        return load_mcap(path, episodes=episodes, max_episodes=max_episodes, **mcap_opts)
    if is_hdf5(path):
        return load_hdf5(path, episodes=episodes, max_episodes=max_episodes, fps=opts.get("fps"))
    raise ValueError(f"{path}: not a LeRobot dataset (meta/info.json), and no .mcap or .hdf5/.h5 files found")
