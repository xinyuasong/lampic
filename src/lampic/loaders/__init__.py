"""Format detection and loading."""

from __future__ import annotations

import hashlib
import os
import re

from .._paths import repo_name, repo_revision
from ..schema import Dataset
from .hdf5_loader import is_hdf5, load_hdf5
from .lerobot import is_lerobot, load_lerobot
from .mcap_loader import is_mcap, load_mcap
from .rlds_loader import is_rlds, load_rlds
from .webdataset_loader import is_webdataset, load_webdataset
from .zarr_loader import is_zarr, load_zarr

HF_ID = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")
HF_SUB = re.compile(r"^([A-Za-z0-9][\w.-]*/[\w.-]+)/([\w./-]+)$")


DEFAULT_CACHE = os.path.expanduser("~/.cache/lampic")


def resolve(source: str, cache_dir: str | None = None, revision: str | None = None,
            episodes: list[int] | None = None, max_episodes: int | None = None, video: bool = True,
            hint: str | None = None) -> str:
    """Return a local path for SOURCE, downloading a Hugging Face dataset id if needed.

    With EPISODES or MAX_EPISODES, only the metadata and the data/video files those episodes
    live in are downloaded, not the whole repository."""
    if os.path.exists(source) or (source.startswith(("http://", "https://")) and source.lower().endswith(".zip")):
        return source
    revision = repo_revision(revision)
    if source.startswith("gs://"):
        from .partial import gcs_download

        local = os.path.join(cache_dir or DEFAULT_CACHE, source[len("gs://"):].strip("/").replace("/", "__"))
        return gcs_download(source, local, episodes, max_episodes)
    if source.startswith("hf://"):
        source = source[len("hf://"):]
    if source.startswith("datasets/"):
        source = source[len("datasets/"):]
    m = HF_SUB.match(source)
    if m and not HF_ID.match(source):
        # ORG/NAME/SUBFOLDER: a LeRobot dataset kept in a subfolder of a bigger repo
        from .partial import partial_download

        repo, sub = m.group(1), m.group(2).strip("/")
        _say(f"Hugging Face: looking up {repo}/{sub} (listing files; big repos take up to a minute)...")
        rev_tag = (revision or "main").replace("/", "_")
        local = os.path.join(cache_dir or DEFAULT_CACHE, f"{repo.replace('/', '__')}@{rev_tag}")
        wds = _webdataset_from_hub(repo, local, revision, episodes, max_episodes, video, sub)
        if wds:
            return wds
        return partial_download(repo, local, revision, episodes, max_episodes, video, sub, hint)
    if HF_ID.match(source):
        from huggingface_hub import snapshot_download

        _say(f"Hugging Face: looking up {source} (listing files; big repos take up to a minute)...")

        rev_tag = (revision or "main").replace("/", "_")
        local = os.path.join(cache_dir or DEFAULT_CACHE, f"{source.replace('/', '__')}@{rev_tag}")
        wds = _webdataset_from_hub(source, local, revision, episodes, max_episodes, video)
        if wds:
            return wds
        if episodes is None and max_episodes is None:
            # --no-video: never pull the videos (they are most of the bytes, often 100s of GB)
            skip = None if video else ["videos/**", "**/*.mp4", "**/*.mkv", "**/*.avi"]
            return snapshot_download(source, repo_type="dataset", local_dir=local, revision=revision,
                                     ignore_patterns=skip)
        from .partial import partial_download

        return partial_download(source, local, revision, episodes, max_episodes, video, hint=hint)
    raise FileNotFoundError(f"{source!r} is not a local path or a Hugging Face dataset id")


def _webdataset_from_hub(repo: str, local: str, revision, episodes, max_episodes, video: bool,
                         sub: str = "") -> str | None:
    """Fetch the wanted samples when the repo (or its folder SUB) is a WebDataset: .tar shards and none
    of the files that mark another format. One request says so for every other kind of dataset."""
    from huggingface_hub import HfApi

    from .webdataset_loader import fetch_samples, hf_reader, hf_shards

    try:
        names = [s.rfilename for s in HfApi().dataset_info(repo, revision=revision).siblings or []]
    except Exception:  # noqa: BLE001  the normal path reports a missing or gated repo in plain words
        return None
    for n in names:            # everything of this repo gets downloaded from here on
        repo_name(n)
    names = [n for n in names if not sub or n == sub or n.startswith(sub + "/")]
    other = (".hdf5", ".h5", ".mcap", ".zarray", "meta/info.json")
    if not any(n.lower().endswith(".tar") for n in names) or any(n.endswith(other) or ".tfrecord" in n for n in names):
        return None
    want = "all" if episodes is None and max_episodes is None else f"{max_episodes or ''}_{episodes or ''}"
    tag = hashlib.sha1(f"{sub}|{want}|{video}".encode()).hexdigest()[:8]
    return fetch_samples(hf_shards(repo, revision, sub), f"{local}-{tag}", hf_reader(repo, revision),
                         episodes, max_episodes, video)


def _say(msg: str) -> None:
    """Status line on a terminal only, so a silent pause never looks like a hang (scripts see nothing)."""
    import sys

    if sys.stderr.isatty():
        print(msg, file=sys.stderr, flush=True)


def load(path: str, episodes=None, max_episodes=None, **opts) -> Dataset:
    if os.path.isdir(path) and any(n.endswith(".lance") for n in os.listdir(path)) \
            and not os.path.isdir(os.path.join(path, "data")):
        from .partial import LANCE_MSG

        raise ValueError(LANCE_MSG.format(name=path))
    if is_lerobot(path):
        return load_lerobot(path, episodes=episodes, max_episodes=max_episodes, video=opts.get("video", True))
    if is_rlds(path):
        return load_rlds(path, episodes=episodes, max_episodes=max_episodes, fps=opts.get("fps"),
                         video=opts.get("video", True))
    if is_zarr(path):
        return load_zarr(path, episodes=episodes, max_episodes=max_episodes, fps=opts.get("fps"))
    if is_mcap(path):
        mcap_opts = {k: v for k, v in opts.items() if k in ("state_topic", "action_topic", "time_source") and v is not None}
        return load_mcap(path, episodes=episodes, max_episodes=max_episodes,
                         video=opts.get("video", True), **mcap_opts)
    if is_hdf5(path):
        return load_hdf5(path, episodes=episodes, max_episodes=max_episodes, fps=opts.get("fps"))
    if is_webdataset(path):
        return load_webdataset(path, episodes=episodes, max_episodes=max_episodes, video=opts.get("video", True))
    raise ValueError(f"{path}: not a LeRobot dataset (meta/info.json), and no .mcap, .hdf5/.h5, RLDS .tfrecord, "
                     f"Zarr replay buffer or WebDataset .tar shards found")
