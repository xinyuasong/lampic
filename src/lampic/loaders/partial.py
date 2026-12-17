"""Download only the part of a Hugging Face dataset repo that the chosen episodes need.

LeRobot v2.x: one parquet and one mp4 per camera per episode, so the file names come straight
from info.json's path templates. LeRobot v3: episodes are packed into shared files, so the file
names come from meta/episodes (data/chunk_index, data/file_index, videos/<cam>/chunk_index ...).
Folders of .mcap or .hdf5/.h5 files: one file per episode, in the order the loaders sort them.
Files the metadata names but the repo does not have are left out, so the loader reports them as
schema.missing_file instead of the download failing.
"""

from __future__ import annotations

import glob
import json
import os

MCAP_EXT = (".mcap",)
HDF5_EXT = (".hdf5", ".h5")


def _select(ids, episodes, max_episodes):
    ids = sorted(ids)
    if episodes is not None:
        wanted = set(episodes)
        ids = [i for i in ids if i in wanted]
    if max_episodes is not None:
        ids = ids[:max_episodes]
    return ids


def _v2_files(local: str, info: dict, repo_files: set[str], episodes, max_episodes, video=True) -> list[str]:
    data_tpl = info.get("data_path", "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet")
    video_tpl = info.get("video_path") or "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
    chunks_size = int(info.get("chunks_size", 1000))
    video_keys = [k for k, v in (info.get("features") or {}).items() if v.get("dtype") == "video"] if video else []
    ids: list[int] = []
    p = os.path.join(local, "meta", "episodes.jsonl")
    if os.path.isfile(p):
        with open(p) as f:
            ids = [int(json.loads(line)["episode_index"]) for line in f if line.strip()]
    if not ids:
        for fp in repo_files:
            b = os.path.basename(fp)
            if fp.startswith("data/") and b.startswith("episode_") and b.endswith(".parquet"):
                ids.append(int(b.split("_")[1].split(".")[0]))
    out = []
    for i in _select(ids, episodes, max_episodes):
        chunk = i // chunks_size
        out.append(data_tpl.format(episode_chunk=chunk, episode_index=i))
        for k in video_keys:
            out.append(video_tpl.format(episode_chunk=chunk, video_key=k, episode_index=i))
    return out


def _v3_files(local: str, info: dict, episodes, max_episodes, video=True) -> list[str]:
    import pyarrow.parquet as pq

    data_tpl = info.get("data_path", "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet")
    video_tpl = info.get("video_path", "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4")
    video_keys = [k for k, v in (info.get("features") or {}).items() if v.get("dtype") == "video"] if video else []
    rows: dict[int, list[dict]] = {}
    for m in sorted(glob.glob(os.path.join(local, "meta", "episodes", "*", "*.parquet"))):
        schema = pq.read_schema(m)
        cols = [c for c in schema.names if c == "episode_index" or c.endswith("chunk_index") or c.endswith("file_index")]
        for r in pq.read_table(m, columns=cols).to_pylist():
            rows.setdefault(int(r["episode_index"]), []).append(r)
    out: list[str] = []
    for i in _select(list(rows), episodes, max_episodes):
        for r in rows[i]:  # every candidate row, so stale duplicates can still be compared
            if r.get("data/chunk_index") is not None:
                out.append(data_tpl.format(chunk_index=int(r["data/chunk_index"]),
                                           file_index=int(r["data/file_index"])))
            for k in video_keys:
                ck, fk = f"videos/{k}/chunk_index", f"videos/{k}/file_index"
                if r.get(ck) is not None and r.get(fk) is not None:
                    out.append(video_tpl.format(video_key=k, chunk_index=int(r[ck]), file_index=int(r[fk])))
    return out


def _episode_files(repo_files: list[str], episodes, max_episodes) -> list[str]:
    """One file per episode (MCAP or HDF5 folders), in the loaders' own order."""
    from .hdf5_loader import _natkey

    mcap = sorted(f for f in repo_files if f.lower().endswith(MCAP_EXT))
    if mcap:
        files = mcap
    else:
        files = sorted((f for f in repo_files if f.lower().endswith(HDF5_EXT)), key=_natkey)
    idx = _select(range(len(files)), episodes, max_episodes)
    return [files[i] for i in idx]


def _meta_needed(path: str) -> bool:
    """Only the metadata LeRobot itself reads; repos add extras (sampling indexes, reports) we skip."""
    rel = path[len("meta/"):]
    return (rel in ("info.json", "stats.json", "tasks.jsonl", "tasks.parquet", "episodes.jsonl",
                    "episodes_stats.jsonl", "relative_stats.json")
            or rel.startswith("episodes/"))


def partial_download(repo_id: str, local: str, revision, episodes, max_episodes, video: bool = True) -> str:
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    from huggingface_hub.utils import EntryNotFoundError

    api = HfApi()
    try:
        # LeRobot: never list the whole repo (tens of thousands of files on big datasets)
        hf_hub_download(repo_id, "meta/info.json", repo_type="dataset", revision=revision, local_dir=local)
    except EntryNotFoundError:
        repo_files = api.list_repo_files(repo_id, repo_type="dataset", revision=revision)
        need = _episode_files(repo_files, episodes, max_episodes)
        if not need:  # unknown layout: fall back to the whole repo
            return snapshot_download(repo_id, repo_type="dataset", local_dir=local, revision=revision)
        # small sidecar files (metadata.yaml, README, json) help some loaders and cost nothing
        need += [f for f in repo_files if f.lower().endswith((".yaml", ".yml", ".json")) and "/" not in f.strip("/")]
        snapshot_download(repo_id, repo_type="dataset", local_dir=local, revision=revision, allow_patterns=sorted(set(need)))
        return local
    meta = [e.path for e in api.list_repo_tree(repo_id, path_in_repo="meta", recursive=True,
                                               repo_type="dataset", revision=revision)
            if getattr(e, "size", None) is not None and _meta_needed(e.path)]
    snapshot_download(repo_id, repo_type="dataset", local_dir=local, revision=revision, allow_patterns=meta)
    with open(os.path.join(local, "meta", "info.json")) as f:
        info = json.load(f)
    if str(info.get("codebase_version", "")).startswith("v3"):
        need = _v3_files(local, info, episodes, max_episodes, video)
    else:
        data = set()
        if not os.path.isfile(os.path.join(local, "meta", "episodes.jsonl")):
            data = {e.path for e in api.list_repo_tree(repo_id, path_in_repo="data", recursive=True,
                                                       repo_type="dataset", revision=revision)}
        need = _v2_files(local, info, data, episodes, max_episodes, video)
    need = sorted(set(need))
    # keep only files that exist, so a missing one is reported by the loader, not a failed download
    have: set[str] = set()
    for i in range(0, len(need), 200):
        have |= {p.path for p in api.get_paths_info(repo_id, need[i:i + 200], repo_type="dataset", revision=revision)}
    need = [p for p in need if p in have]
    if need:
        snapshot_download(repo_id, repo_type="dataset", local_dir=local, revision=revision, allow_patterns=need)
    return local


def gcs_download(url: str, local: str, episodes, max_episodes) -> str:
    """RLDS datasets on Google Cloud Storage (gs://gresearch/robotics/droid_100/1.0.0): fetch
    features.json and dataset_info.json, then shards in order until the wanted episodes are in."""
    import urllib.parse
    import urllib.request

    from .rlds_loader import SHARD, iter_records

    bucket, _, prefix = url[len("gs://"):].partition("/")
    prefix = prefix.strip("/") + "/"
    api = (f"https://storage.googleapis.com/storage/v1/b/{bucket}/o?prefix="
           f"{urllib.parse.quote(prefix, safe='')}&fields=items(name,size),nextPageToken")
    names, token = [], None
    while True:
        with urllib.request.urlopen(api + (f"&pageToken={token}" if token else ""), timeout=60) as r:
            page = json.load(r)
        names += [it["name"] for it in page.get("items", [])]
        token = page.get("nextPageToken")
        if not token:
            break
    files = [n for n in names if "/" not in n[len(prefix):]]
    shards = sorted((n for n in files if SHARD.search(n)),
                    key=lambda n: ("-train." not in os.path.basename(n), os.path.basename(n)))
    if not shards:
        raise FileNotFoundError(f"no .tfrecord shards under {url}")
    os.makedirs(local, exist_ok=True)

    def fetch(name: str) -> str:
        dst = os.path.join(local, os.path.basename(name))
        if not os.path.isfile(dst):
            src = f"https://storage.googleapis.com/{bucket}/{urllib.parse.quote(name)}"
            urllib.request.urlretrieve(src, dst + ".part")
            os.replace(dst + ".part", dst)
        return dst

    for n in files:
        if os.path.basename(n) in ("features.json", "dataset_info.json"):
            fetch(n)
    need = None
    if max_episodes is not None:
        need = max_episodes
    if episodes is not None:
        need = max(episodes) + 1 if need is None else max(need, max(episodes) + 1)
    have = 0
    for n in shards:
        if need is not None and have >= need:
            break
        have += sum(1 for _ in iter_records(fetch(n)))
    return local
