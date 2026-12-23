"""Download only the part of a Hugging Face dataset repo that the chosen episodes need.

LeRobot v2.x: one parquet and one mp4 per camera per episode, so the file names come straight
from info.json's path templates. LeRobot v3: episodes are packed into shared files, so the file
names come from meta/episodes (data/chunk_index, data/file_index, videos/<cam>/chunk_index ...).
Folders of .mcap or .hdf5/.h5 files: one file per episode, in the order the loaders sort them.
Files the metadata names but the repo does not have are left out, so the loader reports them as
schema.missing_file instead of the download failing.
"""

from __future__ import annotations

import contextlib
import glob
import json
import os

from .._paths import EPISODE_MAP_MARK, fill, repo_name, repo_revision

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
        with open(p, encoding="utf-8") as f:
            ids = [int(json.loads(line)["episode_index"]) for line in f if line.strip()]
    if not ids:
        for fp in repo_files:
            b = os.path.basename(fp)
            if fp.startswith("data/") and b.startswith("episode_") and b.endswith(".parquet"):
                ids.append(int(b.split("_")[1].split(".")[0]))
    out = []
    for i in _select(ids, episodes, max_episodes):
        chunk = i // chunks_size
        out.append(fill(data_tpl, episode_chunk=chunk, episode_index=i))
        for k in video_keys:
            out.append(fill(video_tpl, episode_chunk=chunk, video_key=k, episode_index=i))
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
            if r.get("data/chunk_index") is not None and r.get("data/file_index") is not None:
                out.append(fill(data_tpl, chunk_index=int(r["data/chunk_index"]),
                                           file_index=int(r["data/file_index"])))
            for k in video_keys:
                ck, fk = f"videos/{k}/chunk_index", f"videos/{k}/file_index"
                if r.get(ck) is not None and r.get(fk) is not None:
                    out.append(fill(video_tpl, video_key=k, chunk_index=int(r[ck]), file_index=int(r[fk])))
    return out


def _episode_files_indexed(repo_files: list[str], episodes, max_episodes) -> list[tuple[int, str]]:
    """One file per episode (MCAP or HDF5 folders), in the loaders' own order, preserving original index."""
    from .hdf5_loader import _natkey

    mcap = sorted(f for f in repo_files if f.lower().endswith(MCAP_EXT))
    files = mcap or sorted((f for f in repo_files if f.lower().endswith(HDF5_EXT)), key=_natkey)
    idx = _select(range(len(files)), episodes, max_episodes)
    return [(i, files[i]) for i in idx]


def _episode_files(repo_files: list[str], episodes, max_episodes) -> list[str]:
    return [f for _, f in _episode_files_indexed(repo_files, episodes, max_episodes)]


def _meta_needed(path: str) -> bool:
    """Only the metadata LeRobot itself reads; repos add extras (sampling indexes, reports) we skip."""
    rel = path[len("meta/"):]
    return (rel in ("info.json", "stats.json", "tasks.jsonl", "tasks.parquet", "episodes.jsonl",
                    "episodes_stats.jsonl", "relative_stats.json")
            or rel.startswith("episodes/"))


def _fetch(repo_id: str, paths: list[str], local: str, revision) -> None:
    """Download exact files. snapshot_download(allow_patterns=...) lists the WHOLE repo tree first,
    which takes minutes (and hits rate limits) on repos with 100k+ files, so never use it here."""
    from concurrent.futures import ThreadPoolExecutor

    from huggingface_hub import hf_hub_download

    def one(p):
        return hf_hub_download(repo_id, p, repo_type="dataset", revision=revision, local_dir=local)

    from . import _say

    for name in paths:         # some come from info.json, which anyone can write
        repo_name(name)
    _say(f"Hugging Face: downloading {len(paths)} file{'s' if len(paths) != 1 else ''}...")
    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(one, paths))


def _subfolders_with_info(repo_files: list[str]) -> list[str]:
    return sorted({f[: -len("/meta/info.json")] for f in repo_files if f.endswith("/meta/info.json")})


_BIG_META = 100 << 20
SKIPPED_MARK = ".lampic_skipped.json"
ORPHAN_MARK = ".lampic_data_files.json"
LANCE_MSG = ("{name} stores its episodes in Lance format (.lance tables), which lampic does not read yet. "
             "Convert it to LeRobot parquet + MP4 first, or point lampic at the original LeRobot copy")


def _rlds_dirs(files: list[str]) -> list[str]:
    """Folders that hold a TFDS/RLDS dataset: features.json next to .tfrecord shards."""
    from .rlds_loader import SHARD

    feats = {f.rsplit("/", 1)[0] if "/" in f else "" for f in files if f.rsplit("/", 1)[-1] == "features.json"}
    shards = {f.rsplit("/", 1)[0] if "/" in f else "" for f in files if SHARD.search(f)}
    return sorted(feats & shards)


MAX_SWEEP = 50  # a bare id that expands past this many datasets asks for an explicit path


def audit_sources(source: str, revision: str | None) -> list[str]:
    """Expand only bare Hub ids. Explicit subpaths and local paths keep their meaning."""
    from . import HF_ID, HF_SUB

    repo = source.removeprefix("hf://").removeprefix("datasets/")
    if os.path.exists(source) or not HF_ID.fullmatch(repo):
        return [source]
    from huggingface_hub import HfApi

    # One metadata request. list_repo_files paginates through all shards on large repos.
    from huggingface_hub.errors import OfflineModeIsEnabled

    revision = repo_revision(revision)
    try:
        info = HfApi().dataset_info(repo, revision=revision)
    except OfflineModeIsEnabled:
        return [source]
    files = [entry.rfilename for entry in info.siblings or []]
    roots = set(_subfolders_with_info(files)) | set(_rlds_dirs(files))
    if "meta/info.json" in files:
        roots.add("")
    for path in files:
        if path.lower().endswith(MCAP_EXT + HDF5_EXT):
            roots.add(path.rpartition("/")[0])
        if path.endswith("/meta/episode_ends/.zarray"):
            roots.add(path.removesuffix("/meta/episode_ends/.zarray"))
    if not roots and any(p.endswith(".tar") for p in files):
        raise ValueError(f"{repo} contains tar archives. Extract a dataset and audit its local directory.")
    if not roots or roots == {""}:
        return [source]
    if len(roots) > MAX_SWEEP:
        first = min(r for r in roots if r)
        raise ValueError(f"{repo} holds {len(roots)} datasets, more than {MAX_SWEEP} to download in one run. "
                         f"Audit them one at a time, for example lampic audit hf://{repo}/{first}")
    out = []
    for folder in sorted(roots):
        if not folder:
            out.append(source)
        elif HF_SUB.fullmatch(f"{repo}/{folder}") and not {"", ".", ".."}.intersection(folder.split("/")):
            out.append(f"hf://{repo}/{folder}")
        else:
            raise ValueError(f"unsupported dataset path in {repo}: {folder!r}")
    return out


def hf_rlds_download(repo_id: str, files: list[str], local: str, revision, episodes, max_episodes,
                     hint: str | None = None) -> str:
    """RLDS kept on Hugging Face (openvla/modified_libero_rlds: libero_10_no_noops/1.0.0/*.tfrecord-*):
    pick the one dataset folder (HINT, e.g. setup-check's --key, picks among several), fetch
    features.json + dataset_info.json, then shards in order until the wanted episodes are in."""
    from huggingface_hub import hf_hub_download

    from .rlds_loader import SHARD, iter_records

    dirs = _rlds_dirs(files)
    if len(dirs) > 1 and hint:
        hit = [d for d in dirs if hint in d.split("/")]
        dirs = hit or dirs
    if len(dirs) > 1:
        names = sorted({d.split("/")[0] for d in dirs})
        raise FileNotFoundError(
            f"{repo_id} holds {len(dirs)} RLDS datasets, for example {', '.join(names[:6])}. "
            f"Pass one as {repo_id}/NAME, e.g. {repo_id}/{names[0]}")
    d = dirs[0]
    pre = (lambda n: f"{d}/{n}") if d else (lambda n: n)  # noqa: E731
    shards = sorted((f for f in files if SHARD.search(f) and f.rsplit("/", 1)[0] == d),
                    key=lambda f: ("-train." not in f.rsplit("/", 1)[-1], f.rsplit("/", 1)[-1]))

    def fetch(name: str) -> str:
        return hf_hub_download(repo_id, repo_name(name), repo_type="dataset", revision=revision, local_dir=local)

    for n in ("features.json", "dataset_info.json"):
        if pre(n) in files:
            fetch(pre(n))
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
    return os.path.join(local, d) if d else local


def partial_download(repo_id: str, local: str, revision, episodes, max_episodes, video: bool = True,
                     sub: str = "", hint: str | None = None) -> str:
    """SUB: a LeRobot dataset kept in a subfolder of the repo (ORG/NAME/SUBFOLDER on the command line).
    HINT: picks among several RLDS datasets in one repo (setup-check passes its --key)."""
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError

    sub = repo_name(sub.strip("/")) if sub.strip("/") else ""
    pre = (lambda p: f"{sub}/{p}") if sub else (lambda p: p)  # noqa: E731
    root = os.path.join(local, sub) if sub else local
    api = HfApi()
    try:
        # LeRobot: never list the whole repo (tens of thousands of files on big datasets)
        hf_hub_download(repo_id, pre("meta/info.json"), repo_type="dataset", revision=revision, local_dir=local)
    except LocalEntryNotFoundError:
        raise                  # no network: it says nothing about the files in the repo
    except EntryNotFoundError:
        if sub:
            try:
                under = [e.path for e in api.list_repo_tree(repo_id, path_in_repo=sub, recursive=True,
                                                            repo_type="dataset", revision=revision)
                         if getattr(e, "size", None) is not None]
            except EntryNotFoundError:
                raise FileNotFoundError(f"{repo_id} has no folder {sub!r}") from None
            if _rlds_dirs(under):
                return hf_rlds_download(repo_id, under, local, revision, episodes, max_episodes, hint)
            if pre("meta/episode_ends/.zarray") in under:
                _fetch(repo_id, under, local, revision)
                return root
            direct = [p[len(sub) + 1:] for p in under if p.rpartition("/")[0] == sub]
            indexed = _episode_files_indexed(direct, episodes, max_episodes)
            if indexed:
                _fetch(repo_id, [pre(p) for _, p in indexed], local, revision)
                with open(os.path.join(root, EPISODE_MAP_MARK), "w", encoding="utf-8") as mf:
                    json.dump({p: i for i, p in _episode_files_indexed(direct, None, None)}, mf)
                return root
            raise FileNotFoundError(f"no supported dataset in {repo_id}/{sub}") from None
        repo_files = api.list_repo_files(repo_id, repo_type="dataset", revision=revision)
        if _rlds_dirs(repo_files) and not _episode_files(repo_files, episodes, max_episodes):
            return hf_rlds_download(repo_id, repo_files, local, revision, episodes, max_episodes, hint)
        indexed = _episode_files_indexed(repo_files, episodes, max_episodes)
        need = [f for _, f in indexed]
        if not need:
            subs = _subfolders_with_info(repo_files)
            if len(subs) == 1:
                return partial_download(repo_id, local, revision, episodes, max_episodes, video, subs[0], hint)
            if subs:
                raise FileNotFoundError(
                    f"{repo_id} holds {len(subs)} LeRobot datasets in subfolders, for example "
                    f"{', '.join(subs[:5])}. Pass one as {repo_id}/SUBFOLDER, e.g. {repo_id}/{subs[0]}") from None
            # unknown layout: never pull a whole large repo just to find out
            raise FileNotFoundError(
                f"{repo_id}: no LeRobot meta/info.json, MCAP or HDF5 episodes found among its {len(repo_files)} "
                f"files. Download it yourself and point lampic at the folder") from None
        # small sidecar files (metadata.yaml, README, json) help some loaders and cost nothing
        need += [f for f in repo_files if f.lower().endswith((".yaml", ".yml", ".json")) and "/" not in f.strip("/")]
        _fetch(repo_id, sorted(set(need)), local, revision)
        os.makedirs(local, exist_ok=True)
        with open(os.path.join(local, EPISODE_MAP_MARK), "w", encoding="utf-8") as mf:
            json.dump({f: i for i, f in _episode_files_indexed(repo_files, None, None)}, mf)
        return local
    with open(os.path.join(root, "meta", "info.json"), encoding="utf-8") as f:
        info = json.load(f)
    try:  # one small listing of the top folder: catch formats lampic cannot read before downloading
        top = [e.path.rsplit("/", 1)[-1] for e in api.list_repo_tree(repo_id, path_in_repo=sub or None,
                                                                      repo_type="dataset", revision=revision)]
    except Exception:
        top = []
    if any(t.endswith(".lance") for t in top) and "data" not in top:
        raise ValueError(LANCE_MSG.format(name=f"{repo_id}{'/' + sub if sub else ''}"))
    v3 = str(info.get("codebase_version", "")).startswith("v3")
    # the metadata files have fixed names; only v3's meta/episodes/ folder needs a (small) listing
    fixed = [pre(f"meta/{n}") for n in ("stats.json", "tasks.jsonl", "tasks.parquet", "episodes.jsonl",
                                         "episodes_stats.jsonl")]
    infos = list(api.get_paths_info(repo_id, fixed, repo_type="dataset", revision=revision))
    meta = [p.path for p in infos]
    have_stats = any(p.path.endswith("meta/stats.json") for p in infos)
    for p in infos:
        if p.path.endswith("episodes_stats.jsonl") and (have_stats or (getattr(p, "size", 0) or 0) > _BIG_META):
            # only read when there is no stats.json; on big datasets it can be ~1 GB (DROID: 966 MB)
            meta.remove(p.path)
            if not have_stats:
                os.makedirs(os.path.join(root, "meta"), exist_ok=True)
                with open(os.path.join(root, "meta", SKIPPED_MARK), "w", encoding="utf-8") as f:
                    json.dump({"episodes_stats.jsonl": int(p.size)}, f)
    cut = len(sub) + 1 if sub else 0
    if v3:
        with contextlib.suppress(EntryNotFoundError):
            meta += [e.path for e in api.list_repo_tree(repo_id, path_in_repo=pre("meta/episodes"), recursive=True,
                                                        repo_type="dataset", revision=revision)
                     if getattr(e, "size", None) is not None and _meta_needed(e.path[cut:])]
    _fetch(repo_id, meta, local, revision)
    if v3:
        need = _v3_files(root, info, episodes, max_episodes, video)
        try:  # one listing of data/ (data files are few and large): find files no episode points to
            remote = [(e.path[cut:], getattr(e, "size", 0) or 0)
                      for e in api.list_repo_tree(repo_id, path_in_repo=pre("data"), recursive=True,
                                                  repo_type="dataset", revision=revision)
                      if e.path.endswith(".parquet")]
            with open(os.path.join(root, "meta", ORPHAN_MARK), "w", encoding="utf-8") as f:
                json.dump({"files": remote}, f)
        except Exception:
            pass
    else:
        data = set()
        if not os.path.isfile(os.path.join(root, "meta", "episodes.jsonl")):
            data = {e.path[cut:] for e in api.list_repo_tree(repo_id, path_in_repo=pre("data"), recursive=True,
                                                             repo_type="dataset", revision=revision)}
        need = _v2_files(root, info, data, episodes, max_episodes, video)
    need = sorted({pre(p) for p in need})
    # keep only files that exist, so a missing one is reported by the loader, not a failed download
    have: set[str] = set()
    for i in range(0, len(need), 200):
        have |= {p.path for p in api.get_paths_info(repo_id, need[i:i + 200], repo_type="dataset", revision=revision)}
    need = [p for p in need if p in have]
    if need:
        _fetch(repo_id, need, local, revision)
    if v3:
        _v3_chase_stale(api, repo_id, root, info, episodes, max_episodes, revision, pre=pre, local=local)
    return root


def _v3_chase_stale(api, repo_id, root, info, episodes, max_episodes, revision, extra: int = 4,
                    pre=lambda p: p, local=None) -> None:
    """Some datasets have a stale data/file_index in meta/episodes: the rows of an episode sit in a
    later data file than the metadata says. Fetch up to `extra` following data files until every
    wanted episode is found, so the loader can report the stale index instead of 'no rows'."""
    import pyarrow.parquet as pq

    wanted = set()
    for m in glob.glob(os.path.join(root, "meta", "episodes", "*", "*.parquet")):
        wanted |= {int(e) for e in pq.read_table(m, columns=["episode_index"]).column("episode_index").to_pylist()}
    wanted = set(_select(sorted(wanted), episodes, max_episodes))
    tpl = info.get("data_path", "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet")
    for _ in range(extra):
        files = sorted(glob.glob(os.path.join(root, "data", "**", "*.parquet"), recursive=True))
        seen = set()
        for fp in files:
            with contextlib.suppress(Exception):
                seen |= {int(e) for e in pq.read_table(fp, columns=["episode_index"]).column("episode_index").to_pylist()}
        if not files or wanted <= seen:
            return
        # next file after the last one we have, in the same chunk, then the next chunk
        last = os.path.relpath(files[-1], root)
        try:
            c = int(last.split("chunk-")[1][:3])
            f = int(last.split("file-")[1][:3])
        except (IndexError, ValueError):
            return
        nxt = [pre(fill(tpl, chunk_index=c, file_index=f + 1)), pre(fill(tpl, chunk_index=c + 1, file_index=0))]
        found = [p.path for p in api.get_paths_info(repo_id, nxt, repo_type="dataset", revision=revision)]
        if not found:
            return
        _fetch(repo_id, found[:1], local or root, revision)


def _cache_path(local: str, name: str) -> str:
    """Where a remote object goes in the cache. The name comes from a bucket listing that anyone can fill, and on
    Windows a base name like `D:x.tfrecord` makes os.path.join drop the cache folder."""
    import ntpath
    base = name.rsplit("/", 1)[-1]
    if (not base or base in (".", "..") or ":" in base or "\\" in base or ntpath.splitdrive(base)[0]
            or base != base.strip(" .")):
        raise ValueError(f"refusing a remote file with an unsafe name: {name!r}")
    dst = os.path.join(local, base)
    root = os.path.realpath(local)
    if os.path.commonpath([root, os.path.realpath(dst)]) != root:
        raise ValueError(f"refusing a remote file that would be written outside the cache: {name!r}")
    return dst


def _http_get(url: str, dst: str | None = None) -> bytes | None:
    from ..net import download

    return download(url, dst)


def gcs_download(url: str, local: str, episodes, max_episodes) -> str:
    """RLDS datasets on Google Cloud Storage (gs://gresearch/robotics/droid_100/1.0.0): fetch
    features.json and dataset_info.json, then shards in order until the wanted episodes are in."""
    import urllib.parse
    import urllib.request

    from .rlds_loader import SHARD, iter_records

    bucket, _, prefix = url[len("gs://"):].partition("/")
    prefix = prefix.strip("/") + "/"
    api = (f"https://storage.googleapis.com/storage/v1/b/{bucket}/o?prefix="
           f"{urllib.parse.quote(prefix, safe='')}&delimiter=%2F&maxResults=100&fields=items(name,size),nextPageToken")
    names, token = [], None
    while True:
        page = json.loads(_http_get(api + (f"&pageToken={token}" if token else "")))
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
        dst = _cache_path(local, name)
        if not os.path.isfile(dst):
            src = f"https://storage.googleapis.com/{bucket}/{urllib.parse.quote(name)}"
            _http_get(src, dst)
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
