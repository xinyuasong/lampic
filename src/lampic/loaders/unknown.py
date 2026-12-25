"""What to say about a path that no loader takes: what is there, and what to do next."""
from __future__ import annotations

import collections
import contextlib
import os
import re
import shlex

READS = ("Lampic reads LeRobot datasets (the folder that holds meta/ and data/), .mcap, .hdf5/.h5, RLDS .tfrecord, Zarr replay "
         "buffers (.zarr) and WebDataset .tar shards.")
HDF5 = ("From a format of your own, one .hdf5 file per episode is the easiest way in: `action` and `observations/qpos`, one row per "
        "time step, and pictures in `observations/images/CAMERA`. Then: lampic audit FOLDER --fps 30")
ONE = "rosbags-convert --src {src} --dst {dst} --dst-storage mcap"
ALL = 'for b in {folder}/*.bag; do rosbags-convert --src "$b" --dst "converted/$(basename "$b" .bag)" --dst-storage mcap; done'


def _plain(name: str) -> str:
    """No line breaks and no terminal codes from a stranger's file names."""
    return "".join(c if c.isprintable() else "?" for c in name)


def _quote(path: str) -> str:
    """For a command that somebody copies into a terminal: a file name is never more than a name there."""
    path = _plain(path)
    if os.name == "nt":
        return f'"{path}"' if any(c in path for c in " ()&^%;,'`$") else path
    return shlex.quote(path)


def _readable(folder: str, names: list[str]) -> bool:
    """Is this folder by itself something that Lampic reads? NAMES are its files, so only a likely folder is opened."""
    from .rlds_loader import is_rlds
    from .webdataset_loader import is_webdataset
    from .zarr_loader import is_zarr

    if os.path.isfile(os.path.join(folder, "meta", "info.json")):
        return True
    with contextlib.suppress(Exception):        # a file that can't be read is no reason to name its folder
        return ("features.json" in names and is_rlds(folder)) or (bool({".zgroup", ".zattrs", "zarr.json"} & set(names)) and is_zarr(folder)) \
            or (any(n.endswith(".tar") for n in names) and is_webdataset(folder))
    return False


def _broken_lerobot(path: str, files: list[str]) -> str:
    """What to say when it looks like a LeRobot dataset without its meta/info.json, or like a folder inside of one."""
    up = os.path.abspath(path)
    for _ in range(4):
        up = os.path.dirname(up)
        if os.path.isfile(os.path.join(up, "meta", "info.json")):
            return f"this is a part of a LeRobot dataset. Name the folder that holds meta/ and data/:\n  lampic audit {_quote(up)}"
    meta = os.path.join(path, "meta")
    if os.path.isdir(meta) and not os.access(meta, os.R_OK | os.X_OK):
        return "this looks like a LeRobot dataset, but you have no permission to open its meta folder"
    parts = [os.path.relpath(f, path).replace(os.sep, "/") for f in files if f.lower().endswith((".parquet", ".jsonl"))]
    if any(re.search(r"(^|/)(data/)?(chunk-\d+/)?(episode_|file-)\d+\.parquet$|(^|/)meta/(episodes|tasks)", x) for x in parts):
        return ("this looks like a LeRobot dataset, but its meta/info.json is missing. Name the folder that holds meta/ and data/. "
                "If this is that folder, the download or the recording stopped halfway: get the dataset again")
    return ""


def explain(path: str, most: int = 20000) -> str:
    """At most MOST files are looked at, so a wrong path to a whole disk gets its answer too."""
    cut = False
    if os.path.isfile(path):
        files, sets = [path], []
    else:
        files, sets = [], []
        for folder, subs, names in os.walk(path):
            subs[:] = sorted(s for s in subs if not s.startswith("."))
            if folder != path and _readable(folder, names):
                sets.append(folder)
                subs[:] = []
                continue
            files += [os.path.join(folder, n) for n in sorted(names) if not n.startswith(".")]
            if cut := len(files) >= most:
                break
    if sets:
        some = " ".join(_quote(s) for s in sets[:3])
        if len(sets) == 1:
            return f"{'a' if cut else 'the'} dataset is in a subfolder. Name that one:\n  lampic audit {some}"
        return (f"this folder holds {len(sets)}{' or more' if cut else ''} datasets in subfolders. Name the one to check, or several at once:\n  lampic audit {some}"
                + (f"\nand {len(sets) - 3} more" if len(sets) > 3 else ""))
    kinds = collections.Counter(end if len(end) <= 12 and re.fullmatch(r"\.\w+", end) else "without a usual ending"
                                for end in (os.path.splitext(f)[1].lower() for f in files))
    for end, what in ((".bag", "ROS 1 bag"), (".db3", "ROS 2 bag of the older .db3 kind")):
        if kinds[end]:
            first = next(f for f in files if f.lower().endswith(end))
            name = os.path.splitext(os.path.basename(first))[0]
            if end == ".db3":           # a ROS 2 bag is the folder with metadata.yaml
                first = os.path.dirname(first) or "."
                name = os.path.basename(os.path.abspath(first))
            n = kinds[end] if end == ".bag" else len({os.path.dirname(f) for f in files if f.lower().endswith(end)})
            steps, more = ONE.format(src=_quote(first), dst=_quote(f"converted/{name}")), ""
            if n > 1 and end == ".bag" and os.name != "nt" and len({os.path.dirname(f) for f in files if f.lower().endswith(end)}) == 1:
                steps = ALL.format(folder=_quote(os.path.dirname(first) or "."))
            elif n > 1:
                more = ", and the others the same way, each with its own --dst"
            return (f"{'this is a' if n == 1 else f'these are {n}'} {what if n == 1 else what.replace(' bag', ' bags')}, which Lampic can't read. "
                    f"Convert to .mcap first{more}:\n  pip install rosbags\n  {steps}\n  lampic audit converted")
    if not files:
        return f"no files found in this folder (links to other folders and folders that can't be opened are left out). {READS}"
    if broken := _broken_lerobot(path if os.path.isdir(path) else os.path.dirname(path) or ".", files):
        return broken
    found = ", ".join(f"{n} {end}" for end, n in kinds.most_common(4))
    where = f"nothing that Lampic can read in the first {len(files):,} files" if cut else "nothing here that Lampic can read"
    return f"{where} (found {found}). {READS}\n{HDF5}"
