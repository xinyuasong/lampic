"""Path questions that a wrong answer to would read or delete somebody's files."""

from __future__ import annotations

import json
import ntpath
import os
import posixpath
import re
import tempfile


def inside(child: str, parent: str) -> bool:
    """CHILD is PARENT or below it, by name only (pass real paths)."""
    try:
        return os.path.commonpath([child, parent]) == parent
    except ValueError:     # another drive
        return False


def below(path: str, folder: str) -> str | None:
    """PATH as seen from FOLDER, or None when it is not below it. By identity too: `C:\\Data` and `c:\\data`, a junction
    and a short name can all be the same folder."""
    if inside(path, folder):
        return path
    top, tail = _id(folder), [os.path.basename(path)]
    at = os.path.dirname(path)
    while top is not None:
        if _id(at) == top:
            return os.path.join(folder, *reversed(tail))
        if os.path.dirname(at) == at:
            break
        tail.append(os.path.basename(at))
        at = os.path.dirname(at)
    return None


def _leaves(name: str) -> bool:
    """NAME, written by a stranger, ends up outside the folder it is joined to, by the rules of Windows, Mac or Linux
    and however it is joined: whole, or part by part (`a/\\\\host\\share` is harmless whole, and a network share when its
    second part is joined by itself)."""
    parts = re.split(r"[\\/]", name)
    if not parts[0] or "\0" in name or any(ntpath.splitdrive(p)[0] or p.rstrip(" ") == ".." for p in parts):
        return True         # nothing, a full path, a drive (`D:x`), or a way up
    for system, top in ((posixpath, "/top"), (ntpath, "C:\\top")):
        for way in ([name], name.split("/"), name.split("\\"), parts):
            if not system.normpath(system.join(top, *way)).startswith(top + system.sep):
                return True
    return False


def stays_below(rel: str) -> bool:
    """REL, written by a stranger, names something below the folder it is joined to on every system: no `..`, no
    absolute path, no drive (`D:x`) and no network share (`\\\\host\\share`, which makes Windows contact that host).
    Links on the way are fine: Hugging Face's own cache is made of links."""
    return ":" not in rel and not _leaves(rel)


def join_below(folder: str, name: str) -> str:
    """The path of NAME, a file in somebody's online repo, in FOLDER. Raises when it would be somewhere else."""
    path, top = os.path.abspath(os.path.join(folder, repo_name(name))), os.path.abspath(folder)
    if path == top or not inside(path, top):
        raise ValueError(f"refusing a remote file with an unsafe name: {name!r}")
    return path


def on_another_computer(name: str) -> bool:
    """NAME, written by a stranger, is a place outside this computer: a web address, or what Windows reads as a network
    share (`\\\\host\\share`, with either slash or one of each) or a device path (`\\??\\UNC\\host\\share`). Even asking
    whether a file on a share is there makes Windows contact that host."""
    return "://" in name or re.match(r"[\\/]([\\/]|\?\?)", name) is not None


def repo_name(name: str) -> str:
    """NAME, a file in somebody's online repo, when it stays inside the folder it gets downloaded to. The newest
    huggingface_hub refuses the others as well, and older ones don't."""
    if _leaves(name):
        raise ValueError(f"refusing a remote file with an unsafe name: {name!r}")
    return name


def repo_revision(name: str | None) -> str | None:
    """NAME, the version of an online repo to read (a branch, a tag or a commit), when git allows such a name. The
    Hugging Face library also looks for a file with that name in its cache, so on Windows `\\\\host\\share\\x` would
    make it contact that host. A policy names the version of its training set, and anyone can write a policy."""
    if not name:
        return None
    if not stays_below(name) or re.search(r"[\\\x00-\x1f]|//|/$", name):
        raise ValueError(f"{name!r} is not the name of a version on Hugging Face, so it was not opened")
    return name


def fill(template: str, **parts) -> str:
    """A path from info.json's data_path or video_path."""
    try:
        if re.search(r":[^{}]*\d{3}", template):      # {episode_index:0999999999d} fills the memory
            raise ValueError("too wide a number")
        return template.format(**parts)
    except (KeyError, IndexError, ValueError, AttributeError, TypeError) as e:
        raise ValueError(f"info.json has an unusable path pattern {template!r} ({e!r})") from e


def _ids_up(path: str) -> set[tuple[int, int]]:
    """The identity (disk, file number) of PATH and of every folder above it. Names can't tell that two paths are one
    folder: Macs ignore capitals, and Windows has `\\\\?\\` and short names."""
    out = set()
    p = os.path.realpath(path)
    while True:
        try:
            st = os.stat(p)
            if st.st_ino:          # some network disks number nothing
                out.add((st.st_dev, st.st_ino))
        except OSError:
            pass                   # not there yet
        up = os.path.dirname(p)
        if up == p:
            return out
        p = up


def _id(path: str) -> tuple[int, int] | None:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_dev, st.st_ino) if st.st_ino else None


def same_or_nested(a: str, b: str) -> bool:
    """A and B are the same place, or one is inside the other."""
    ra, rb = os.path.realpath(a), os.path.realpath(b)
    return inside(ra, rb) or inside(rb, ra) or _id(a) in _ids_up(b) or _id(b) in _ids_up(a)


def windows_refuses(folder: str) -> str | None:
    """The part of FOLDER that Windows can't use as a name, or changes without saying so. None: it is fine."""
    for part in ntpath.splitdrive(folder)[1].replace("/", "\\").split("\\"):
        if part in ("", ".", ".."):
            continue
        if (part[-1] in " ." or any(c in '<>:"|?*' or ord(c) < 32 for c in part)
                or re.fullmatch(r"(con|prn|aux|nul|com\d|lpt\d)(\..*)?", part, re.I)):
            return part
    return None


def check_writable(folder: str) -> None:
    """Raise OSError when FOLDER can't be made or written in. Asked before the work, not after hours of it. Nothing
    is left behind."""
    if os.name == "nt" and (part := windows_refuses(folder)):
        raise NotADirectoryError(f"cannot write to {folder!r}: Windows can't have a folder named {part!r}")
    p = os.path.abspath(folder)
    while not os.path.lexists(p) and os.path.dirname(p) != p:
        p = os.path.dirname(p)                # the nearest folder that exists is where the rest gets made
    if os.path.lexists(p) and not os.path.isdir(p):
        raise NotADirectoryError(f"cannot write to {folder}: {p} is not a folder")
    try:
        with tempfile.TemporaryFile(dir=p):
            pass
    except OSError as e:
        raise PermissionError(f"cannot write to {folder}: {e.strerror or e}") from None


EPISODE_MAP_MARK = ".lampic_episode_map.json"      # written by a partial download: {file: its number in the whole dataset}


def episode_numbers(root: str, files: list[str | None]) -> list[int]:
    """The episode number of each file: the one a partial download noted, else its place in the list. None stands for
    an episode that has no file of its own."""
    noted = {}
    try:
        with open(os.path.join(root, EPISODE_MAP_MARK), encoding="utf-8") as f:
            noted = {str(k): int(v) for k, v in json.load(f).items()}
    except (OSError, ValueError, AttributeError, TypeError):
        pass
    got = [noted.get(os.path.relpath(f, root).replace(os.sep, "/")) if f else None for f in files]
    taken, free = {n for n in got if n is not None}, 0
    out = []
    for i, n in enumerate(got):
        if n is None:
            n = free = max(i, free)
            while n in taken:
                n += 1
            free = n + 1
        out.append(n)
    return out
