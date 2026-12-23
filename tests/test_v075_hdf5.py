"""HDF5: clocks that count from the start of the computer, and files that link to each other."""

import os
import sys

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")
sys.path.insert(0, os.path.dirname(__file__))
from test_untrusted_files import _aloha  # noqa: E402

from lampic._paths import below  # noqa: E402
from lampic.loaders import load  # noqa: E402

DAY = 86400
windows = pytest.mark.skipif(os.name != "nt", reason="Windows path rules")


def _index(ds):
    return [e.index for e in ds.episodes]


def _codes(ds):
    return {f.code for f in ds.load_findings} - {"schema.fps_unknown"}


# ---- clocks
@pytest.mark.parametrize("first, second", [
    (1800 * 10**6, 10**6), (1800 * 10**9, 10**9), (20 * DAY * 10**9, 10**9), (20 * DAY * 1000, 1000),    # since the start
    (1_790_000_000, 1), (1_790_000_000 * 1000, 1000), (1_790_000_000 * 10**6, 10**6), (1_790_000_000 * 10**9, 10**9),   # a date
    (0, 1), (5, 1000), (0, 10**6), (7 * 10**9, 10**9),
])
@pytest.mark.parametrize("hz", [5, 10, 30, 200, 500, 1000])
def test_a_clock_is_read_in_its_own_unit(tmp_path, first, second, hz):
    if (first, second) == (20 * DAY * 1000, 1000) and hz >= 500:
        pytest.skip("these numbers are also a date in seconds, one reading per second")
    clock = first + np.arange(300) * second / hz if second == 1 else first + (np.arange(300) * second // hz)
    ds = load(_aloha(str(tmp_path / "ds"), 1, lambda ep, f: f.create_dataset("timestamps", data=clock)))
    assert ds.episodes[0].fps == pytest.approx(hz, rel=0.02)
    assert ds.episodes[0].t[-1] == pytest.approx(299 / hz, rel=0.02)


@pytest.mark.parametrize("first, second, attrs", [(1_790_000_000, 1, {}), (1_790_000_000 * 10**9, 10**9, {}),
                                                  (1_790_000_000 * 10**6, 10**6, {"fps": 1})])
def test_a_slow_clock_with_a_date_is_still_slow(tmp_path, first, second, attrs):
    def edit(ep, f):
        f.create_dataset("timestamps", data=first + np.arange(300) * second)
        f.attrs.update(attrs)

    assert load(_aloha(str(tmp_path / "ds"), 1, edit)).episodes[0].fps == pytest.approx(1)


# ---- links between the files of one dataset
def test_an_index_file_costs_no_episode_and_is_none(tmp_path):
    root = _aloha(str(tmp_path / "ds"), 3)
    with h5py.File(os.path.join(root, "all.hdf5"), "w") as f:       # sorts before the episodes
        for i in range(3):
            f[f"run_{i}"] = h5py.ExternalLink(f"episode_{i}.hdf5", "/")
    ds = load(root)
    assert _index(ds) == [0, 1, 2] and not _codes(ds)
    assert [ds.episode_labels[i] for i in range(3)] == [f"episode_{i}.hdf5" for i in range(3)]


@pytest.mark.parametrize("second_name", [None, "soft", "hard"])
@pytest.mark.parametrize("shared", ["calibration", "language_instruction", "observations/images/reference", "observations/before"])
def test_an_episode_that_others_link_to_is_an_episode(tmp_path, shared, second_name):
    def edit(ep, f):
        if second_name:
            f["joints"] = h5py.SoftLink("/observations/qpos") if second_name == "soft" else f["observations/qpos"]
        f[shared] = h5py.ExternalLink("episode_0.hdf5", f"/{shared}") if ep else np.zeros(6)

    ds = load(_aloha(str(tmp_path / "ds"), 3, edit))
    assert _index(ds) == [0, 1, 2] and not _codes(ds)


@pytest.mark.parametrize("where", ["observations/qpos", "action", "observations/images/front", "calibration"])
def test_a_file_that_holds_a_part_of_an_episode_is_none(tmp_path, where):
    """The joints of each episode in a file of their own: also when that file would do as an episode."""
    root = str(tmp_path / "ds")

    def edit(ep, f):
        rows = f["action"][()] if where != "observations/images/front" else np.full((300, 16, 16, 3), 90, np.uint8)
        with h5py.File(os.path.join(root, f"part_{ep}.h5"), "w") as g:
            g[where.rsplit("/", 1)[-1]] = rows
        if where in f:
            del f[where]
        f[where] = h5py.ExternalLink(f"part_{ep}.h5", "/" + where.rsplit("/", 1)[-1])

    ds = load(_aloha(root, 3, edit))
    assert _index(ds) == [0, 1, 2] and not _codes(ds)
    assert all({"observation.state", "action"} <= set(e.signals) for e in ds.episodes)


@pytest.mark.parametrize("where, needed", [("meta/urdf", False), ("raw_log", False), ("observations/images/front", True),
                                           ("observations/qvel", True), ("timestamps", True), ("language_instruction", True)])
def test_a_dead_link_costs_the_episode_only_where_lampic_reads(tmp_path, where, needed):
    def edit(ep, f):
        if ep == 1:
            f[where] = h5py.ExternalLink("not_shipped.h5", "/x")

    ds = load(_aloha(str(tmp_path / "ds"), 3, edit))
    assert _index(ds) == ([0, 2] if needed else [0, 1, 2])
    assert [f.message for f in ds.load_findings if f.episode == 1 and "not_shipped.h5" in f.message] or not needed


def _behind(how, f, link):
    """The velocities are LINK, but in the file it sits at raw/qvel, which Lampic doesn't read by that name."""
    f["raw/qvel"] = link
    if how == "soft":
        f["observations/qvel"] = h5py.SoftLink("/raw/qvel")
    elif how == "relative":
        f["observations/qvel"] = h5py.SoftLink("again/qvel")
        f["observations/again"] = h5py.SoftLink("/raw")
    elif how == "two steps":
        f["other"] = h5py.SoftLink("/raw")
        f["observations/qvel"] = h5py.SoftLink("/other/qvel")
    elif how == "hard":
        f["obs"] = f["raw"]
    elif how == "through it":
        del f["raw/qvel"]
        f["raw/all"] = h5py.ExternalLink(link.filename, "/")
        f["observations/qvel"] = h5py.SoftLink("/raw/all/x")


@pytest.mark.parametrize("how", ["soft", "relative", "two steps", "hard", "through it"])
def test_a_dead_link_behind_another_name_is_not_overlooked(tmp_path, how):
    def edit(ep, f):
        if ep == 1:
            _behind(how, f, h5py.ExternalLink("not_shipped.h5", "/x"))

    assert _index(load(_aloha(str(tmp_path / "ds"), 3, edit))) == [0, 2]


def test_the_joints_behind_another_name_are_a_part_and_no_episode(tmp_path):
    root = str(tmp_path / "ds")

    def edit(ep, f):
        with h5py.File(os.path.join(root, f"part_{ep}.h5"), "w") as g:
            g["qpos"] = f["observations/qpos"][()]
        del f["observations/qpos"]
        f["raw/joints"] = h5py.ExternalLink(f"part_{ep}.h5", "/qpos")
        f["observations/qpos"] = h5py.SoftLink("/raw/joints")

    ds = load(_aloha(root, 3, edit))
    assert _index(ds) == [0, 1, 2] and all("observation.state" in e.signals for e in ds.episodes)


def test_a_file_that_was_checked_is_the_file_that_is_read(tmp_path, monkeypatch):
    """private/x.h5 is not in the dataset, an x.h5 is, and HDF5 finds private/x.h5 where the program was started."""
    (tmp_path / "home" / "private").mkdir(parents=True)
    root = tmp_path / "ds"

    def edit(ep, f):
        for path, value in ((tmp_path / "home" / "private" / "x.h5", 777.0), (root / "x.h5", 1.0)):
            with h5py.File(path, "w") as g:
                g["x"] = np.full((300, 6), value)
        del f["action"]
        f["action"] = h5py.ExternalLink("private/x.h5", "/x")

    _aloha(str(root), 1, edit)
    monkeypatch.chdir(tmp_path / "home")
    assert _index(load(str(root))) == []


def test_a_full_path_from_before_the_folder_was_moved_still_works(tmp_path):
    def edit(ep, f):
        with h5py.File(tmp_path / "ds" / "part.h5", "w") as g:
            g["x"] = np.full((300, 6), 2.0)
        del f["action"]
        f["action"] = h5py.ExternalLink(str(tmp_path / "old place" / "part.h5"), "/x")

    (e,) = load(_aloha(str(tmp_path / "ds"), 1, edit)).episodes
    assert (e.action == 2.0).all()


def test_a_dead_link_that_the_current_folder_would_bring_to_life_is_refused(tmp_path, monkeypatch):
    """HDF5 looks for a file next to the one that links to it, and then where the program was started."""
    (tmp_path / "home").mkdir()
    with h5py.File(tmp_path / "home" / "notes.h5", "w") as f:
        f["x"] = np.zeros(3)
    root = _aloha(str(tmp_path / "ds"), 1, lambda ep, f: f.__setitem__("meta/notes", h5py.ExternalLink("notes.h5", "/x")))
    monkeypatch.chdir(tmp_path / "home")
    assert _index(load(root)) == []


def _linked_by_full_path(folder):
    """Two episodes whose pictures are in files of their own, linked by full path."""
    folder = str(folder)

    def edit(ep, f):
        with h5py.File(os.path.join(folder, f"cam_{ep}.h5"), "w") as g:
            g["front"] = np.full((300, 16, 16, 3), 90, np.uint8)
        f["observations/images/front"] = h5py.ExternalLink(os.path.join(folder, f"cam_{ep}.h5"), "/front")

    return _aloha(folder, 2, edit)


def test_links_by_full_path_work_through_another_name_of_the_folder(tmp_path):
    real = _linked_by_full_path(tmp_path / "Robot Data")
    try:
        os.symlink(real, tmp_path / "short", target_is_directory=True)
    except OSError:
        pytest.skip("no links here")
    ds = load(str(tmp_path / "short"))
    assert [len(e.videos) for e in ds.episodes] == [1, 1] and not _codes(ds)


@windows
@pytest.mark.parametrize("how", ["lower case", "small drive letter", "junction", "long path prefix"])
def test_links_by_full_path_work_in_every_windows_spelling(tmp_path, how):
    import _winapi

    real, junction = _linked_by_full_path(tmp_path / "Robot Data"), str(tmp_path / "junction")
    if how == "junction":
        _winapi.CreateJunction(real, junction)
    typed = {"lower case": real.lower(), "small drive letter": real[0].lower() + real[1:], "junction": junction,
             "long path prefix": "\\\\?\\" + real}[how]
    ds = load(typed)
    assert [len(e.videos) for e in ds.episodes] == [1, 1] and not _codes(ds)


def test_below_is_by_place_and_not_by_the_start_of_the_name(tmp_path):
    (tmp_path / "data" / "a").mkdir(parents=True)
    (tmp_path / "data2").mkdir()
    data = str(tmp_path / "data")
    assert below(os.path.join(data, "a", "x.h5"), data) == os.path.join(data, "a", "x.h5")
    assert below(str(tmp_path / "data2" / "x.h5"), data) is None and below(str(tmp_path / "x.h5"), data) is None


# ---- links to elsewhere that only Windows understands
@pytest.mark.parametrize("name", ["/\\host.example\\share\\x.h5", "\\/host.example/share/x.h5", "\\\\host.example\\share\\x.h5",
                                  "\\??\\UNC\\host.example\\share\\x.h5"])
@pytest.mark.parametrize("where", ["observations/qvel", "meta/robot"])
def test_a_share_is_refused_without_asking_for_it(tmp_path, monkeypatch, name, where):
    root = _aloha(str(tmp_path / "ds"), 1, lambda ep, f: f.__setitem__(where, h5py.ExternalLink(name, "/x")))
    real, asked = os.path.isfile, []

    def isfile(p):
        if "host.example" in str(p):
            asked.append(str(p))
            return False
        return real(p)

    monkeypatch.setattr(os.path, "isfile", isfile)
    ds = load(root)
    assert _index(ds) == [] and not asked and "on another computer" in ds.load_findings[0].message


@pytest.mark.parametrize("how", ["link", "virtual"])
def test_a_drive_without_a_folder_is_refused(tmp_path, monkeypatch, how):
    """Windows reads C:private/x.h5 as private/x.h5 below the current folder, so a file of that name in the dataset is no proof."""
    drive = os.path.splitdrive(str(tmp_path))[0] or "C:"
    root, home = tmp_path / "ds", tmp_path / "home"
    for folder, value in ((root, 1.0), (home, 7.0)):
        (folder / "private").mkdir(parents=True)
        with h5py.File(folder / "private" / "x.h5", "w") as f:
            f["x"] = np.full((300, 6), value)

    def edit(ep, f):
        del f["observations/qpos"]
        if how == "link":
            f["observations/qpos"] = h5py.ExternalLink(drive + "private/x.h5", "/x")
        else:
            layout = h5py.VirtualLayout((300, 6), "f8")
            layout[:] = h5py.VirtualSource(drive + "private/x.h5", "x", (300, 6))
            f.create_virtual_dataset("observations/qpos", layout)

    _aloha(str(root), 1, edit)
    monkeypatch.chdir(home)
    assert [f.message for f in load(str(root)).load_findings if "outside the dataset" in f.message]
