"""HDF5 files of one folder that link to each other's recordings: each recording is checked once, and none is left out."""

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

from lampic.loaders import load  # noqa: E402


def _demo(g, seed, bad=False):
    t, rng = np.arange(120) / 20, np.random.default_rng(seed)
    q = np.stack([np.sin(t * (1 + 0.1 * j) + rng.uniform(0, 3)) for j in range(7)], 1)
    g["actions"] = q.copy()
    if bad:
        q[50:55, 2] = np.nan
    g["obs/qpos"] = q


def _all(tmp_path, n=6, name="all.hdf5"):
    """N recordings in one file. The last one has broken numbers."""
    with h5py.File(tmp_path / name, "w") as f:
        for i in range(n):
            _demo(f.create_group(f"data/demo_{i}"), i, bad=i == n - 1)


def _state(e):
    return next(v for k, v in e.signals.items() if k.endswith("state"))


def _checked(ds):
    """The recordings, by their first joint reading, and how many have broken numbers."""
    return sorted(round(float(_state(e)[0, 0]), 9) for e in ds.episodes), sum(np.isnan(_state(e)).any() for e in ds.episodes)


def _link(f, i, how, src="all.hdf5"):
    at = f"/data/demo_{i}"
    if how == "whole":
        f[at] = h5py.ExternalLink(src, at)
    elif how == "parts":
        f[f"{at}/actions"], f[f"{at}/obs"] = h5py.ExternalLink(src, f"{at}/actions"), h5py.ExternalLink(src, f"{at}/obs")
    elif how == "arrays":
        f[f"{at}/actions"], f[f"{at}/obs/qpos"] = (h5py.ExternalLink(src, f"{at}/{p}") for p in ("actions", "obs/qpos"))
    else:
        for p in ("actions", "obs/qpos"):
            layout = h5py.VirtualLayout(shape=(120, 7), dtype="f8")
            layout[:] = h5py.VirtualSource(src, f"{at}/{p}", shape=(120, 7))
            f.create_virtual_dataset(f"{at}/{p}", layout)


@pytest.mark.parametrize("name", ["a_subset.hdf5", "subset.hdf5"])       # listed before and after the file it links to
@pytest.mark.parametrize("how", ["whole", "parts", "arrays", "virtual"])
@pytest.mark.parametrize("linked", [1, 2, 6])
def test_a_file_that_links_to_some_recordings_of_another_hides_none(tmp_path, linked, how, name):
    _all(tmp_path)
    alone = _checked(load(str(tmp_path)))
    with h5py.File(tmp_path / name, "w") as f:
        for i in range(linked):
            _link(f, i, how)
    ds = load(str(tmp_path))
    assert _checked(ds) == alone and alone[1] == 1 and len(ds.episodes) == 6
    assert len(set(ds.episode_labels.values())) == 6


def test_two_lists_that_share_recordings(tmp_path):
    _all(tmp_path)
    alone = _checked(load(str(tmp_path)))
    for name, demos in (("train.hdf5", (0, 1, 2)), ("val.hdf5", (2, 3))):
        with h5py.File(tmp_path / name, "w") as f:
            for i in demos:
                _link(f, i, "whole")
    assert _checked(load(str(tmp_path))) == alone


def test_a_list_with_recordings_of_its_own(tmp_path):
    _all(tmp_path)
    with h5py.File(tmp_path / "more.hdf5", "w") as f:
        _link(f, 0, "whole")
        _demo(f.create_group("data/demo_new"), 77, bad=True)
    ds = load(str(tmp_path))
    assert len(ds.episodes) == 7 and _checked(ds)[1] == 2


def test_the_whole_data_group_of_another_file(tmp_path):
    _all(tmp_path)
    with h5py.File(tmp_path / "again.hdf5", "w") as f:
        f["data"] = h5py.ExternalLink("all.hdf5", "/data")
    assert len(load(str(tmp_path)).episodes) == 6


def test_a_link_to_a_link(tmp_path):
    _all(tmp_path)
    for name, src in (("b.hdf5", "all.hdf5"), ("c.hdf5", "b.hdf5")):
        with h5py.File(tmp_path / name, "w") as f:
            for i in (0, 1):
                _link(f, i, "whole", src)
    ds = load(str(tmp_path))
    assert len(ds.episodes) == 6 and _checked(ds)[1] == 1


def test_new_commands_for_old_recordings_are_recordings_too(tmp_path):
    """The joints are linked and the commands are new, so the first file's commands are checked nowhere else."""
    _all(tmp_path)
    with h5py.File(tmp_path / "relabelled.hdf5", "w") as f:
        for i in range(6):
            f[f"data/demo_{i}/obs"] = h5py.ExternalLink("all.hdf5", f"/data/demo_{i}/obs")
            f[f"data/demo_{i}/actions"] = np.random.default_rng(i).normal(size=(120, 7))
    assert len(load(str(tmp_path)).episodes) == 12


def test_two_files_that_each_hold_half_of_the_other(tmp_path):
    with h5py.File(tmp_path / "a.hdf5", "w") as f, h5py.File(tmp_path / "b.hdf5", "w") as g:
        _demo(f.create_group("data/demo_0"), 0)
        _demo(g.create_group("data/demo_0"), 0)
        del f["data/demo_0/actions"], g["data/demo_0/obs"]
        f["data/demo_0/actions"] = h5py.ExternalLink("b.hdf5", "/data/demo_0/actions")
        g["data/demo_0/obs"] = h5py.ExternalLink("a.hdf5", "/data/demo_0/obs")
    assert len(load(str(tmp_path)).episodes) >= 1


def test_a_recording_without_joints_that_shares_a_calibration_is_not_taken_for_a_list(tmp_path):
    """It is broken, and only a file that lists other recordings may be left out."""
    for i in range(3):
        with h5py.File(tmp_path / f"episode_{i}.hdf5", "w") as f:
            q = np.sin(np.arange(200)[:, None] / 30 + np.arange(6))
            if i < 2:
                f["observations/qpos"], f["action"] = q, q
            f["calibration"] = h5py.ExternalLink("episode_0.hdf5", "/calibration") if i else np.eye(4)
    ds = load(str(tmp_path))
    assert [f.episode for f in ds.load_findings if f.code == "schema.unreadable_episode"] == [2]


def test_one_file_that_is_opened_by_itself_keeps_its_links(tmp_path):
    _all(tmp_path)
    with h5py.File(tmp_path / "subset.hdf5", "w") as f:
        for i in (4, 5):
            _link(f, i, "whole")
    ds = load(str(tmp_path / "subset.hdf5"))
    assert len(ds.episodes) == 2 and _checked(ds)[1] == 1


def test_recordings_of_the_other_layout(tmp_path):
    """One file per recording, and a file that lists them as demos."""
    for i in range(3):
        with h5py.File(tmp_path / f"episode_{i}.hdf5", "w") as f:
            f["observations/qpos"] = f["action"] = np.sin(np.arange(200)[:, None] / 30 + np.arange(6) + i)
    with h5py.File(tmp_path / "all.hdf5", "w") as f:
        for i in range(2):
            f[f"data/demo_{i}"] = h5py.ExternalLink(f"episode_{i}.hdf5", "/")
    assert len(load(str(tmp_path)).episodes) == 3
