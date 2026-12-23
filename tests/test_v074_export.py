"""LeRobot's own tools have to accept a dataset that `lampic export` wrote, not only its reader."""

import glob
import json
import os
import shutil
import sys

import numpy as np
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, os.path.dirname(__file__))
import synth  # noqa: E402

from lampic.export import export_lerobot_v3  # noqa: E402
from lampic.loaders import load  # noqa: E402

N = 110
CAMERAS = ["observation.images.front", "observation.images.wrist"]
CAMERA = CAMERAS[1]
COUNTERS = ["timestamp", "frame_index", "episode_index", "index", "task_index"]
STATS = ["min", "max", "mean", "std", "count", "q01", "q10", "q50", "q90", "q99"]


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("export")
    ds = load(synth.write_v21(str(tmp / "src"), n_episodes=4, n_frames=N))
    export_lerobot_v3(ds, str(tmp / "ds"), keep_episodes=[0, 2, 3])
    return str(tmp / "ds")


@pytest.fixture
def root(exported, tmp_path):
    return shutil.copytree(exported, tmp_path / "ds")


def _stats(root):
    with open(os.path.join(root, "meta", "stats.json")) as f:
        return json.load(f)


def _episodes(root):
    return pq.read_table(os.path.join(root, "meta", "episodes", "chunk-000", "file-000.parquet")).to_pylist()


def test_each_episode_says_which_metadata_file_it_is_in(exported):
    for row in _episodes(exported):
        assert (row["meta/episodes/chunk_index"], row["meta/episodes/file_index"]) == (0, 0)


def test_each_episode_has_its_own_statistics(exported):
    rows = _episodes(exported)
    data = pq.read_table(glob.glob(os.path.join(exported, "data", "*", "*.parquet"))[0])
    which = np.asarray(data["episode_index"])
    for feat in ["observation.state", "action", *COUNTERS]:
        values = np.array(data[feat].to_pylist(), dtype=np.float64).reshape(len(data), -1)
        for e, row in enumerate(rows):
            x = values[which == e]
            assert row[f"stats/{feat}/count"] == [N]
            for name, want in (("min", x.min(0)), ("max", x.max(0)), ("mean", x.mean(0)), ("std", x.std(0)),
                               ("q01", np.quantile(x, 0.01, axis=0)), ("q90", np.quantile(x, 0.9, axis=0))):
                np.testing.assert_allclose(row[f"stats/{feat}/{name}"], want, atol=1e-6, err_msg=f"{feat} {name}")


def test_pictures_have_statistics_per_episode_that_add_up_to_the_whole(exported):
    rows, whole = _episodes(exported), _stats(exported)[CAMERA]
    count = rows[0][f"stats/{CAMERA}/count"][0]                 # some pictures of every episode, equally many here
    assert count > 0 and whole["count"] == [3 * count]
    means = np.array([r[f"stats/{CAMERA}/mean"] for r in rows])
    assert means.shape == (3, 3, 1, 1)
    np.testing.assert_allclose(means.mean(0), whole["mean"], atol=1e-9)
    np.testing.assert_allclose(np.min([r[f"stats/{CAMERA}/min"] for r in rows], axis=0), whole["min"])


def test_whole_dataset_statistics_cover_the_counters_too(exported):
    stats = _stats(exported)
    assert set(stats) == {"observation.state", "action", *CAMERAS, *COUNTERS}
    assert all(set(s) == set(STATS) for s in stats.values())
    assert stats["index"]["max"] == [3 * N - 1] and stats["episode_index"]["mean"] == [1.0]


# --- the same with LeRobot itself, where it is installed ---------------------------------------------

@pytest.fixture
def lerobot():
    pytest.importorskip("lerobot")
    from lerobot.datasets import dataset_tools
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    return LeRobotDataset, dataset_tools


def _check(LeRobotDataset, root, episodes):
    """It opens, its last picture of every episode decodes, and it can be trained on."""
    ds = LeRobotDataset("me/x", root=root)
    assert ds.meta.total_episodes == episodes and len(ds) == N * episodes
    for e in range(episodes):
        assert ds[N * e + N - 1][CAMERA].shape[0] == 3
    stats = _stats(root)
    assert set(stats) == {"observation.state", "action", *CAMERAS, *COUNTERS}
    assert stats["action"]["count"] == [N * episodes]
    return ds


def test_lerobot_deletes_an_episode(lerobot, root, tmp_path):
    LeRobotDataset, tools = lerobot
    tools.delete_episodes(LeRobotDataset("me/x", root=root), [1], output_dir=tmp_path / "out", repo_id="me/y")
    _check(LeRobotDataset, tmp_path / "out", 2)


def test_lerobot_splits_the_dataset(lerobot, root, tmp_path):
    LeRobotDataset, tools = lerobot
    tools.split_dataset(LeRobotDataset("me/x", root=root), {"a": [0, 2], "b": [1]}, output_dir=tmp_path / "out")
    _check(LeRobotDataset, tmp_path / "out" / "a", 2)
    _check(LeRobotDataset, tmp_path / "out" / "b", 1)


def test_lerobot_merges_two_exports(lerobot, root, tmp_path):
    LeRobotDataset, tools = lerobot
    other = shutil.copytree(root, tmp_path / "other")
    tools.merge_datasets([LeRobotDataset("me/x", root=root), LeRobotDataset("me/z", root=other)],
                         output_repo_id="me/y", output_dir=tmp_path / "out")
    _check(LeRobotDataset, tmp_path / "out", 6)


def test_lerobot_goes_on_recording(lerobot, root):
    LeRobotDataset, _ = lerobot
    ds = LeRobotDataset.resume("me/x", root=root)
    h, w, _c = ds.meta.features[CAMERA]["shape"]                # both cameras have this size
    rng = np.random.default_rng(0)
    dims = {k: ds.meta.features[k]["shape"] for k in ("observation.state", "action")}
    for _i in range(N):
        ds.add_frame({**{k: np.zeros(s, np.float32) for k, s in dims.items()},
                      **{k: rng.integers(0, 255, (h, w, 3), dtype=np.uint8) for k in CAMERAS}, "task": "another"})
    ds.save_episode()
    ds.finalize()
    _check(LeRobotDataset, root, 4)
