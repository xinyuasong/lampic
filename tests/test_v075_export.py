"""An export keeps the video codec of a LeRobot dataset, because LeRobot merges only datasets with equal codecs."""

import glob
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
import synth  # noqa: E402

from lampic.export import export_lerobot_v3  # noqa: E402
from lampic.loaders import load  # noqa: E402

av = pytest.importorskip("av")
N = 110


def _source(root, codec):
    """A LeRobot dataset that calls its videos CODEC."""
    root = synth.write_v21(str(root), n_episodes=3, n_frames=N)
    path = os.path.join(root, "meta", "info.json")
    with open(path) as f:
        info = json.load(f)
    for v in info["features"].values():
        if v["dtype"] == "video":
            v["info"] = {**(v.get("info") or {}), "video.codec": codec}
    with open(path, "w") as f:
        json.dump(info, f)
    return root


@pytest.mark.parametrize("said, written", [("av1", "av1"), ("h264", "h264"), ("hevc", "h264")])
def test_an_export_keeps_av1_and_says_what_it_wrote(tmp_path, said, written):
    src = load(_source(tmp_path / "src", said))
    export_lerobot_v3(src, str(tmp_path / "out"), keep_episodes=[0, 2])
    with open(tmp_path / "out" / "meta" / "info.json") as f:
        info = json.load(f)
    videos = {k: v for k, v in info["features"].items() if v["dtype"] == "video"}
    assert videos
    for camera, v in videos.items():
        assert v["info"]["video.codec"] == written
        (path,) = glob.glob(str(tmp_path / "out" / "videos" / camera / "*" / "*.mp4"))
        with av.open(path) as c:
            assert c.streams.video[0].codec_context.name in ({"av1", "libdav1d", "libaom-av1"} if written == "av1" else {"h264"})
            shown = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
        assert len(shown) == 2 * N
        with av.open(glob.glob(str(tmp_path / "src" / "videos" / "*" / camera / "*2.mp4"))[0]) as c:
            first = next(c.decode(video=0)).to_ndarray(format="rgb24")
        h, w = shown[N].shape[:2]
        assert np.abs(shown[N].astype(int) - first[:h, :w].astype(int)).mean() < 8       # episode 2 starts at picture N


@pytest.mark.parametrize("export_first", [True, False])
def test_lerobot_merges_an_export_with_a_new_recording(tmp_path, export_first):
    pytest.importorskip("lerobot")
    from lerobot.datasets import dataset_tools
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    names, camera = [f"j{k}.pos" for k in range(6)], "observation.images.top"

    def record(root, episodes, seed):
        ds = LeRobotDataset.create("me/recorded", fps=30, root=root, robot_type="so101_follower", features={
            "observation.state": {"dtype": "float32", "shape": (6,), "names": names},
            "action": {"dtype": "float32", "shape": (6,), "names": names},
            camera: {"dtype": "video", "shape": (96, 128, 3), "names": ["height", "width", "channels"]}})
        picture = np.random.default_rng(seed).integers(0, 255, (96, 128, 3), dtype=np.uint8)
        for _ in range(episodes):
            for i in range(12):
                s = np.sin(0.3 * i + np.arange(6)).astype(np.float32)
                ds.add_frame({"observation.state": s, "action": s, camera: np.roll(picture, 3 * i, axis=1), "task": "pick"})
            ds.save_episode(parallel_encoding=False)
        ds.finalize()
        return root

    old, new = record(tmp_path / "old", 3, 0), record(tmp_path / "new", 2, 1)
    export_lerobot_v3(load(str(old)), str(tmp_path / "clean"), keep_episodes=[0, 2])
    parts = [LeRobotDataset("me/clean", root=tmp_path / "clean"), LeRobotDataset("me/new", root=new)]
    merged = dataset_tools.merge_datasets(parts if export_first else parts[::-1], output_repo_id="me/all",
                                          output_dir=tmp_path / "all")
    assert merged.meta.total_episodes == 4
