"""Regressions for multi-dataset audits and partial camera coverage."""

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import h5py
import numpy as np
import pytest
from huggingface_hub import HfApi

from lampic import cli
from lampic.engine import run_audit
from lampic.report.quarantine import build
from lampic.schema import Dataset, Episode, VideoRef


def test_hub_sweep(tmp_path, monkeypatch, capsys):
    from lampic import loaders

    def files(self, repo, **kwargs):
        assert repo == "org/pack" and kwargs["revision"] == "pinned"
        return ["b/c/meta/info.json", "a/meta/info.json", "a/meta/info.json",
                "r/features.json", "r/train-train.tfrecord-00000-of-00001"]

    def info(*args, **kwargs):
        paths = files(*args, **kwargs) + ["bag/take.mcap", "h/1.hdf5"]
        return SimpleNamespace(siblings=[SimpleNamespace(rfilename=f) for f in paths])

    monkeypatch.setattr(HfApi, "dataset_info", info)
    seen = []

    def resolve(src, **kwargs):
        seen.append(src)
        assert kwargs["revision"] == "pinned" and kwargs["max_episodes"] == 2
        if src.endswith("/b/c"):
            raise ValueError("bad dataset")
        return src

    monkeypatch.setattr(loaders, "resolve", resolve)
    monkeypatch.setattr(loaders, "load", lambda *a, **kw: dataset())
    rc = cli.main(["audit", "org/pack", "--revision", "pinned", "--max-episodes", "2",
                   "--json", "--no-video", "--out", str(tmp_path)])
    assert rc == 2
    assert seen == ["hf://org/pack/a", "hf://org/pack/b/c", "hf://org/pack/bag", "hf://org/pack/h", "hf://org/pack/r"]
    totals = json.loads(capsys.readouterr().out)["totals"]
    assert totals["datasets"] == 5 and totals["errors"] == 1
    assert len(list(tmp_path.glob("*/quarantine.json"))) == 4


def dataset():
    rng = np.random.default_rng(42)
    t = np.arange(100) / 20
    eps = []
    for i in range(5):
        state = rng.normal(size=(len(t), 6)).cumsum(axis=0)
        eps.append(Episode(i, 20, t, None, {"observation.state": state, "action": state.copy()}, {}, []))
    return Dataset("", "mcap", "", 20, eps)


@pytest.mark.parametrize("kind", ["frames", "hdf5", "padded"])
def test_screen_and_coverage(kind, tmp_path):
    ds = dataset()
    rng = np.random.default_rng(24)
    for ep in ds.episodes:
        frames = rng.integers(0, 256, (100, 60, 80, 3), dtype=np.uint8)
        if ep.index == 1:
            frames[20:60] = 0
        if ep.index == 3:
            frames[20:60] = frames[19]
        if kind == "frames":
            encoded = [(t, cv2.imencode(".jpg", f)[1].tobytes()) for t, f in zip(ep.t, frames, strict=True)]
            ref = VideoRef("front", "frames", frames=encoded)
        else:
            ds.fmt = "hdf5"
            path = str(tmp_path / f"{ep.index}.h5")
            ref = VideoRef("front", "hdf5", path=path, dataset_path="/rgb", timestamps=ep.t)
            if kind == "padded":
                images = [cv2.imencode(".jpg", f)[1] for f in frames]
                ref.compress_len = np.array(list(map(len, images)))
                frames = np.zeros((100, ref.compress_len.max()), np.uint8)
                for row, image in zip(frames, images, strict=True):
                    row[:len(image)] = image
            with h5py.File(path, "w") as f:
                f["rgb"] = frames
        ep.videos = [ref]
    result = run_audit(ds, workers=1, video_episodes=2)
    assert result.screen_hits == {1, 3}
    assert {(1, "video.black"), (3, "video.frozen")} <= {(f.episode, f.code) for f in result.findings}
    doc = build(result, "sample")
    assert "video" not in doc["not_checked"]["1"]
    assert {"lag", "video.cross_episode"} <= set(doc["not_checked"]["1"])
    assert {"video", "lag"} <= set(doc["not_checked"]["2"])
    assert set(doc["episodes"]) == {str(i) for i in result.quarantined + result.warned}
    off = build(run_audit(ds, video=False), "off")
    assert all("video" in skips for skips in off["not_checked"].values())


def test_droid_114():
    # Public lerobot/droid_1.0.1 @ 71da9dc, exterior_1_left, episode 114, 15 fps.
    # Seven 80x60 grayscale detector inputs from decode_mp4, frames 135 through 141.
    ds = dataset()
    ep = ds.episodes[0]
    ep.index = 114
    ep.fps = ds.fps = 15
    ep.t = np.arange(7) / 15
    ep.signals = {k: v[:7] for k, v in ep.signals.items()}
    gray = cv2.imread(str(Path(__file__).with_name("droid114.png")), cv2.IMREAD_GRAYSCALE)
    frames = [(i / 15, cv2.imencode(".png", g)[1].tobytes()) for i, g in enumerate(np.vsplit(gray, 7))]
    ep.videos = [VideoRef("exterior_1_left", "frames", frames=frames)]
    ds.episodes = [ep]
    out = run_audit(ds, workers=1)
    assert [(f.episode, f.frames[0] + 135) for f in out.findings if f.code == "video.torn_frames"] == [(114, 138)]


@pytest.mark.parametrize(("camera", "jump", "held"), [
    ("leftshoulder_image", False, False),
    ("leftshoulder_image", True, True),
    ("wrist", False, True),
    ("cam_0", False, True),
])
def test_quiet_view(camera, jump, held):
    from lampic.checks.video import check_video
    from lampic.config import Thresholds
    from lampic.context import build_context
    from lampic.schema import VideoFeatures

    ds = dataset()
    ctx = build_context(ds)
    ctx.motion[0] = np.ones(100)
    diff = np.ones(100)
    diff[35:65] = 0.08
    diff[40:60] = 0
    px = np.full(100, 0.03)
    px[35:65] = 0
    if jump:
        px[60] = 0.1
    vf = VideoFeatures(camera=camera, kind="mp4", t=ds.episodes[0].t,
                       luma=np.full(100, 120), luma_std=np.full(100, 40),
                       diff=diff, flow=np.zeros(100), changed_px=px, expected=100)
    findings = check_video(ds, ctx, {0: [vf]}, Thresholds(), {camera: True},
                           {camera: "mounted" if camera == "cam_0" else "fixed"})
    assert any(f.code == "video.frozen" for f in findings) == held
    assert any(f.code == "video.static_view" for f in findings) != held

    # The same quiet transition is expected during slow movement, even if
    # the arm is visible. A long freeze there must still trigger the error.
    ctx.motion[0] = np.zeros(100)
    ctx.busy[0] = np.ones(100, dtype=bool)
    diff[40:65] = 0
    findings = check_video(ds, ctx, {0: [vf]}, Thresholds(), {camera: True}, {camera: "fixed"})
    assert any(f.code == "video.frozen" for f in findings)


@pytest.mark.parametrize("start", [1, 30])
def test_long_freeze_on_fixed_view_stays_held(start):
    # A fixed camera stuck from frame START to the end of the take, while the arm moves, is a
    # frozen stream. Codec blips can split it into pieces with quiet edges. It must stay an error.
    from lampic.checks.video import check_video
    from lampic.config import Thresholds
    from lampic.context import build_context
    from lampic.schema import VideoFeatures

    ds = dataset()
    ctx = build_context(ds)
    ctx.motion[0] = np.ones(100)
    diff = np.full(100, 3.0)
    px = np.full(100, 0.05)
    diff[start:] = 0
    px[start - 1:] = 0
    diff[[50, 75]] = 0.08  # keyframe blips inside the freeze
    vf = VideoFeatures(camera="front", kind="mp4", t=ds.episodes[0].t,
                       luma=np.full(100, 120), luma_std=np.full(100, 40),
                       diff=diff, flow=np.zeros(100), changed_px=px, expected=100)
    findings = check_video(ds, ctx, {0: [vf]}, Thresholds(), {"front": True}, {"front": "fixed"})
    assert any(f.code == "video.frozen" for f in findings)
    assert not any(f.code == "video.static_view" for f in findings)


def test_irregular_clock():
    from lampic.config import Thresholds
    from lampic.engine import _screen_score

    g = np.arange(80 * 60, dtype=np.uint8).reshape(60, 80)
    times = np.array([3., 3.25, 3.5, 3.77, 4.])
    looks = [(3.25, g), (3.75, g)]
    assert _screen_score(looks, "cam", np.ones(5), times, Thresholds()) == 1


def test_huge_collection_asks_for_a_path(monkeypatch):
    from lampic.loaders.partial import MAX_SWEEP, audit_sources

    paths = [f"t{i:04d}/meta/info.json" for i in range(MAX_SWEEP + 1)]
    monkeypatch.setattr(HfApi, "dataset_info", lambda *a, **kw: SimpleNamespace(
        siblings=[SimpleNamespace(rfilename=p) for p in paths]))
    with pytest.raises(ValueError, match="hf://org/pack/t0000"):
        audit_sources("org/pack", None)


def test_explicit_subpath_and_local_folder_bypass_discovery(tmp_path):
    from lampic.loaders.partial import audit_sources

    for src in ("org/pack/task", "hf://datasets/org/pack/task", str(tmp_path)):
        assert audit_sources(src, None) == [src]


def test_missing_signals_and_load_error():
    from lampic.schema import ERROR, Finding

    ds = dataset()
    del ds.episodes[2].signals["action"]
    ds.load_findings.append(Finding("schema", "schema.missing_file", ERROR, "missing", episode=8))
    doc = build(run_audit(ds, video=False), "sample")
    assert "sign" in doc["not_checked"]["2"]
    assert set(doc["not_checked"]["8"]) == set(doc["summary"]["checks"])


def test_hub_nested_raw_files(monkeypatch, tmp_path):
    from huggingface_hub.utils import EntryNotFoundError

    from lampic.loaders import partial

    def no_meta(*a, **kw):
        raise EntryNotFoundError("no info")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", no_meta)
    paths = ["task/episode_10.h5", "task/episode_2.h5", "task/nested/other.h5"]
    monkeypatch.setattr(HfApi, "list_repo_tree", lambda *a, **kw: [SimpleNamespace(path=p, size=5) for p in paths])
    fetched = []
    (tmp_path / "task").mkdir()
    monkeypatch.setattr(partial, "_fetch", lambda repo, files, local, rev: fetched.extend(files))
    path = partial.partial_download("org/pack", str(tmp_path), "rev", [1], None, sub="task")
    assert fetched == ["task/episode_10.h5"]
    assert json.loads((Path(path) / partial.EPISODE_MAP_MARK).read_text()) == {"episode_10.h5": 1}
