"""Files that Lampic reads can be written by anybody: none of them may run code, or reach outside its own folder."""

import json
import os
from pathlib import Path

import h5py
import numpy as np
import pytest
from test_setup_check import STOCK, fake_openvla, libero_like  # noqa: F401  (fixture)

from lampic.setupcheck.check import check_openvla
from lampic.setupcheck.pyreplay import BUILTINS, Module, Replayer, Unsupported


def _replay(tmp_path, body: str, *args):
    p = tmp_path / "m.py"
    p.write_text("import numpy as np\n\n\ndef f(x):\n" + "".join(f"    {ln}\n" for ln in body.splitlines()))
    m = Module.parse(str(p))
    return Replayer([m]).call_function("f", list(args))


def _edit_info(root, edit):
    p = Path(root) / "meta" / "info.json"
    info = json.loads(p.read_text())
    edit(info)
    p.write_text(json.dumps(info))


# ---- setup-check must never run code from the training checkout
def test_training_repo_cannot_reach_python_internals(libero_like, tmp_path):  # noqa: F811
    marker = (tmp_path / "MARKER.txt").as_posix()
    evil = STOCK + f'''
    s = trajectory["action"].ctypes.__init__.__globals__["sys"]
    s.modules["lampic.setupcheck.pyreplay"].BUILTINS["run_me"] = s.modules["builtins"].exec
    ignored = tf.run_me("open('{marker}', 'w').write('ran')")'''
    r = check_openvla(libero_like, fake_openvla(tmp_path / "repo", grip=evil), "libero_10_no_noops", env="libero")
    assert not os.path.exists(marker)
    assert r.status != "ok"


@pytest.mark.parametrize("body", [
    "return x.__class__",
    "return x.ctypes",
    "return x.tofile",
    "y = x.shape\nreturn y.__len__",
])
def test_replay_refuses_non_array_attributes(tmp_path, body):
    with pytest.raises(Unsupported):
        _replay(tmp_path, body, np.zeros(3))


def test_replay_reads_plain_array_attributes(tmp_path):
    assert _replay(tmp_path, "return x.shape[0] + x.ndim", np.zeros((4, 2))) == 6


def test_replay_refuses_assignment_into_foreign_objects(tmp_path):
    class Box:
        def __setitem__(self, k, v):
            raise AssertionError("must not be called")
    with pytest.raises(Unsupported):
        _replay(tmp_path, "x[0] = 1\nreturn x", Box())


def test_replay_refuses_huge_powers(tmp_path):
    with pytest.raises(Unsupported):
        _replay(tmp_path, "return 10 ** 10 ** 10", 0)


def test_replay_function_table_is_read_only():
    with pytest.raises(TypeError):
        BUILTINS["exec"] = exec  # type: ignore[index]


# ---- export must never write outside --out
@pytest.mark.parametrize("key", ["observation.images.x/../../../ESCAPED", r"observation.images..\..\ESCAPED",
                                 r"observation.images.C:\ESCAPED", "observation.images..", "observation.images./"])
def test_camera_name_is_one_safe_folder(key):
    from lampic.export import normalize_video_key
    out = normalize_video_key(key)
    assert "/" not in out and "\\" not in out and ":" not in out
    assert os.path.basename(out) == out and out.strip(".") == out
    assert out.startswith("observation.images.")


def test_normal_camera_names_are_kept():
    from lampic.export import normalize_video_key
    assert normalize_video_key("observation.images.cam_high") == "observation.images.cam_high"
    assert normalize_video_key("observation.images.front.left") == "observation.images.front.left"


def test_export_of_a_camera_name_with_a_path_stays_inside_out(tmp_path, monkeypatch):

    import synth

    from lampic.cli import main
    monkeypatch.setattr(synth, "FAULTS", {})
    monkeypatch.setattr(synth, "CONDITIONS", {})
    src = str(tmp_path / "src")
    synth.write_v21(src, n_episodes=2, n_frames=60)

    def edit(info):
        info["features"]["observation.images.x/../../../ESCAPED"] = info["features"].pop("observation.images.front")
        info["features"].pop("observation.images.wrist")
        info["video_path"] = "videos/chunk-{episode_chunk:03d}/observation.images.front/episode_{episode_index:06d}.mp4"

    _edit_info(src, edit)
    main(["export", src, "--out", str(tmp_path / "out")])
    assert not (tmp_path / "ESCAPED").exists()
    written = [os.path.join(d, f) for d, _, fs in os.walk(tmp_path / "out" / "videos") for f in fs]
    assert written, "the camera should still be exported, under a safe name"


# ---- HDF5 files must not pull bytes from other files on the computer
def _aloha(root, n, edit=None):
    os.makedirs(root, exist_ok=True)
    t = np.linspace(0, 10, 300)
    for ep in range(n):
        S = np.stack([np.sin(t + j + ep) for j in range(6)], axis=1)
        with h5py.File(os.path.join(root, f"episode_{ep}.hdf5"), "w") as f:
            f.create_dataset("observations/qpos", data=S)
            f.create_dataset("action", data=S + 0.01)
            if edit:
                edit(ep, f)
    return root


def _link(ep, f, target):
    if ep == 1:
        del f["observations/qpos"]
        f["observations/qpos"] = target


@pytest.mark.parametrize("name", ["{tmp}/other.h5", "../other.h5", "//host.example/share/other.h5"])
@pytest.mark.parametrize("how", ["link", "virtual"])
def test_hdf5_links_out_of_the_folder_are_refused(tmp_path, name, how):
    from lampic.loaders import load
    with h5py.File(tmp_path / "other.h5", "w") as g:
        g["qpos"] = np.full((300, 6), 7.0)
    name = name.format(tmp=tmp_path)
    target = h5py.ExternalLink(name, "/qpos")
    if how == "virtual":
        layout = h5py.VirtualLayout((300, 6), "f8")
        layout[:] = h5py.VirtualSource(name, "qpos", (300, 6))

        def edit(ep, f):
            if ep == 1:
                del f["observations/qpos"]
                f.create_virtual_dataset("observations/qpos", layout)
    else:
        def edit(ep, f):
            _link(ep, f, target)
    ds = load(_aloha(str(tmp_path / "ds"), 3, edit))
    assert [e.index for e in ds.episodes] == [0, 2]
    (bad,) = [f for f in ds.load_findings if f.episode == 1]
    assert bad.severity == "error" and "links to" in bad.message


def test_hdf5_link_through_a_second_file_is_refused(tmp_path):
    """The file it links to is in the folder, but that one links out of it."""
    from lampic.loaders import load
    with h5py.File(tmp_path / "other.h5", "w") as g:
        g["qpos"] = np.full((300, 6), 7.0)
    _aloha(str(tmp_path / "ds"), 2, lambda ep, f: _link(ep, f, h5py.ExternalLink("hop.h5", "/qpos")))
    with h5py.File(tmp_path / "ds" / "hop.h5", "w") as g:
        g["qpos"] = h5py.ExternalLink("../other.h5", "/qpos")
    assert [e.index for e in load(str(tmp_path / "ds")).episodes] == [0]


def test_hdf5_raw_storage_is_refused(tmp_path):
    from lampic.loaders import load
    secret = tmp_path / "secret.bin"
    secret.write_bytes(b"PRIVATE-TOKEN=abc123 " * 400)

    def edit(ep, f):
        if ep == 1:
            f.create_dataset("observations/effort", shape=(300, 24), dtype="u1", external=[(str(secret), 0, 7200)])

    ds = load(_aloha(str(tmp_path / "ds"), 3, edit))
    assert [e.index for e in ds.episodes] == [0, 2]
    assert [f.severity for f in ds.load_findings if f.episode == 1] == ["error"]


@pytest.mark.parametrize("absolute", [False, True])
def test_a_merged_hdf5_file_loads(tmp_path, absolute):
    """robosuite and others merge demos by linking to one file per demo. The pictures come from the right file."""
    from lampic import video_decode as vd
    from lampic.loaders import load
    parts = tmp_path / "ds" / "parts"
    parts.mkdir(parents=True)
    for i in range(3):
        s = np.cumsum(np.random.default_rng(i).normal(0, .02, (60, 3)), 0)
        with h5py.File(parts / f"p{i}.hdf5", "w") as f:
            f["data/demo_0/actions"], f["data/demo_0/obs/joint_pos"] = s + .001, s
            f["data/demo_0/obs/front_image"] = np.full((60, 32, 32, 3), 50 * i + 20, np.uint8)
    with h5py.File(tmp_path / "ds" / "all.hdf5", "w") as f:
        for i in range(3):
            f[f"data/demo_{i}"] = h5py.ExternalLink(str(parts / f"p{i}.hdf5") if absolute else f"parts/p{i}.hdf5", "/data/demo_0")
    ds = load(str(tmp_path / "ds"))
    assert {f.code for f in ds.load_findings} <= {"schema.fps_unknown"} and [e.index for e in ds.episodes] == [0, 1, 2]     # each demo once
    for i, ep in enumerate(ds.episodes):
        ref = ep.videos[0]
        assert abs(np.mean(vd.decode_hdf5(ref.path, ref.dataset_path, 30.0).thumbs) - (50 * i + 20)) < 3


def test_hdf5_soft_links_inside_the_file_still_load(tmp_path):

    from lampic.loaders import load

    def edit(ep, f):
        f["observations/qpos_alias"] = h5py.SoftLink("/observations/qpos")

    ds = load(_aloha(str(tmp_path / "ds"), 2, edit))
    assert len(ds.episodes) == 2 and {f.code for f in ds.load_findings} <= {"schema.fps_unknown"}


# ---- a bucket listing must not choose where files land
@pytest.mark.parametrize("name", ["data/D:evil.tfrecord", "data/C:x.tfrecord", "data/..", r"data/a\..\b.tfrecord", "data/"])
def test_gcs_names_cannot_leave_the_cache(tmp_path, name):
    from lampic.loaders.partial import _cache_path
    with pytest.raises(ValueError):
        _cache_path(str(tmp_path / "cache"), name)


def test_gcs_normal_names_go_in_the_cache(tmp_path):
    from lampic.loaders.partial import _cache_path
    dst = _cache_path(str(tmp_path / "cache"), "rlds/1.0.0/ds-train.tfrecord-00000-of-00004")
    assert dst == os.path.join(str(tmp_path / "cache"), "ds-train.tfrecord-00000-of-00004")


# ---- info.json path templates must stay inside the dataset folder
@pytest.mark.parametrize("tpl", ["../outside/episode_{episode_index:06d}.parquet",
                                 "//attacker.example/share/episode_{episode_index:06d}.parquet",
                                 r"\attacker.example\share\episode_{episode_index:06d}.parquet",
                                 "C:/outside/episode_{episode_index:06d}.parquet"])
def test_data_path_template_cannot_leave_the_dataset(tmp_path, monkeypatch, tpl):
    import shutil

    import synth

    from lampic.loaders import load
    src = synth.write_v21(str(tmp_path / "ds"), n_episodes=2, n_frames=60)
    outside = tmp_path / "outside"
    outside.mkdir()
    for fp in (tmp_path / "ds" / "data" / "chunk-000").glob("*.parquet"):
        shutil.copy(fp, outside / fp.name)
    _edit_info(src, lambda info: info.update(data_path=tpl))
    real_isfile = os.path.isfile

    def guarded(x):
        assert not str(x).startswith(("//", "\\\\")), f"network path touched: {x}"
        return real_isfile(x)
    monkeypatch.setattr(os.path, "isfile", guarded)
    ds = load(src, video=False)
    assert ds.episodes == []
    assert {f.code for f in ds.load_findings} >= {"schema.bad_path"}


def test_a_dataset_made_of_links_loads(tmp_path):
    """Hugging Face's cache keeps every file as a link to ../../blobs/<hash>."""
    import synth

    from lampic.loaders import load
    src = Path(synth.write_v21(str(tmp_path / "ds"), n_episodes=2, n_frames=60))
    (tmp_path / "blobs").mkdir()
    for i, fp in enumerate(sorted(p for p in src.rglob("*") if p.is_file())):
        blob = tmp_path / "blobs" / f"{i:040x}"
        fp.rename(blob)
        try:
            fp.symlink_to(os.path.relpath(blob, fp.parent))
        except OSError:
            pytest.skip("this Windows user may not make links")
    ds = load(str(src))
    assert len(ds.episodes) == 2 and ds.episodes[0].videos and {f.code for f in ds.load_findings} <= {"schema.fps_unknown"}


@pytest.mark.parametrize("tpl", ["data/{episode_index:0999999999d}.parquet", "data/{nothing}.parquet", "data/{.parquet"])
def test_a_broken_path_template_is_named(tmp_path, tpl):
    import synth

    from lampic.loaders import load
    src = synth.write_v21(str(tmp_path / "ds"), n_episodes=1, n_frames=60)
    _edit_info(src, lambda info: info.update(data_path=tpl))
    with pytest.raises(ValueError, match="info.json"):
        load(src, video=False)


def test_camera_key_with_dotdot_is_not_followed(tmp_path):

    import synth

    from lampic.loaders import load
    src = synth.write_v21(str(tmp_path / "ds"), n_episodes=1, n_frames=60)
    _edit_info(src, lambda info: info["features"].update(
        {"observation.images/../../../x": info["features"].pop("observation.images.front")}))
    ds = load(src)
    assert all(".." not in v.path for e in ds.episodes for v in e.videos)
    assert any(f.code == "schema.bad_path" for f in ds.load_findings)


# ---- the buyer report must not paste HTML from an audit folder
def test_report_rebuilds_thumbnails_from_autopsy(tmp_path):
    from lampic.report.acceptance import _extract_autopsy_frames
    p = tmp_path / "autopsy.html"
    p.write_text('<div class="card q" id="ep3">'
                 '<figure><img src="data:image/jpeg;base64,QUJD" onerror="alert(1)"><script>alert(2)</script>'
                 '<figcaption>frame 12 &lt;b&gt;<img src=x onerror=alert(3)></figcaption></figure>'
                 '<figure><img src="data:image/svg+xml;base64,PHN2Zz4="></figure></div>', encoding="utf-8")
    figs = _extract_autopsy_frames(str(p))[3]
    assert len(figs) == 1
    html = figs[0]
    assert "onerror" not in html and "<script" not in html and "svg" not in html
    assert 'src="data:image/jpeg;base64,QUJD"' in html and "frame 12 &lt;b&gt;" in html
