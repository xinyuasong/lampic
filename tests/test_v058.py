"""0.5.8: say loudly when camera checks cannot run, and screen every episode for short camera faults."""

import os
import sys

import av
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
import synth  # noqa: E402

from lampic import cli  # noqa: E402
from lampic.engine import run_audit  # noqa: E402
from lampic.loaders import load  # noqa: E402


def _frames(path):
    with av.open(path) as c:
        return [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]


@pytest.fixture(scope="module")
def faulty(tmp_path_factory):
    """12 clean 8 s episodes; front camera of episode 7 frozen for 2 s, of episode 9 black for 1.5 s.
    Neither is in the evenly spread video sample of 2."""
    mp = pytest.MonkeyPatch()
    mp.setattr(synth, "FAULTS", {})
    mp.setattr(synth, "CONDITIONS", {})
    root = synth.write_v21(str(tmp_path_factory.mktemp("ds") / "short_cam"), n_episodes=12, seed=5, n_frames=240)
    mp.undo()
    vdir = os.path.join(root, "videos", "chunk-000", "observation.images.front")
    p7 = os.path.join(vdir, "episode_000007.mp4")
    fr = _frames(p7)
    for k in range(100, 160):
        fr[k] = fr[99]
    synth.write_mp4(p7, fr)
    p9 = os.path.join(vdir, "episode_000009.mp4")
    fr = _frames(p9)
    for k in range(60, 105):
        fr[k] = np.zeros_like(fr[k])
    synth.write_mp4(p9, fr)
    return root


def test_screen_sends_short_camera_faults_to_full_decode(faulty):
    res = run_audit(load(faulty), workers=1, video_episodes=2)
    codes = {(f.episode, f.code) for f in res.findings}
    assert (7, "video.frozen") in codes, sorted(c for c in codes if c[0] == 7)
    assert (9, "video.black") in codes, sorted(c for c in codes if c[0] == 9)
    assert {7, 9} <= set(res.quarantined)
    assert set(res.quarantined) <= {7, 9}, res.quarantined
    sampled = [f for f in res.findings if f.code == "video.sampled"][0]
    assert "quick look" in sampled.message


def test_screen_adds_nothing_on_clean_episodes(tmp_path, monkeypatch):
    monkeypatch.setattr(synth, "FAULTS", {})
    monkeypatch.setattr(synth, "CONDITIONS", {})
    root = synth.write_v21(str(tmp_path / "clean"), n_episodes=8, seed=6, n_frames=150)
    res = run_audit(load(root), workers=1, video_episodes=2)
    sampled = [f for f in res.findings if f.code == "video.sampled"][0]
    assert "quick look" not in sampled.message, sampled.message
    assert not res.quarantined


def test_missing_video_extra_is_loud(faulty, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_have_video", lambda: False)
    out = str(tmp_path / "audit")
    rc = cli.main(["audit", faulty, "--out", out])
    text = capsys.readouterr()
    assert rc == 0, text.out
    assert "WARNING camera checks will not run" in text.err
    head = [ln for ln in text.out.splitlines() if ln.startswith(("PASS", "FAIL"))][0]
    assert head.startswith("PASS"), head
    assert "CAMERAS NOT CHECKED" in text.out
    assert text.out.rstrip().endswith('pip install "lampic[video]"')
    import json
    with open(os.path.join(out, "quarantine.json")) as f:
        doc = json.load(f)
    nc = [f for f in doc["dataset_findings"] if f["code"] == "video.not_checked"]
    assert nc and nc[0]["severity"] == "warn" and "2 cameras" in nc[0]["message"]
    assert doc["summary"]["checks"]["video"]["ran"] is False


def test_missing_video_extra_fails_with_fail_on_warn(faulty):
    res = run_audit(load(faulty, video=False), workers=1, video=False, video_missing_extra=True)
    nc = [f for f in res.findings if f.code == "video.not_checked"]
    assert len(nc) == 1
    res.findings = nc                     # on its own, the warning fails --fail-on warn only
    assert res.failed("warn") and not res.failed("error")
    quiet = run_audit(load(faulty, video=False), workers=1, video=False)
    assert not [f for f in quiet.findings if f.code == "video.not_checked"]


def test_no_video_flag_stays_quiet(faulty, tmp_path, capsys):
    rc = cli.main(["audit", faulty, "--out", str(tmp_path / "a"), "--no-video"])
    text = capsys.readouterr()
    assert rc == 0
    assert "NOT checked" not in text.out


def test_export_stops_without_video_extra(faulty, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_have_video", lambda: False)
    rc = cli.main(["export", faulty, "--out", str(tmp_path / "copy")])
    assert rc == 2
    assert 'pip install "lampic[video]"' in capsys.readouterr().err
    assert not os.path.exists(os.path.join(tmp_path, "copy", "meta"))


@pytest.mark.parametrize("gop", [2, 250])
def test_looks_every_half_second_on_long_episodes(tmp_path, gop):
    """A 90 s clip gets a look about every 0.5 s whether key frames are close (seek) or far apart
    (decode straight through), and a 2 s freeze in the middle is seen by two looks in a row."""
    from fractions import Fraction

    from lampic import video_decode as vd
    fps, n = 30, 90 * 30
    path = str(tmp_path / f"g{gop}.mp4")
    c = av.open(path, "w")
    st = c.add_stream("libx264", rate=fps)
    st.width, st.height, st.pix_fmt = 160, 120, "yuv420p"
    st.options = {"crf": "23", "g": str(gop)}
    rng = np.random.default_rng(0)
    still = rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)
    for i in range(n):
        fr = still if 1500 <= i < 1560 else np.roll(still, i, axis=1)
        vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(fr), format="rgb24")
        vf.pts, vf.time_base = i, Fraction(1, fps)
        for p in st.encode(vf):
            c.mux(p)
    for p in st.encode():
        c.mux(p)
    c.close()
    looks = list(vd.looks_mp4(path, 0.0, n / fps))
    t = np.array([x[0] for x in looks])
    assert 170 <= len(looks) <= 181, len(looks)
    assert np.all(np.diff(t) > 0) and np.max(np.diff(t)) < 0.6
    same = [k for k in range(1, len(looks))
            if np.abs(looks[k][1].astype(np.int16) - looks[k - 1][1]).mean() <= 0.1]
    assert same and all(50.0 <= t[k] <= 52.1 for k in same), [t[k] for k in same]
