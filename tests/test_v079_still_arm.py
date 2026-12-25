"""An arm whose joints read the same for a whole episode, and the wrist camera that tells if it really stood still."""
import dataclasses

import av
import numpy as np
import pytest
import synth
from test_false_alarms import _two_arms
from test_v057 import _two_arm_eps

from lampic.checks import integrity
from lampic.engine import _look_job, run_audit
from lampic.report import html_report, quarantine
from lampic.schema import VideoRef

CAMS = ("observation.images.cam_left_wrist_rgb", "observation.images.cam_right_wrist_rgb")


def _films(tmp_path):
    """Two films of 8 s: a camera that rides on a moving arm, and one on an arm that rests."""
    rng = np.random.default_rng(0)
    big = (rng.random((40, 60, 3)) * 255).astype(np.uint8).repeat(8, 0).repeat(8, 1)
    moves = [big[2 * (i // 4):][:120, 3 * (i // 4):][:, :160] for i in range(240)]
    rests = [moves[0].copy() for _ in moves]
    for i, f in enumerate(rests):
        f[60:, :50] = moves[i][60:, :50]        # the other arm works in a corner of the picture
    out = {}
    for name, frames in (("moves", moves), ("rests", rests)):
        out[name] = str(tmp_path / f"{name}.mp4")
        synth.write_mp4(out[name], frames)
    return out


def _frames(path):
    with av.open(path) as c:
        yield from (f.to_ndarray(format="rgb24") for f in c.decode(video=0))


def _filmed(ds, films, left):
    """The two wrist cameras: LEFT gives the film of the left one in each episode, the right one always moves."""
    for e in ds.episodes:
        e.videos = [VideoRef(key=k, kind="mp4", path=films[f], from_ts=0.0, to_ts=8.0)
                    for k, f in zip(CAMS, (left(e.index), "moves"), strict=True)]
    return dataclasses.replace(ds, features={k: {"dtype": "video"} for k in CAMS})


def _found(res, code):
    return [f for f in res.findings if f.code == code]


def test_the_default_run_looks_at_the_wrist_camera_of_every_arm_that_stands_still(tmp_path):
    ds = _filmed(_two_arms(), _films(tmp_path), lambda i: "moves" if i in (1, 4) else "rests")
    res = run_audit(ds, video_episodes=1, workers=1)
    assert [f.episode for f in _found(res, "integrity.arm_stopped_updating")] == [1, 4]
    assert not _found(res, "integrity.arm_parked") and not _found(res, "integrity.arm_frozen")


def test_a_sample_holds_the_same_episodes_as_every_picture(tmp_path):
    ds = _filmed(_two_arms(), _films(tmp_path), lambda i: "moves" if i in (1, 4) else "rests")
    few, all_ = (run_audit(ds, video_episodes=n, workers=1) for n in (1, None))
    held = [[(f.episode, f.camera) for f in _found(r, "integrity.arm_stopped_updating")] for r in (few, all_)]
    assert held[0] == held[1] == [(1, CAMS[0]), (4, CAMS[0])]


def test_the_report_shows_an_episode_that_only_got_a_quick_look(tmp_path):
    ds = _filmed(_two_arms(), _films(tmp_path), lambda i: "moves" if i == 1 else "rests")
    res = run_audit(ds, video_episodes=1, workers=1)
    assert 1 not in res.videos
    doc = quarantine.write(res, str(tmp_path / "quarantine.json"), "mem")
    html_report.write(res, doc, str(tmp_path / "autopsy.html"))
    assert doc["quarantine_episodes"] == [1]
    assert CAMS[0] in (tmp_path / "autopsy.html").read_text(encoding="utf-8")


def test_a_film_that_breaks_off_does_not_say_that_the_arm_rested(tmp_path):
    short = {k: str(tmp_path / f"{k}_short.mp4") for k in ("moves", "rests")}
    for name, path in _films(tmp_path).items():
        synth.write_mp4(short[name], [f for f, _ in zip(_frames(path), range(75), strict=False)])     # 2.5 of the 8 s
    def moved(name, seconds):
        return integrity._arm_moved([_look_job((VideoRef(key=CAMS[0], kind="mp4", path=short[name], from_ts=0.0, to_ts=8.0), 30.0))], seconds)
    assert moved("rests", 8.0) is None
    assert moved("rests", 2.5)[1] < 0.5
    assert moved("moves", 8.0)[1] >= 0.85       # it moved, whatever comes after


@pytest.mark.parametrize("made", [_two_arms, lambda: _two_arms(noise=1e-3)])
def test_no_video_says_that_nobody_looked_and_names_every_episode(made):
    ds = dataclasses.replace(made(), features={k: {"dtype": "video"} for k in CAMS})
    res = run_audit(ds, video=False)
    warned = [f for f in res.findings if f.code in ("integrity.arm_parked", "integrity.arm_frozen")]
    assert warned and all(f.severity == "warn" for f in warned)
    text = " ".join(f.message for f in warned)
    assert "0-5" in text or [f.episode for f in warned] == list(range(6))
    assert CAMS[0] in text and CAMS[1] not in text and "--no-video" in text


def test_episodes_are_listed_with_their_gaps():
    ds = _two_arms()
    right = _two_arms(left_command=True).episodes[3]
    right.signals["observation.state"][:, :4] += np.sin(np.arange(240) / 20)[:, None]
    ds.episodes[3] = right
    ds = dataclasses.replace(ds, features={k: {"dtype": "video"} for k in CAMS})
    (f,) = _found(run_audit(ds, video=False), "integrity.arm_parked")
    assert "0-2, 4-5" in f.message


def test_without_a_wrist_camera_a_parked_arm_stays_a_note():
    ds = dataclasses.replace(_two_arms(), features={"observation.images.cam_head_rgb": {"dtype": "video"},
                                                    CAMS[1]: {"dtype": "video"}})
    (f,) = _found(run_audit(ds, video=False), "integrity.arm_parked")
    assert f.severity == "info" and "0-5" in f.message


def test_an_unread_wrist_camera_is_not_a_camera_that_nobody_moved(tmp_path):
    films = _films(tmp_path)
    ds = _filmed(_two_arms(), films, lambda i: "rests")
    for e in ds.episodes[1:]:
        e.videos[0] = dataclasses.replace(e.videos[0], path=str(tmp_path / "gone.mp4"))
    res = run_audit(ds, video_episodes=1, workers=1)
    (f,) = _found(res, "integrity.arm_parked")
    assert f.severity == "warn" and "1-5" in f.message


def test_one_still_arm_alone_is_looked_at_too(tmp_path):
    ds = _filmed(_two_arm_eps(n_eps=6, frozen=(3,)), _films(tmp_path), lambda i: "moves")
    for e in ds.episodes:
        e.videos = e.videos[::-1]
    res = run_audit(ds, video_episodes=1, workers=1)
    assert [(f.episode, f.camera) for f in _found(res, "integrity.arm_stopped_updating")] == [(3, CAMS[1])]


def test_still_arms_are_found_from_the_joints():
    assert integrity.still_arms(_two_arms()).keys() == set(range(6))
    assert not integrity.still_arms(_two_arm_eps(noise_parked=(0, 1)))
