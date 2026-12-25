"""Wrist cameras of a two-arm robot in a set where now one arm does the task and now the other."""
import numpy as np
import pytest
from test_v057 import _two_arm_eps

from lampic.checks.video import check_camera_swap
from lampic.schema import VideoFeatures

LEFT, RIGHT = "observation.images.cam_left_wrist", "observation.images.cam_right_wrist"
OBJECT, TABLE = np.full((12, 16, 3), 40.0), np.full((12, 16, 3), 200.0)


def _view(camera, works, noise):
    img = (OBJECT if works else TABLE) + noise
    z = np.zeros(3)
    return VideoFeatures(camera, "mp4", z, z, z, z, z, None, mean_img=img, changing=0.95 if works else 0.1)


def _set(right_works, swapped=(), both=()):
    """Ten episodes. The left arm works, except in RIGHT_WORKS. SWAPPED: the two videos sit under each other's key."""
    rng = np.random.default_rng(0)
    ds = _two_arm_eps(10)
    videos = {}
    for e in ds.episodes:
        n = [str(x) for x in e.names["observation.state"]]
        busy = "right" if e.index in right_works else "left"
        t = np.linspace(0, 6, len(e.t))
        for j, name in enumerate(n):
            moves = name.startswith(busy) or e.index in both
            e.signals["observation.state"][:, j] = np.sin(t + j) if moves else 0.3
        a, b = busy == "left" or e.index in both, busy == "right" or e.index in both
        if e.index in swapped:
            a, b = b, a
        videos[e.index] = [_view(LEFT, a, rng.normal(0, 2, OBJECT.shape)), _view(RIGHT, b, rng.normal(0, 2, OBJECT.shape))]
    return ds, videos


def _held(ds, videos):
    return sorted({f.episode for f in check_camera_swap(videos, ds=ds)})


@pytest.mark.parametrize("right_works", [(1, 4), (0, 3, 5, 9), (7,)])
def test_the_other_arm_doing_the_task_is_no_swap(right_works):
    assert _held(*_set(right_works)) == []


def test_a_swap_is_found_beside_episodes_of_the_other_arm():
    assert _held(*_set((1, 4), swapped=(6,))) == [6]


def test_a_swap_is_found_when_one_arm_does_everything():
    assert _held(*_set((), swapped=(2, 8))) == [2, 8]


def test_without_joints_the_pictures_decide():
    ds, videos = _set((1, 4))
    assert sorted({f.episode for f in check_camera_swap(videos)}) == [1, 4]
    for e in ds.episodes:
        e.signals.clear()
    assert _held(ds, videos) == [1, 4]
