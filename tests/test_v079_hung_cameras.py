"""A camera that hangs shows one picture while the robot moves. A video that compresses that picture again and again makes
it shimmer, so it isn't an exact repeat. And a camera that is slower than the rows repeats pictures all the time."""
import cv2
import numpy as np
import pytest

from lampic.engine import run_audit
from lampic.live.supervisor import format_one_line
from lampic.schema import Dataset, Episode, VideoRef
from lampic.video_decode import same_since

S = "observation.state"
FPS, N = 20, 160
ROOM = cv2.GaussianBlur(np.random.default_rng(0).integers(0, 255, (120, 160)).astype(np.uint8), (0, 0), 6)


def film(x, hang=(0, 0), every=1, shimmer=False, away=False, seed=0):
    """Pictures of an arm at the places X (-1 to 1), each held for EVERY rows and stuck on one between the two rows of HANG.
    SHIMMER is a key frame every second picture: it comes out up to 4 gray levels different, and the next one repeats it.
    AWAY: the camera looks past the arm."""
    r = np.random.default_rng(seed)
    out = []
    for k in range(len(x)):
        j = hang[0] if hang[0] <= k < hang[1] else k - k % every
        pic = ROOM.copy()
        at = int(80 + 50 * x[j])
        if not away:
            cv2.rectangle(pic, (at - 9, 20), (at + 9, 100), 250, -1)
        grain = np.random.default_rng([seed, j]).integers(-2, 3, pic.shape)       # of the camera itself: none is like another
        if k % 2 == 0:
            blocks = np.kron(r.integers(-2, 3, (15, 20)), np.ones((8, 8), dtype=np.int64)) * shimmer
        out.append(cv2.imencode(".png", np.clip(pic + grain + blocks, 0, 255).astype(np.uint8))[1].tobytes())
    return out


def episode(i, still=False, **cameras):
    t = np.arange(N) / FPS
    q = np.stack([np.sin(1.7 * t + i), np.cos(1.3 * t + i)], axis=1) * (not still)
    refs = [VideoRef(name, "frames", frames=list(zip(t.tolist(), film(q[:, 0], seed=i, **how), strict=True)))
            for name, how in cameras.items()]
    return Episode(i, FPS, t, np.arange(N), {S: q}, {S: ["shoulder", "elbow"]}, refs)


def frozen(eps):
    found = run_audit(Dataset("mem", "mcap", "1", FPS, eps), workers=1).findings
    assert not [f.message for f in found if f.code.endswith("check_failed")]
    return {f.episode: f for f in found if f.code == "video.frozen"}


SLOW = {"every": 3, "shimmer": True}        # repeats two of three pictures, also when all is well


def test_all_cameras_hang_in_a_set_whose_cameras_repeat_pictures_all_the_time():
    eps = [episode(i, front=SLOW, wrist=SLOW) for i in range(2)]
    eps += [episode(i, front={**SLOW, "hang": (0, N)}, wrist={**SLOW, "hang": (0, N)}) for i in (2, 3, 4)]
    eps += [episode(5, front={**SLOW, "hang": (60, N)}, wrist={**SLOW, "hang": (62, N)})]
    found = frozen(eps)
    assert sorted(found) == [2, 3, 4, 5]
    assert all("all 2 cameras" in f.message for f in found.values())
    assert [found[i].severity for i in (2, 3, 4, 5)] == ["error", "error", "error", "warn"]
    assert found[2].frames == (0, N - 1)
    assert 60 <= found[5].frames[0] <= 62 and "0:03 to 0:07" in found[5].message


@pytest.mark.parametrize("why, bad", [
    ("one camera still sees the arm", {"front": {**SLOW, "hang": (0, N)}, "wrist": SLOW}),
    ("too short to tell", {"front": {**SLOW, "hang": (40, 70)}, "wrist": {**SLOW, "hang": (40, 70)}}),
    ("one after the other", {"front": {**SLOW, "hang": (0, 60)}, "wrist": {**SLOW, "hang": (60, 130)}}),
    ("the robot stands still", {"still": True, "front": SLOW, "wrist": SLOW}),
    ("both look past the arm for the whole episode", {"front": {"away": True}, "wrist": {"away": True}}),
    ("the wrist camera of an arm at rest", {"front": SLOW, "wrist": {"hang": (0, N), "shimmer": True}}),
    ("only one camera", {"front": {**SLOW, "hang": (0, N)}}),
])
def test_what_is_no_proof_of_hung_cameras(why, bad):
    assert not frozen([*(episode(i, front=SLOW, wrist=SLOW) for i in range(3)), episode(3, **bad)])


def test_an_exact_freeze_is_named_once():
    found = run_audit(Dataset("mem", "mcap", "1", FPS, [episode(i, front={}, wrist={}) for i in range(4)]
                              + [episode(4, front={"hang": (40, 130)}, wrist={"hang": (40, 130)})]), workers=1).findings
    assert sorted(f.camera for f in found if f.code == "video.frozen") == ["front", "wrist"]


def test_same_since_follows_a_slow_move_and_ignores_a_shimmer():
    x = np.concatenate([np.zeros(40), np.linspace(0, 0.4, 80)])
    since = same_since([cv2.resize(cv2.imdecode(np.frombuffer(b, np.uint8), 0), (80, 60), interpolation=cv2.INTER_AREA)
                        for b in film(x, shimmer=True)])
    assert (since[:40] == 0).all()
    assert np.diff(np.unique(since[45:])).max() <= 12       # an eighth of a pixel per picture at this size
    assert same_since([]).shape == (0,)


def test_the_live_screen_says_that_all_cameras_froze():
    eps = [episode(i, front=SLOW, wrist=SLOW) for i in range(2)]
    f = frozen([*eps, episode(2, front={**SLOW, "hang": (0, N)}, wrist={**SLOW, "hang": (0, N)})])[2]
    assert format_one_line(f, FPS).startswith("all cameras froze 8.0 s")


def test_a_robot_that_waits_does_not_hang_its_cameras():
    """The operator holds still for 3 s: the speed in the state is noise then, and one more column holds the time."""
    def waits(i):
        r = np.random.default_rng(i)
        p = np.cumsum(np.where((np.arange(N) >= 50) & (np.arange(N) < 110), 0, 1 / FPS)) if i == 2 else np.arange(N) / FPS
        q = np.stack([np.sin(1.7 * p + i), np.cos(1.3 * p + i)], axis=1)
        t = np.arange(N) / FPS
        x = np.column_stack([q, np.gradient(q, axis=0) * FPS + r.normal(0, 0.05, q.shape), t])
        hang = {"hang": (50, 110)} if i == 2 else {}     # a video takes the grain out of a scene at rest
        refs = [VideoRef(c, "frames", frames=list(zip(t.tolist(), film(q[:, 0], seed=i, **SLOW, **hang), strict=True))) for c in ("front", "side")]
        return Episode(i, FPS, t, np.arange(N), {S: x}, {}, refs)
    assert not frozen([waits(i) for i in range(5)])


def test_only_an_episode_without_any_moving_picture_is_held():
    """An arm that starts outside every picture and comes in later is a good recording."""
    eps = [episode(i, front=SLOW, wrist=SLOW) for i in range(3)]
    eps += [episode(3, front={**SLOW, "hang": (60, 120)}, wrist={**SLOW, "hang": (60, 120)})]
    eps += [episode(i, front={**SLOW, "hang": how}, wrist={**SLOW, "hang": how}) for i, how in ((4, (0, N)), (5, (0, 100)))]
    found = frozen(eps)
    assert {i: f.severity for i, f in found.items()} == {3: "warn", 4: "error", 5: "warn"} and "out of view" in found[3].message


def test_a_small_pale_arm_is_a_moving_picture():
    """Seen from far away the arm is a few pixels wide and hardly lighter than the wall."""
    t = np.arange(N) / FPS
    q = np.stack([np.sin(.5 * t), np.cos(.4 * t)], axis=1)
    pics = []
    for x in q[:, 0]:
        pic = np.full((120, 160), 110, np.uint8)
        cv2.rectangle(pic, (int(80 + 30 * x) - 5, 50), (int(80 + 30 * x) + 5, 80), 122, -1)
        pics.append((pic.copy(), cv2.imencode(".png", pic)[1].tobytes()))
    refs = [VideoRef(c, "frames", frames=[(a, b) for a, (_, b) in zip(t.tolist(), pics, strict=True)]) for c in ("front", "side")]
    assert not frozen([Episode(i, FPS, t, np.arange(N), {S: q}, {S: ["shoulder", "elbow"]}, refs) for i in range(3)])


GRAIN = cv2.GaussianBlur(np.random.default_rng(4).normal(0, 60, (480, 640)), (0, 0), 3) * 3      # as rich as a real workshop


@pytest.mark.parametrize("crf, size", [(23, (640, 480)), (30, (640, 480)), (30, (224, 224)), (30, (320, 180))])
def test_a_hung_picture_stays_one_picture_through_a_real_encoder(tmp_path, crf, size):
    """A key frame every second picture, as LeRobot writes them. The same film with an arm in it is no still picture."""
    import av

    still = {}
    for what in ("hung", "pale arm"):
        with av.open(str(tmp_path / "a.mp4"), "w") as out:
            s = out.add_stream("libx264", rate=FPS, options={"crf": str(crf), "g": "2"})
            s.width, s.height, s.pix_fmt = *size, "yuv420p"
            for k in range(160):
                pic = cv2.resize(ROOM, (640, 480), interpolation=cv2.INTER_CUBIC)
                pic = np.clip(pic + GRAIN, 0, 255).astype(np.uint8)
                if what == "pale arm":
                    at = 100 + 2 * k
                    pic[150:330, at:at + 60] = np.minimum(pic[150:330, at:at + 60] + 15.0, 255).astype(np.uint8)
                pic = cv2.resize(pic, size, interpolation=cv2.INTER_AREA)
                out.mux(s.encode(av.VideoFrame.from_ndarray(cv2.cvtColor(pic, cv2.COLOR_GRAY2RGB), format="rgb24")))
            out.mux(s.encode())
        with av.open(str(tmp_path / "a.mp4")) as f:
            gray = [cv2.resize(p.to_ndarray(format="gray"), (80, 60), interpolation=cv2.INTER_AREA) for p in f.decode(video=0)]
        still[what] = np.unique(same_since(gray), return_counts=True)[1].max() / FPS
    assert still["hung"] == 160 / FPS and still["pale arm"] < 2.0


def test_a_film_too_dark_to_see_an_arm_in_says_nothing():
    eps = [episode(i, front=SLOW, wrist=SLOW) for i in range(2)] + [episode(2, front={**SLOW, "hang": (0, N)}, wrist={**SLOW, "hang": (0, N)})]
    assert frozen(eps)[2].severity == "error"
    for ref in eps[2].videos:
        ref.frames = [(t, cv2.imencode(".png", (cv2.imdecode(np.frombuffer(b, np.uint8), 0) * .08).astype(np.uint8))[1].tobytes())
                      for t, b in ref.frames]
    assert 2 not in frozen(eps)


@pytest.mark.parametrize("side, whole", [(3, True), (8, False)])
def test_an_encoder_that_settles_moves_a_few_pixels_and_an_arm_moves_many(side, whole):
    """As measured on films of real robot cells at 224x224, crf 30: 4 to 6 levels, on at most 12 of the 4,800 pixels."""
    pics = [np.full((60, 80), 100, np.uint8) for _ in range(80)]
    for k, pic in enumerate(pics):
        pic[20:20 + side, 30:30 + side] += min(k // 5, 7)
    assert (same_since(pics) == 0).all() == whole


def test_beside_a_camera_too_dark_to_see_an_arm_in_the_others_are_only_a_warning():
    eps = [episode(i, front=SLOW, wrist=SLOW, side=SLOW) for i in range(2)]
    eps += [episode(2, **{c: {**SLOW, "hang": (0, N)} for c in ("front", "wrist", "side")})]
    assert frozen(eps)[2].severity == "error"
    dark = eps[2].videos[1]
    dark.frames = [(t, cv2.imencode(".png", (cv2.imdecode(np.frombuffer(b, np.uint8), 0) * .08).astype(np.uint8))[1].tobytes()) for t, b in dark.frames]
    assert frozen(eps)[2].severity == "warn"
