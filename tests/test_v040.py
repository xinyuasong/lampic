"""0.4.0: scene-change check, tracker, false-alarm guards and the stale v3 file index."""

import glob
import json
import os
import subprocess
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(__file__))
import synth  # noqa: E402

from lampic.checks._util import discrete_channel, orientation_channels, paired_spaces  # noqa: E402
from lampic.engine import run_audit  # noqa: E402
from lampic.loaders import load  # noqa: E402
from lampic.vision import _iou, interpolate, track  # noqa: E402


def test_tracker_follows_one_box_and_interpolates():
    dets = [(0, [("person", 0.9, (10, 10, 20, 40))]),
            (3, [("person", 0.8, (13, 10, 20, 40)), ("cup", 0.7, (80, 80, 10, 10))]),
            (6, [("person", 0.85, (16, 10, 20, 40))])]
    tr = track(dets)
    people = [t for t in tr if t["label"] == "person"]
    assert len(people) == 1 and people[0]["frames"] == [0, 3, 6]
    frames, boxes = interpolate(people[0])
    assert frames == list(range(7))
    assert boxes[1][0] == 11.0 and boxes[6][0] == 16.0
    assert abs(_iou((0, 0, 10, 10), (0, 0, 10, 10)) - 1.0) < 1e-6 and _iou((0, 0, 1, 1), (5, 5, 1, 1)) == 0.0


def test_orientation_and_discrete_channels():
    rng = np.random.default_rng(0)
    q = rng.normal(size=(200, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    X = np.hstack([rng.normal(size=(200, 2)), q])
    assert orientation_channels(X, ["a", "b", "c", "d", "e", "f"]) == {2, 3, 4, 5}
    assert orientation_channels(X[:, :2], ["x", "r_qw"]) == {1}
    assert discrete_channel(np.where(rng.random(300) > 0.5, 1.0, -1.0))
    assert not discrete_channel(rng.normal(size=300))


def test_paired_spaces():
    j = ["shoulder.pos", "elbow.pos", "gripper.pos"]
    assert paired_spaces(j, j)
    assert paired_spaces([f"state[{i}]" for i in range(3)], [f"action[{i}]" for i in range(3)])
    assert paired_spaces(j, list(reversed(j)))        # same names, other order: still the same space
    bridge = ["rotation_delta[0]", "world_vector[0]", "terminate_episode"]
    assert not paired_spaces([f"state[{i}]" for i in range(3)], bridge)
    assert not paired_spaces(j, ["ee_x", "ee_y", "ee_z"])


def _codes(path, video=False):
    res = run_audit(load(path), video=video, workers=1)
    return res, {(f.code, f.episode) for f in res.findings if f.severity in ("error", "warn")}


def test_scene_change_person_while_arm_is_still(tmp_path, monkeypatch):
    # episode 2: the arm stops for the last 3.5 s while someone keeps moving in front of the camera
    monkeypatch.setattr(synth, "FAULTS", {i: "idle_tail" for i in (2, 3, 4, 5)})
    monkeypatch.setattr(synth, "CONDITIONS", {2: "background"})

    def hand(frames, rng):  # a hand sweeping back and forth over the table the whole time
        out = []
        for k, f in enumerate(frames):
            g = f.copy()
            x = int(55 + 50 * np.sin(k / 3))
            synth.cv2.rectangle(g, (x, 60), (x + 45, 115), (235, 200, 170), -1)
            out.append(g)
        return out

    monkeypatch.setattr(synth, "walker", hand)
    root = synth.write_v21(str(tmp_path / "ds"), n_episodes=6, seed=5)
    res, codes = _codes(root, video=True)
    hits = {e for c, e in codes if c == "video.scene_change"}
    assert hits == {2}, sorted(codes)


def test_stale_v3_file_index(tmp_path):
    src = synth.write_v21(str(tmp_path / "v21"), n_episodes=3, seed=3, n_frames=150)
    v3 = str(tmp_path / "v3")
    p = subprocess.run([sys.executable, "-m", "lampic", "export", src, "--out", v3], capture_output=True, text=True)
    assert p.returncode == 0, p.stdout + p.stderr
    # move episodes 1-2 into a second data file but leave meta/episodes pointing at the first
    f0 = os.path.join(v3, "data", "chunk-000", "file-000.parquet")
    t = pq.read_table(f0)
    ep = t.column("episode_index").to_numpy()
    pq.write_table(t.filter(pa.array(ep == 0)), f0)
    pq.write_table(t.filter(pa.array(ep > 0)), os.path.join(v3, "data", "chunk-000", "file-001.parquet"))
    n = len(np.unique(ep))
    res, codes = _codes(v3)
    assert ("schema.stale_file_index", None) in codes
    assert not any(c == "schema.no_rows" for c, _ in codes)
    assert len(res.dataset.episodes) == n >= 2


def test_json_flag_prints_the_quarantine_doc(tmp_path):
    src = synth.write_v21(str(tmp_path / "v21"), n_episodes=3, seed=3, n_frames=150)
    p = subprocess.run([sys.executable, "-m", "lampic", "audit", src, "--no-video", "--json",
                        "--out", str(tmp_path / "out")], capture_output=True, text=True)
    doc = json.loads(p.stdout)
    assert "quarantine" in doc or "episodes" in doc
    assert glob.glob(str(tmp_path / "out" / "quarantine.json"))


def test_hf_subfolder_ids():
    from lampic.loaders import HF_ID, HF_SUB

    assert HF_ID.match("lerobot/pusht") and not HF_SUB.match("lerobot/pusht")
    m = HF_SUB.match("declare-lab/RoboQuest/lerobot/blackout_search")
    assert m and m.group(1) == "declare-lab/RoboQuest" and m.group(2) == "lerobot/blackout_search"
