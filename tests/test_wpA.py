"""WP-A tests: A1 (gripper-like channel), A2 (detector boxes), A3 (grouped holds), A4 (batch audit)."""
from __future__ import annotations

import numpy as np

from lampic.checks.gripper import check_gripper
from lampic.checks.kinematics import check_spikes
from lampic.context import build_context
from lampic.schema import Dataset, Episode


def _make_ep(idx: int, state: np.ndarray, action: np.ndarray | None = None, names: list[str] | None = None) -> Episode:
    D = state.shape[1]
    nm = names or [f"joint_{i}" for i in range(D)]
    sigs = {"observation.state": state}
    nmap = {"observation.state": nm}
    if action is not None:
        sigs["action"] = action
        nmap["action"] = nm
    return Episode(index=idx, fps=30.0, t=np.arange(len(state)) / 30.0, signals=sigs, names=nmap, frame_index=np.arange(len(state)), videos=[])


def test_wpA1_gripper_like_channel_no_spikes_step_and_inferred_label() -> None:
    """Unnamed 0..1 two-level snapping channel gets 0 spikes.step and is labelled 'inferred, not named'."""
    rng = np.random.default_rng(0)
    eps = []
    for k in range(5):
        T = 120
        # joint_0: unnamed gripper snapping between 0.0 and 1.0
        g = np.zeros(T, dtype=np.float64)
        g[40:80] = 1.0
        g[40] = 0.45  # 2-frame snap
        # joint_1: smooth real arm joint
        t = np.linspace(0, 2 * np.pi, T)
        arm = 0.5 * np.sin(t + k * 0.2) + rng.normal(0, 0.002, T)
        S = np.column_stack([g, arm])
        A = S.copy()
        eps.append(_make_ep(k, S, A))
    ds = Dataset(root="mem", fmt="lerobot", version="2.0", fps=30.0, episodes=eps)
    ctx = build_context(ds)

    sp = check_spikes(ds, ctx)
    assert not any(f.code == "spikes.step" and f.joint == "joint_0" for f in sp)

    gf = check_gripper(ds, ctx)
    assert any("inferred, not named" in f.message for f in gf)


def test_wpA1_real_arm_joint_still_flags_spikes_step() -> None:
    """A real arm joint that teleports still triggers spikes.step."""
    eps = []
    for k in range(4):
        T = 100
        t = np.linspace(0, 2 * np.pi, T)
        arm = 0.5 * np.sin(t) + 0.5  # spans 0..1 smoothly, NOT two-level
        if k == 2:
            arm[50:] += 0.6  # sustained teleport
        S = arm[:, None]
        eps.append(_make_ep(k, S, S.copy(), names=["joint_1"]))
    ds = Dataset(root="mem", fmt="lerobot", version="2.0", fps=30.0, episodes=eps)
    ctx = build_context(ds)
    sp = check_spikes(ds, ctx)
    assert any(f.code == "spikes.step" and f.episode == 2 and f.joint == "joint_1" for f in sp)


def test_wpA2_detector_boxes_only_on_flagged_tracks() -> None:
    """HTML report draws --detect boxes only for tracks with flagged=True."""
    import re
    from lampic.config import Thresholds
    from lampic.engine import AuditResult
    from lampic.report import html_report, quarantine
    from lampic.schema import ERROR, Finding

    ep = _make_ep(55, np.zeros((60, 2)), np.zeros((60, 2)))
    ds = Dataset(root="mem", fmt="lerobot", version="3.0", fps=30.0, episodes=[ep])
    ctx = build_context(ds)
    f = Finding(
        "video",
        "video.scene_change",
        ERROR,
        "something moved in the camera while the robot was still",
        episode=55,
        camera="observation.images.top",
        frames=(24, 60),
        thumbs=[(30, b"fakejpeg")],
    )
    res = AuditResult(
        dataset=ds,
        thresholds=Thresholds(),
        ctx=ctx,
        findings=[f],
        lag=[],
        videos={},
        seconds=0.1,
    )
    doc = quarantine.build(res, "mem", "error")
    dets = {
        "model": "YOLOX-Tiny",
        "episodes": [
            {
                "episode": 55,
                "camera": "observation.images.top",
                "width": 640,
                "height": 480,
                "sampled_every": 3,
                "tracks": [
                    {"id": 0, "label": "person", "flagged": True, "score": 0.81, "frames": [30], "boxes_xywh": [[10, 20, 100, 150]]},
                    {"id": 1, "label": "cube", "flagged": False, "score": 0.52, "frames": [30], "boxes_xywh": [[200, 200, 40, 40]]},
                ],
            }
        ],
    }
    html = html_report.render(res, doc, detections=dets)
    labels = re.findall(r'data-track-label="([^"]+)"', html)
    assert labels == ["person"]


def test_wpA3_grouped_holds_in_terminal_and_html() -> None:
    """Episodes held for the same reason are grouped under one heading in terminal and autopsy.html."""
    from lampic.cli import _summary_text
    from lampic.config import Thresholds
    from lampic.engine import AuditResult
    from lampic.report import html_report, quarantine
    from lampic.schema import ERROR, Finding

    eps = [_make_ep(i, np.zeros((30, 2)), np.zeros((30, 2))) for i in (20, 37, 38, 39)]
    ds = Dataset(root="mem", fmt="lerobot", version="3.0", fps=30.0, episodes=eps)
    ctx = build_context(ds)
    findings = [
        Finding("idle", "idle.never_moved", ERROR, "robot is still for 100% of the episode", episode=37),
        Finding("idle", "idle.never_moved", ERROR, "robot is still for 100% of the episode", episode=38),
        Finding("idle", "idle.never_moved", ERROR, "robot is still for 100% of the episode", episode=39),
        Finding("spikes", "spikes.glitch", ERROR, "observation.state 'joint_0' jumps for 1 frame", episode=20),
    ]
    res = AuditResult(dataset=ds, thresholds=Thresholds(), ctx=ctx, findings=findings, lag=[], videos={}, seconds=0.1)
    doc = quarantine.build(res, "mem", "error")

    term = _summary_text(doc, "a.html", "q.json")
    assert "Robot never moved: 37, 38, 39" in term
    assert "Glitches and dropouts: 20" in term

    html = html_report.render(res, doc)
    assert "Robot never moved: 37, 38, 39" in html
    assert "Glitches and dropouts: 20" in html
