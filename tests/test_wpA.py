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
        Finding("idle", "idle.dead_episode", ERROR, "robot is still for 100% of the episode", episode=37),
        Finding("idle", "idle.dead_episode", ERROR, "robot is still for 100% of the episode", episode=38),
        Finding("idle", "idle.dead_episode", ERROR, "robot is still for 100% of the episode", episode=39),
        Finding("spikes", "spikes.glitch", ERROR, "observation.state 'joint_0' jumps for 1 frame", episode=20),
    ]
    res = AuditResult(dataset=ds, thresholds=Thresholds(), ctx=ctx, findings=findings, lag=[], videos={}, seconds=0.1)
    doc = quarantine.build(res, "mem", "error")

    term = _summary_text(doc, "a.html", "q.json")
    assert "Robot never moved: 37, 38, 39" in term
    assert "Glitches and dropouts [no training cost seen in a lab test]: 20" in term

    html = html_report.render(res, doc)
    assert "Robot never moved: 37, 38, 39" in html
    assert "Glitches and dropouts: 20" in html


def test_wpA4_batch_audit_reports_and_worst_exit(tmp_path) -> None:
    """lampic audit A B --out batch/ writes per-dataset reports + summary.html/json and returns worst exit code."""
    import json

    from lampic.cli import main as cli_main
    from tests import synth

    ds_a = synth.write_v21(str(tmp_path / "ds_a"), n_episodes=4, seed=1, n_frames=120)
    ds_b = synth.write_v21(str(tmp_path / "ds_b"), n_episodes=4, seed=2, n_frames=120)
    out = tmp_path / "batch"
    rc = cli_main(["audit", ds_a, ds_b, "--no-video", "--out", str(out)])
    assert rc in (0, 1)
    assert (out / "summary.html").is_file()
    assert (out / "summary.json").is_file()
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["totals"]["datasets"] == 2
    assert summary["exit_code"] == rc
    assert rc == max(r["exit_code"] for r in summary["datasets"])
    html_txt = (out / "summary.html").read_text(encoding="utf-8")
    for r in summary["datasets"]:
        assert (out / r["report"]).is_file()
        assert (out / r["quarantine"]).is_file()
        assert r["report"] in html_txt
        assert "kept" in r and "held" in r

    # Adding an unreadable dataset forces worst exit code = 2 while still writing summary
    out2 = tmp_path / "batch_err"
    rc2 = cli_main(["audit", ds_a, str(tmp_path / "does_not_exist"), "--no-video", "--out", str(out2)])
    assert rc2 == 2
    s2 = json.loads((out2 / "summary.json").read_text(encoding="utf-8"))
    assert s2["exit_code"] == 2
    assert s2["totals"]["errors"] == 1


def test_wpA5_single_report_layout_frames_and_cost_flags(tmp_path) -> None:
    """lampic report writes buyer-facing HTML with verdict, hold cards+frames, trim, not-checked, and flag-only cost."""
    import json
    import re

    from lampic.cli import main as cli_main
    from lampic.config import Thresholds
    from lampic.engine import AuditResult
    from lampic.report import html_report, quarantine
    from lampic.schema import ERROR, WARN, Finding

    eps = [_make_ep(i, np.zeros((60, 2)), np.zeros((60, 2))) for i in range(6)]
    ds = Dataset(root="mem", fmt="lerobot", version="3.0", fps=30.0, robot_type="so100", episodes=eps)
    ctx = build_context(ds)
    findings = [
        Finding(
            "video",
            "video.scene_change",
            ERROR,
            "something moved in the camera while the robot was still",
            episode=2,
            camera="observation.images.top",
            frames=(10, 40),
            thumbs=[(15, b"fakejpegbytes")],
        ),
        Finding("idle", "idle.leading", WARN, "robot and command still for the first 3.5 s (12% of the episode): trim it, or the policy learns to wait", episode=4, value=3.5),
        Finding("gripper", "gripper.range", WARN, "gripper spans 0..100", episode=None),
    ]
    res = AuditResult(dataset=ds, thresholds=Thresholds(), ctx=ctx, findings=findings, lag=[], videos={}, seconds=0.2)
    doc = quarantine.build(res, "demo/so100_stacking", "error")
    audit_dir = tmp_path / "audit_out"
    audit_dir.mkdir()
    (audit_dir / "quarantine.json").write_text(json.dumps(doc), encoding="utf-8")
    html_report.write(res, doc, str(audit_dir / "autopsy.html"))

    # 1. Without cost flags: no hand-written dollar estimates
    out_no_cost = tmp_path / "report_no_cost.html"
    rc = cli_main(["report", str(audit_dir), "--out", str(out_no_cost)])
    assert rc == 0
    txt = out_no_cost.read_text(encoding="utf-8")
    assert "Accept 5 of 6 episodes. Hold back 1." in txt
    assert "data:image/jpeg;base64," in txt
    assert "Trim idle ends (1)" in txt
    assert "3.5 s" in txt
    assert "Fix before training" in txt
    assert "Not checked" in txt
    assert "Cost estimate not computed" in txt
    assert "$" not in txt
    for attr in re.findall(r'(?:src|href)\s*=\s*["\']([^"\']*)["\']', txt, re.IGNORECASE):
        assert "http" not in attr.lower()

    # 2. With --gpu-cost-per-hour and --run-hours: computed from flags & labelled as estimate
    out_cost = tmp_path / "report_cost.html"
    rc2 = cli_main(["report", str(audit_dir), "--out", str(out_cost), "--gpu-cost-per-hour", "3.5", "--run-hours", "10"])
    assert rc2 == 0
    txt2 = out_cost.read_text(encoding="utf-8")
    assert "$35.00" in txt2
    assert "--gpu-cost-per-hour=3.5" in txt2
    assert "--run-hours=10" in txt2
    assert "estimates calculated only from" in txt2
    assert "$35.00 a rerun" in txt2
    assert "Proportional" not in txt2 and "Full rerun cost" not in txt2
    # the verdict lead never opens with what was not checked
    lead = re.search(r'<p class="lead">(.*?)</p>', txt2, re.DOTALL).group(1)
    assert "Not checked" not in lead
    # printing keeps the paper colour (no white page edges)
    assert "background:#fff" not in txt2
    assert "@page{size:A4;margin:0}" in txt2
    # no --target: says so, and lists the gripper convention as not checked
    assert "no model named (audit run without --target)" in txt2
    assert "Gripper convention against your model" in txt2

    # 3. --target recorded by the audit shows as "Checked against"
    doc_t = quarantine.build(res, "demo/so100_stacking", "error", "openvla")
    assert doc_t["target"]["key"] == "openvla"
    (audit_dir / "quarantine.json").write_text(json.dumps(doc_t), encoding="utf-8")
    out_t = tmp_path / "report_target.html"
    assert cli_main(["report", str(audit_dir), "--out", str(out_t)]) == 0
    txt3 = out_t.read_text(encoding="utf-8")
    assert "OpenVLA / Open X-Embodiment RLDS conventions (gripper 0 to 1, bigger = open)" in txt3
    assert "Gripper convention against your model" not in txt3


def test_wpA5_batch_report_and_missing_dir_error(tmp_path) -> None:
    """lampic report on a batch folder (with summary.json) writes one combined report covering every dataset."""
    from lampic.cli import main as cli_main
    from tests import synth

    ds_a = synth.write_v21(str(tmp_path / "ds_a"), n_episodes=3, seed=11, n_frames=120)
    ds_b = synth.write_v21(str(tmp_path / "ds_b"), n_episodes=4, seed=12, n_frames=120)
    batch_dir = tmp_path / "batch_out"
    cli_main(["audit", ds_a, ds_b, "--no-video", "--out", str(batch_dir)])

    out_html = tmp_path / "batch_report.html"
    rc = cli_main(["report", str(batch_dir), "--out", str(out_html), "--gpu-cost-per-hour", "4", "--run-hours", "5"])
    assert rc == 0
    txt = out_html.read_text(encoding="utf-8")
    assert "Batch acceptance report" in txt
    assert "2 datasets" in txt
    assert "ds_a" in txt and "ds_b" in txt
    assert "$20.00" in txt

    # Missing or empty folder returns exit 2
    empty = tmp_path / "empty_dir"
    empty.mkdir()
    assert cli_main(["report", str(empty), "--out", str(tmp_path / "x.html")]) == 2
    assert cli_main(["report", str(tmp_path / "nonexistent"), "--out", str(tmp_path / "y.html")]) == 2


def test_fault_cost_labels_order_and_hours() -> None:
    """Wrong-meaning holds come first, each finding carries its lab training cost, and the summary counts hours."""
    from lampic.cli import _summary_text
    from lampic.config import Thresholds
    from lampic.engine import AuditResult
    from lampic.report import quarantine
    from lampic.schema import ERROR, Finding

    eps = [_make_ep(i, np.zeros((30, 2)), np.zeros((30, 2))) for i in range(5)]
    ds = Dataset(root="mem", fmt="lerobot", version="3.0", fps=30.0, episodes=eps)
    findings = [
        Finding("spikes", "spikes.glitch", ERROR, "joint jumps", episode=0),
        Finding("spikes", "spikes.glitch", ERROR, "joint jumps", episode=1),
        Finding("spikes", "spikes.glitch", ERROR, "joint jumps", episode=2),
        Finding("spikes", "spikes.glitch", ERROR, "joint jumps", episode=3),
        Finding("sign", "sign.inverted", ERROR, "gripper command is mirrored", episode=3),
    ]
    res = AuditResult(dataset=ds, thresholds=Thresholds(), ctx=build_context(ds), findings=findings, lag=[],
                      videos={}, seconds=0.1)
    doc = quarantine.build(res, "mem", "error")

    ep3 = doc["episodes"]["3"]["findings"]
    assert ep3[0]["code"] == "sign.inverted" and ep3[0]["meaning"] is True
    assert ep3[0]["training_cost"] == "costs success"
    assert ep3[1]["training_cost"] == "no cost seen" and "meaning" not in ep3[1]

    h = doc["summary"]["hours"]
    assert h["total"] == round(5 * 30 / 30 / 3600, 4)
    assert h["held_back"] == round(4 / 3600, 4) and h["with_measured_cost"] == round(1 / 3600, 4)

    term = _summary_text(doc, "a.html", "q.json")
    first_hold = term.split("Keep out of training\n", 1)[1].splitlines()[0]
    assert "[wrong meaning, cost training success in a lab test]: 3" in first_hold
    assert "5 s recorded, 1 s of it in episodes you can train on" in term
    assert "1 s carry a fault that cost training success in a lab test" in term
