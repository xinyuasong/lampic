"""Tests for WP0: setup-check warnings, clear CANNOT TELL verdicts, audit wrapping, HF check, key hints."""
from __future__ import annotations

import json
import os

import numpy as np
import synth
from test_setup_check import ROBOT_UTILS, fake_openvla

from lampic.cli import _summary_text, main
from lampic.engine import CHECKS
from lampic.loaders import load
from lampic.schema import Dataset, Episode
from lampic.setupcheck.check import check_openvla
from lampic.setupcheck.detect import match_keys


def _make_oft_repo(root, grip, robot_utils=ROBOT_UTILS):
    repo = fake_openvla(root, grip=grip)
    # Mark as having a regression head (L1ActionHead in prismatic/models/action_heads.py)
    ah = os.path.join(repo, "prismatic/models/action_heads.py")
    os.makedirs(os.path.dirname(ah), exist_ok=True)
    with open(ah, "w", encoding="utf-8") as f:
        f.write("class L1ActionHead:\n    pass\n")
    with open(os.path.join(repo, "experiments/robot/robot_utils.py"), "w", encoding="utf-8") as f:
        f.write(robot_utils)
    return repo


def _libero_dataset(tmp_path) -> Dataset:
    raw = load(synth.write_v21(str(tmp_path / "ds"), n_episodes=6, seed=11, n_frames=120), video=False)
    for ep in raw.episodes:
        # Map 0..100 (higher=open) -> -1..+1 (higher=close), matching LIBERO
        g = ep.action[:, -1]
        lo, hi = float(g.min()), float(g.max())
        ep.action[:, -1] = 1.0 - 2.0 * (g - lo) / max(hi - lo, 1e-6)
        ep.state[:, -1] = 1.0 - 2.0 * (ep.state[:, -1] - lo) / max(hi - lo, 1e-6)
    return raw


def test_wp01_off_center_threshold_warns_and_strict_exits_1(tmp_path, capsys, monkeypatch):
    ds = _libero_dataset(tmp_path / "m1")
    repo = _make_oft_repo(tmp_path / "oft_off", grip="invert_gripper_actions(gripper_action)")

    res = check_openvla(ds, repo, "libero_10_no_noops", env="libero")
    assert res.status == "ok"
    assert len(res.warnings) == 1
    assert "0.5" in res.warnings[0]
    assert "L1/diffusion head" in res.warnings[0]
    assert any(ln.startswith("verdict    OK, 1 warning:") for ln in res.lines)

    # CLI on the same LIBERO-convention dataset: exit 0 by default, 1 with --strict, warnings in --json
    import lampic.cli as cli_mod

    monkeypatch.setattr(cli_mod, "_load_source", lambda args, log: (ds, None))
    base = ["setup-check", str(tmp_path / "m1" / "ds"), "--repo", repo, "--key", "libero_10_no_noops",
            "--env", "libero"]
    assert main(base) == 0
    assert "OK, 1 warning" in capsys.readouterr().out
    assert main(base + ["--strict"]) == 1
    capsys.readouterr()
    assert main(base + ["--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "ok" and len(out["warnings"]) == 1


def test_wp01_centered_threshold_gives_no_warning(tmp_path):
    ds = _libero_dataset(tmp_path / "m2")
    centered_utils = ROBOT_UTILS.replace("orig_low, orig_high = 0.0, 1.0", "orig_low, orig_high = 0.0, 2.0")
    repo = _make_oft_repo(tmp_path / "oft_mid", grip="invert_gripper_actions(gripper_action)",
                          robot_utils=centered_utils)

    res = check_openvla(ds, repo, "libero_10_no_noops", env="libero")
    assert res.status == "ok"
    assert res.warnings == []
    assert any(ln.startswith("verdict    OK: ") for ln in res.lines)


def test_wp02_and_wp03_no_gripper_skips_ask_and_explains_reason(tmp_path):
    repo = fake_openvla(tmp_path / "ov")
    # 2-DOF PushT-like dataset with no gripper column
    t = np.linspace(0, 4.0, 80)
    ep = Episode(
        index=0,
        fps=20.0,
        t=np.arange(len(t)) / 20.0,
        frame_index=None,
        signals={"observation.state": np.column_stack([np.sin(t), np.cos(t)]),
                 "action": np.column_stack([np.sin(t), np.cos(t)])},
        names={"observation.state": ["x", "y"], "action": ["x", "y"]},
        videos=[],
    )
    ds = Dataset(root=str(tmp_path), fmt="lerobot", version="v3.0", fps=20.0, episodes=[ep])

    asked = []
    res = check_openvla(ds, repo, "libero_10_no_noops", env="libero",
                        ask=lambda name, lo, hi: asked.append((name, lo, hi)) or None)
    assert res.status == "unknown"
    assert asked == []  # WP0.3: never prompt when no gripper joint exists
    verdict = next(ln for ln in res.lines if ln.startswith("verdict"))
    assert "see the line above" not in verdict
    assert "no gripper joint" in verdict
    assert "--gripper NAME" in verdict
    assert "--closes-at" not in verdict


def test_wp02_unsupported_replay_has_direct_verdict(tmp_path):
    ds = _libero_dataset(tmp_path / "m3")
    repo = fake_openvla(tmp_path / "ov_bad", grip="mystery_custom_fn(gripper_action)")
    res = check_openvla(ds, repo, "libero_10_no_noops", env="libero")
    assert res.status == "unknown"
    verdict = next(ln for ln in res.lines if ln.startswith("verdict"))
    assert "see the line above" not in verdict
    assert "could not replay" in verdict


def test_wp04_audit_summary_never_truncates_mid_sentence():
    checks = {k: {"label": label, "ran": True, "episodes_error": 0, "episodes_warn": 0, "dataset_findings": 0}
              for k, label in CHECKS}
    idle_msg = (
        "robot and command still for the first 2.1 s (14% of the episode): "
        "trim it, or the policy learns to wait"
    )
    doc = {
        "summary": {"episodes_checked": 20, "seconds": 0.4, "passed": True, "checks": checks},
        "quarantine_episodes": [],
        "warn_episodes": list(range(15)),
        "episodes": {
            str(i): {"findings": [{"check": "idle", "code": "idle.leading", "severity": "warn", "message": idle_msg}]}
            for i in range(15)
        },
        "dataset_findings": [],
    }
    out = _summary_text(doc, "r/autopsy.html", "r/quarantine.json")
    assert "policy learns to wait" in out
    assert "…" not in out
    assert "and 3 more, listed in the report" in out


def test_wp05_typo_dataset_prints_no_detected_lines(tmp_path, monkeypatch, capsys):
    repo = fake_openvla(tmp_path / "ov_typo")
    import lampic.cli as cli_mod

    def fake_check(source, revision=None):
        raise FileNotFoundError(f"no Hugging Face dataset named {source}")

    monkeypatch.setattr(cli_mod, "_check_hf_exists", fake_check)
    rc = main(["setup-check", "lerobot/LIBERO_10-Cosmoss_TYPO", "--repo", repo])
    cap = capsys.readouterr()
    assert rc == 2
    assert "no Hugging Face dataset named" in cap.err
    assert "detected" not in cap.out


def test_wp06_suite_word_listed_first_and_copy_paste_command(tmp_path, capsys):
    keys = [
        "libero_10_no_noops",
        "libero_goal_no_noops",
        "libero_object_no_noops",
        "libero_spatial_no_noops",
    ]
    key, choices = match_keys("custom-org/my_spatial_mix", keys)
    assert key is None
    assert choices[0] == "libero_spatial_no_noops"

    repo = fake_openvla(tmp_path / "ov_ambig")
    # Add a second libero key so physical-intelligence/libero is ambiguous
    tf_path = os.path.join(repo, "prismatic/vla/datasets/rlds/oxe/transforms.py")
    with open(tf_path, encoding="utf-8") as f:
        txt = f.read()
    txt = txt.replace(
        '"libero_10_no_noops": libero_dataset_transform,',
        '"libero_10_no_noops": libero_dataset_transform,\n    "libero_spatial_no_noops": libero_dataset_transform,',
    )
    with open(tf_path, "w", encoding="utf-8") as f:
        f.write(txt)

    rc = main(["setup-check", "physical-intelligence/libero", "--repo", repo])
    cap = capsys.readouterr()
    assert rc == 2
    assert "run: lampic setup-check physical-intelligence/libero --key <one of the keys above>" in cap.err
