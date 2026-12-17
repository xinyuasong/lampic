"""Every planted fault is found in the right episode, and clean episodes are not quarantined."""

import json
import os
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
import synth  # noqa: E402

from lampic.engine import run_audit  # noqa: E402
from lampic.loaders import load  # noqa: E402


@pytest.fixture(scope="session")
def result(tmp_path_factory):
    root = synth.write_v21(str(tmp_path_factory.mktemp("ds") / "synthetic"), n_episodes=synth.N_EPISODES)
    return run_audit(load(root), workers=2)


@pytest.mark.parametrize("ep,fault", sorted(synth.FAULTS.items()))
def test_fault_found(result, ep, fault):
    codes = {f.code for f in result.findings if f.episode == ep}
    assert synth.EXPECTED_CODE[fault] in codes, f"episode {ep} ({fault}) findings: {codes}"


def test_faulty_episodes_quarantined(result):
    must = {ep for ep, fault in synth.FAULTS.items() if fault != "idle_tail"}
    assert must <= set(result.quarantined)


def test_clean_episodes_pass(result):
    clean = set(range(synth.N_EPISODES)) - set(synth.FAULTS)
    bad = {f.episode: f.code for f in result.findings if f.episode in clean and f.severity == "error"}
    assert not bad, f"false positives on clean episodes: {bad}"


def test_lag_value(result):
    lag = [e for e in result.lag if e.episode == 4 and e.camera.endswith('front')][0]
    assert 150 <= lag.lag_ms <= 250, lag.lag_ms


def test_cli_end_to_end(tmp_path):
    root = synth.write_v21(str(tmp_path / "ds"), n_episodes=8, seed=1, n_frames=150)
    out = tmp_path / "out"
    p = subprocess.run([sys.executable, "-m", "lampic", "audit", root, "--out", str(out), "--workers", "1"],
                       capture_output=True, text=True)
    assert p.returncode == 1, p.stdout + p.stderr   # planted faults -> gate fails
    q = json.loads((out / "quarantine.json").read_text())
    assert q["summary"]["episodes_checked"] == 8
    assert 1 in q["quarantine_episodes"]
    html = (out / "autopsy.html").read_text()
    assert "Episode Autopsy" in html and "data:image/jpeg;base64" in html


def test_gripper_convention(result):
    from lampic.checks.gripper import check_gripper
    conv = [f for f in result.findings if f.code == "gripper.convention"]
    assert conv and "more open" in conv[0].message, conv
    # a model that wants bigger = more closed must be told, with the fix
    codes = {f.code: f for f in check_gripper(result.dataset, result.ctx, "droid")}
    assert "gripper.convention_mismatch" in codes and "Fix:" in codes["gripper.convention_mismatch"].message
    # same direction as OpenVLA: no mismatch, only a range note (synthetic runs 5..60, OpenVLA wants 0..1)
    codes = {f.code for f in check_gripper(result.dataset, result.ctx, "openvla")}
    assert "gripper.convention_mismatch" not in codes and "gripper.range_mismatch" in codes


def test_camera_roles_match_names(result):
    roles = {f.code for f in result.findings if f.code.startswith("schema.camera_role")}
    assert not roles, roles


def test_whole_dataset_camera_swap(tmp_path):
    root = synth.write_v21(str(tmp_path / "swapped"), n_episodes=5, seed=3, n_frames=150, swap_all=True)
    res = run_audit(load(root), workers=2)
    hit = [f for f in res.findings if f.code == "schema.camera_role_swap"]
    assert hit and hit[0].camera.endswith("wrist"), [f.code for f in res.findings]
    # the per-episode fingerprint check cannot see this: every episode agrees with the others
    assert not [f for f in res.findings if f.code == "schema.camera_swap"]
