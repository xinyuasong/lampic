"""WP3 unit tests: 3.1 progressive joints output, 3.2 difflib --key, 3.3 footer check list,
3.4 429 rate-limit message, 3.5 --stock repos, 3.6 OK checked-numbers block."""
from __future__ import annotations

import contextlib
import re
from pathlib import Path

import numpy as np

from lampic import net
from lampic.cli import _emit_setup_result
from lampic.config import Thresholds
from lampic.engine import CHECKS, AuditResult, check_plain_name, run_audit
from lampic.report import html_report, quarantine
from lampic.schema import Dataset, Episode, VideoRef
from lampic.setupcheck.check import SetupResult, open_openvla
from lampic.setupcheck.stock import STOCK_REPOS


def test_wp3_1_on_joints_done_fires_before_video_decode(tmp_path: Path) -> None:
    """run_audit invokes on_joints_done with joint findings before decoding video."""
    # Episode with 100% still joints + a video ref
    T = 60
    S = np.zeros((T, 2), dtype=np.float64)
    ep = Episode(
        index=0,
        fps=30.0,
        t=np.arange(T) / 30.0,
        signals={"observation.state": S, "action": S.copy()},
        names={"observation.state": ["j0", "j1"], "action": ["j0", "j1"]},
        frame_index=np.arange(T),
        videos=[VideoRef(key="cam0", kind="frames", path="", frames=[])],
    )
    ds = Dataset(root=str(tmp_path), fmt="lerobot", version="3.0", fps=30.0, episodes=[ep])
    seen: list[list] = []
    # Run with video=True so jobs is non-empty (on_joints_done fires right before video decode)
    with contextlib.suppress(ModuleNotFoundError, OSError, RuntimeError, ValueError):
        run_audit(ds, Thresholds(), workers=1, video=True, on_joints_done=lambda fs: seen.append(fs))
    assert len(seen) == 1
    assert any(f.check == "idle" for f in seen[0])


def test_wp3_2_did_you_mean_for_mistyped_key(tmp_path: Path) -> None:
    """open_openvla suggests close matches via difflib when --key is mistyped."""
    tr = tmp_path / "prismatic/vla/datasets/rlds/oxe/transforms.py"
    du = tmp_path / "prismatic/vla/datasets/rlds/utils/data_utils.py"
    tr.parent.mkdir(parents=True, exist_ok=True)
    du.parent.mkdir(parents=True, exist_ok=True)
    tr.write_text(
        "def libero_dataset_transform(t): return t\n"
        "OXE_STANDARDIZATION_TRANSFORMS = {\n"
        '    "libero_10_no_noops": libero_dataset_transform,\n'
        '    "libero_spatial_no_noops": libero_dataset_transform,\n'
        '    "bridge_orig": libero_dataset_transform,\n'
        "}\n",
        encoding="utf-8",
    )
    du.write_text("", encoding="utf-8")

    try:
        open_openvla(str(tmp_path), "libero10")
        raise AssertionError("expected KeyError")
    except KeyError as ex:
        msg = ex.args[0]
        assert "did you mean:" in msg
        assert "libero_10_no_noops" in msg


def test_wp3_3_html_footer_lists_all_checks_and_every_code_maps() -> None:
    """Every check in CHECKS appears in autopsy.html footer and every finding code family maps cleanly."""
    # Scan all Finding("check", "code", ...) literals in src/lampic/
    src_root = Path(__file__).resolve().parent.parent / "src" / "lampic"
    codes: set[str] = set()
    for py in src_root.rglob("*.py"):
        txt = py.read_text(encoding="utf-8")
        for m in re.finditer(r'Finding\(\s*"([a-z]+)"\s*,\s*"([a-z]+\.[a-z0-9_]+)"', txt):
            codes.add(m.group(2))
    assert codes, "expected to find Finding codes in src/lampic"
    for code in sorted(codes):
        label = check_plain_name(code)
        assert label

    # Render a minimal autopsy.html and check footer contains every plain check label
    ep = Episode(
        index=0,
        fps=30.0,
        t=np.arange(30) / 30.0,
        signals={"observation.state": np.zeros((30, 2)), "action": np.zeros((30, 2))},
        names={"observation.state": ["j0", "j1"], "action": ["j0", "j1"]},
        frame_index=np.arange(30),
        videos=[],
    )
    ds = Dataset(root="mem", fmt="lerobot", version="3.0", fps=30.0, episodes=[ep])
    res = AuditResult(dataset=ds, ctx=None, findings=[], lag=[], videos={}, thresholds=Thresholds(), seconds=0.1)
    doc = quarantine.build(res, "mem", "error")
    html_out = html_report.render(res, doc)
    for _, label in CHECKS:
        assert label in html_out


def test_wp3_4_rate_limit_429_message_and_retry(monkeypatch, capsys) -> None:
    """Mocked 429 prints the one-line rate-limit message to stderr once and retries."""
    calls = {"n": 0}

    @contextlib.contextmanager
    def fake_open(url, headers):
        calls["n"] += 1
        if calls["n"] == 1:
            yield 429, {}, iter(())
        else:
            yield 200, {}, iter((b"hello",))

    monkeypatch.setattr(net, "_open", fake_open)
    monkeypatch.setattr(net.time, "sleep", lambda _s: None)
    data = net.download("https://huggingface.co/datasets/demo/resolve/main/a.bin")
    assert data == b"hello"
    assert calls["n"] == 2
    err = capsys.readouterr().err
    assert "Hugging Face is rate-limiting this machine: run `hf auth login` for faster downloads" in err


def test_wp3_5_stock_repos_include_all_five_pinned_stacks() -> None:
    assert set(STOCK_REPOS) == {"openvla", "openvla-oft", "openvla-mini", "openpi", "isaac-groot"}
    for slug, url, commit, stack in STOCK_REPOS.values():
        assert "/" in slug
        assert url.startswith("https://github.com/")
        assert len(commit) == 40
        assert stack in {"openvla", "openpi", "groot"}


def test_wp3_6_ok_emits_checked_numbers_block(capsys) -> None:
    class _Args:
        json = False
        strict = False

    r = SetupResult(
        status="ok",
        lines=[
            "setup      OpenVLA",
            "verdict    OK: the gripper reaches the model and the robot the right way round",
        ],
        data={
            "taught_close": 0.0,
            "taught_open": 1.0,
            "robot_close": 1.0,
            "robot_open": -1.0,
            "frame_agreement": {"model": 1.0},
        },
    )
    rc = _emit_setup_result(r, _Args(), [])
    assert rc == 0
    out = capsys.readouterr().out
    assert "taught     close=0, open=1" in out
    assert "100% of frames" in out
    assert "range      0..1" in out
    assert out.index("taught") < out.index("how lampic got there:")
