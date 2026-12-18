"""WP-D tests: lampic diff-runs (side-by-side run comparison report)."""
from __future__ import annotations

import json
import re
import struct
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from lampic.cli import main as cli_main
from lampic.diff_runs import BANNED_WORDS, FOOTER_TEXT, diff_runs


def _write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    header: dict[str, dict[str, object]] = {}
    blobs: list[bytes] = []
    offset = 0
    for name, arr in tensors.items():
        a = np.ascontiguousarray(arr, dtype=np.float32)
        raw = a.tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": list(a.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for b in blobs:
            f.write(b)


def _make_lerobot_policy(
    root: Path,
    *,
    action_mean: list[float] | None = None,
    train_dataset: str = "demo/ds",
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(
        json.dumps(
            {
                "type": "smolvla",
                "input_features": {
                    "observation.images.camera1": {"type": "VISUAL", "shape": [3, 64, 64]},
                    "observation.images.camera2": {"type": "VISUAL", "shape": [3, 64, 64]},
                    "observation.images.camera3": {"type": "VISUAL", "shape": [3, 64, 64]},
                    "observation.state": {"type": "STATE", "shape": [4]},
                },
            }
        ),
        encoding="utf-8",
    )
    (root / "policy_preprocessor.json").write_text(
        json.dumps(
            {
                "steps": [
                    {
                        "registry_name": "rename_observations_processor",
                        "config": {
                            "rename_map": {
                                "observation.images.left": "observation.images.camera1",
                                "observation.images.right": "observation.images.camera2",
                                "observation.images.wrist": "observation.images.camera3",
                            }
                        },
                    },
                    {
                        "registry_name": "normalizer_processor",
                        "config": {"eps": 1e-8, "norm_map": {"ACTION": "MEAN_STD"}},
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    (root / "policy_postprocessor.json").write_text(
        json.dumps({"steps": [{"registry_name": "unnormalizer_processor", "config": {"eps": 1e-8}}]}),
        encoding="utf-8",
    )
    (root / "train_config.json").write_text(
        json.dumps({"dataset": {"repo_id": train_dataset, "revision": "abc1234"}}),
        encoding="utf-8",
    )
    mean = np.array(action_mean if action_mean is not None else [0.0, 0.1, 0.2, 0.3], dtype=np.float32)
    _write_safetensors(
        root / "policy_preprocessor_step_1_normalizer_processor.safetensors",
        {
            "action.mean": mean,
            "action.std": np.ones(4, dtype=np.float32),
            "action.min": np.full(4, -1.0, dtype=np.float32),
            "action.max": np.full(4, 1.0, dtype=np.float32),
            "observation.state.mean": np.zeros(4, dtype=np.float32),
            "observation.state.std": np.ones(4, dtype=np.float32),
        },
    )
    return root


def _make_lerobot_dataset(root: Path) -> Path:
    (root / "meta").mkdir(parents=True, exist_ok=True)
    (root / "meta" / "info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v3.0",
                "fps": 10,
                "total_episodes": 1,
                "features": {
                    "observation.images.left": {"dtype": "video", "shape": [64, 64, 3]},
                    "observation.images.right": {"dtype": "video", "shape": [64, 64, 3]},
                    "observation.images.wrist": {"dtype": "video", "shape": [64, 64, 3]},
                    "observation.state": {"dtype": "float32", "shape": [4]},
                    "action": {"dtype": "float32", "shape": [4]},
                },
            }
        ),
        encoding="utf-8",
    )
    pq.write_table(
        pa.table({"task_index": [0, 1], "task": ["OpenDrawer", "CloseDrawer"]}),
        root / "meta" / "tasks.parquet",
    )
    return root


def _assert_clean_report(out_dir: Path) -> tuple[str, str]:
    html = (out_dir / "report.html").read_text(encoding="utf-8")
    js = (out_dir / "diff.json").read_text(encoding="utf-8")
    assert len(html.encode("utf-8")) < 5 * 1024 * 1024
    assert FOOTER_TEXT in html
    html_no_footer = html.replace(FOOTER_TEXT, "")
    for word in BANNED_WORDS:
        pat = re.compile(r"\b" + re.escape(word) + r"\b", re.IGNORECASE)
        assert not pat.search(html_no_footer), f"banned word {word!r} in report.html"
        assert not pat.search(js), f"banned word {word!r} in diff.json"
    for attr in re.findall(r'(?:src|href)\s*=\s*["\']([^"\']*)["\']', html, re.IGNORECASE):
        assert "http" not in attr.lower(), f"network URL in HTML attribute: {attr}"
    return html, js


def test_wpD_lerobot_two_diffs_and_control(tmp_path: Path) -> None:
    pol = _make_lerobot_policy(tmp_path / "pol")
    ds = _make_lerobot_dataset(tmp_path / "ds")

    good_json = tmp_path / "good.json"
    bad_json = tmp_path / "bad.json"
    good_json.write_text(
        json.dumps(
            {
                "name": "good run",
                "stack": "lerobot",
                "policy": str(pol),
                "dataset": str(ds),
                "rename_map": {
                    "observation.images.left": "observation.images.camera1",
                    "observation.images.right": "observation.images.camera2",
                    "observation.images.wrist": "observation.images.camera3",
                },
                "eval_prompt": "OpenDrawer",
            }
        ),
        encoding="utf-8",
    )
    bad_json.write_text(
        json.dumps(
            {
                "name": "bad run",
                "stack": "lerobot",
                "policy": str(pol),
                "dataset": str(ds),
                "rename_map": {
                    "observation.images.left": "observation.images.camera1",
                    "observation.images.wrist": "observation.images.camera2",
                    "observation.images.right": "observation.images.camera3",
                },
                "eval_prompt": "open the right drawer",
            }
        ),
        encoding="utf-8",
    )

    out1 = tmp_path / "out_diff"
    doc, rc = diff_runs(str(good_json), str(bad_json), str(out1))
    assert rc == 1
    assert doc["differences_count"] == 2
    assert set(doc["differences"]) == {"Camera mapping", "Task text"}
    by_name = {r["setting"]: r for r in doc["rows"]}
    assert by_name["Checkpoint"]["status"] == "same"
    assert by_name["Processors"]["status"] == "same"
    assert by_name["Normalization stats"]["status"] == "same"
    assert by_name["Training dataset"]["status"] == "same"
    assert "OpenDrawer" in (by_name["Task text"]["to_test"] or "")
    assert "--rename_map" in (by_name["Camera mapping"]["to_test"] or "")
    assert "torch" not in sys.modules
    html, _ = _assert_clean_report(out1)
    assert "2 settings differ" in html

    # Control: GOOD vs GOOD -> 0 settings differ, exit 0
    out0 = tmp_path / "out_same"
    doc0, rc0 = diff_runs(str(good_json), str(good_json), str(out0))
    assert rc0 == 0
    assert doc0["differences_count"] == 0
    html0, _ = _assert_clean_report(out0)
    assert "0 settings differ" in html0


def test_wpD_norm_stats_diff(tmp_path: Path) -> None:
    pol_a = _make_lerobot_policy(tmp_path / "pol_a", action_mean=[0.0, 0.1, 0.2, 0.3])
    pol_b = _make_lerobot_policy(tmp_path / "pol_b", action_mean=[0.0, 0.1, 0.45, 0.3])
    ds = _make_lerobot_dataset(tmp_path / "ds")

    ga = tmp_path / "a.json"
    gb = tmp_path / "b.json"
    for p, pol in ((ga, pol_a), (gb, pol_b)):
        p.write_text(
            json.dumps(
                {
                    "name": pol.name,
                    "stack": "lerobot",
                    "policy": str(pol),
                    "dataset": str(ds),
                    "eval_prompt": "OpenDrawer",
                }
            ),
            encoding="utf-8",
        )
    out = tmp_path / "out_norm"
    doc, rc = diff_runs(str(ga), str(gb), str(out))
    assert rc == 1
    by_name = {r["setting"]: r for r in doc["rows"]}
    assert by_name["Normalization stats"]["status"] == "differs"
    row_txt = json.dumps(by_name["Normalization stats"])
    assert "action" in row_txt
    assert "0.25" in row_txt
    _assert_clean_report(out)


def test_wpD_cli_missing_policy_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pol = _make_lerobot_policy(tmp_path / "pol")
    ds = _make_lerobot_dataset(tmp_path / "ds")
    good = tmp_path / "good.json"
    bad = tmp_path / "bad.json"
    good.write_text(
        json.dumps({"name": "g", "stack": "lerobot", "policy": str(pol), "dataset": str(ds), "eval_prompt": "OpenDrawer"}),
        encoding="utf-8",
    )
    bad.write_text(
        json.dumps({"name": "b", "stack": "lerobot", "policy": str(tmp_path / "no_such_policy"), "dataset": str(ds)}),
        encoding="utf-8",
    )
    rc = cli_main(["diff-runs", str(good), str(bad), "--out", str(tmp_path / "out")])
    assert rc == 2
    err = capsys.readouterr().err
    assert "lampic diff-runs:" in err
    assert "no_such_policy" in err


def test_wpD_unreadable_revision_is_not_a_difference(tmp_path: Path) -> None:
    """A checkpoint revision that could not be read on one side must say 'not available', never 'differs'."""
    from lampic.diff_runs import _compare_lerobot, _resolve_lerobot_run

    pol = _make_lerobot_policy(tmp_path / "pol")
    ds = _make_lerobot_dataset(tmp_path / "ds")
    run = {"name": "r", "stack": "lerobot", "policy": str(pol), "dataset": str(ds), "eval_prompt": "OpenDrawer"}
    good = _resolve_lerobot_run(dict(run), tmp_path)
    bad = _resolve_lerobot_run(dict(run), tmp_path)
    good["checkpoint"]["sha"] = "not available (HfHubHTTPError)"
    bad["checkpoint"]["sha"] = "f7af588d11aaaaaaaaaa"
    rows = {r["setting"]: r for r in _compare_lerobot(good, bad)}
    assert rows["Checkpoint"]["status"] == "not available"
    assert rows["Checkpoint"]["to_test"] is None
    assert "not available (HfHubHTTPError)" in rows["Checkpoint"]["good"]
