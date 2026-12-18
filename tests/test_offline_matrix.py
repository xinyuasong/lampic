"""WP5.3: Fast offline CI subset of the setup-check regression matrix.

Covers every setup-check verdict path with tiny synthetic recordings and
minimal local checkout fixtures — zero network access, runs in a few seconds.
"""
from __future__ import annotations

import json
import os
import shutil

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from lampic.cli import main
from tests import synth
from tests.test_setup_check import CLIP_ONLY, EXTRA_FLIP, STOCK, fake_openvla


def _rewrite_parquet(root: str, fn) -> None:
    for dp, _, fns in os.walk(os.path.join(root, "data")):
        for fn_name in sorted(fns):
            if not fn_name.endswith(".parquet"):
                continue
            p = os.path.join(dp, fn_name)
            t = pq.read_table(p)
            d = t.to_pydict()
            fn(d)
            pq.write_table(pa.table(d, schema=t.schema), p)


@pytest.fixture(scope="module")
def libero_rec(tmp_path_factory):
    """Synthetic recording in LIBERO command convention (-1 = open, +1 = close)."""
    root = synth.write_v21(
        str(tmp_path_factory.mktemp("off_libero") / "ds"),
        n_episodes=6,
        seed=5,
        n_frames=160,
    )

    def _to_libero(d):
        for col in ("action", "observation.state"):
            d[col] = [row[:-1] + [1.0 - 2.0 * (row[-1] - 5.0) / 55.0] for row in d[col]]

    _rewrite_parquet(root, _to_libero)
    return root


def _run_cli(capsys, *args: str) -> tuple[int, str]:
    try:
        rc = main(list(args))
    except SystemExit as e:
        rc = int(e.code) if isinstance(e.code, int) else 1
    out = capsys.readouterr()
    return rc, out.out + out.err


def test_offline_verdict_ok(libero_rec, tmp_path, capsys):
    repo = fake_openvla(tmp_path / "ok_repo", grip=STOCK, extra="")
    rc, out = _run_cli(
        capsys, "setup-check", libero_rec, "--repo", repo, "--key", "libero_10_no_noops", "--env", "libero"
    )
    assert rc == 0, out
    assert "OK" in out


def test_offline_verdict_gripper_flipped_training(libero_rec, tmp_path, capsys):
    repo = fake_openvla(tmp_path / "flip_train", grip=CLIP_ONLY, extra="")
    rc, out = _run_cli(
        capsys, "setup-check", libero_rec, "--repo", repo, "--key", "libero_10_no_noops", "--env", "libero"
    )
    assert rc == 1, out
    assert "GRIPPER FLIPPED" in out
    assert "at deploy" not in out


def test_offline_verdict_gripper_flipped_at_deploy(libero_rec, tmp_path, capsys):
    repo = fake_openvla(tmp_path / "flip_deploy", grip=STOCK, extra=EXTRA_FLIP)
    rc, out = _run_cli(
        capsys, "setup-check", libero_rec, "--repo", repo, "--key", "libero_10_no_noops", "--env", "libero"
    )
    assert rc == 1, out
    assert "GRIPPER FLIPPED at deploy" in out


def test_offline_verdict_gripper_lost(libero_rec, tmp_path, capsys):
    # Right direction (close < open) but values in [5, 95] with unnormalized ActionTokenizer [-1, 1] -> GRIPPER LOST.
    dst = str(tmp_path / "lost_ds")
    shutil.copytree(libero_rec, dst)

    def _scale_pos(d):
        for col in ("action", "observation.state"):
            # libero_rec has -1 = open, +1 = close -> invert to 5 = close, 95 = open
            d[col] = [row[:-1] + [50.0 - 45.0 * row[-1]] for row in d[col]]

    _rewrite_parquet(dst, _scale_pos)
    repo = fake_openvla(tmp_path / "lost_repo", grip="gripper_action", extra="", config=True, norm_gripper=False)
    rc, out = _run_cli(
        capsys, "setup-check", dst, "--repo", repo, "--key", "libero_10_no_noops", "--env", "libero"
    )
    assert rc == 1, out
    assert "GRIPPER LOST" in out


def test_offline_verdict_ok_with_warning(libero_rec, tmp_path, capsys):
    # Stock transform is OK, without --env so deploy side is reported as not checked / warning.
    repo = fake_openvla(tmp_path / "warn_repo", grip=STOCK, extra="", config=False)
    rc, out = _run_cli(
        capsys, "setup-check", libero_rec, "--repo", repo, "--key", "libero_10_no_noops"
    )
    assert rc == 0, out
    assert "OK" in out
    assert "not checked" in out.lower() or "warning" in out.lower() or "deploy" in out.lower()


def test_offline_cannot_tell_missing_gripper(tmp_path, capsys):
    # Recording with no gripper column / only 6 arm joints.
    root = synth.write_v21(
        str(tmp_path / "no_grip"), n_episodes=4, seed=2, n_frames=120
    )
    info_path = os.path.join(root, "meta", "info.json")
    with open(info_path, encoding="utf-8") as f:
        info = json.load(f)
    for col in ("action", "observation.state"):
        info["features"][col]["shape"] = [6]
        info["features"][col]["names"] = [f"j{i}" for i in range(6)]
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(info, f)

    def _drop_last(d):
        for col in ("action", "observation.state"):
            d[col] = [row[:6] for row in d[col]]

    _rewrite_parquet(root, _drop_last)

    repo = fake_openvla(tmp_path / "repo_nogrip", grip=STOCK, extra="")
    rc, out = _run_cli(
        capsys, "setup-check", root, "--repo", repo, "--key", "libero_10_no_noops", "--env", "libero"
    )
    assert rc == 2, out
    assert "CANNOT TELL" in out


def test_offline_cannot_tell_ambiguous_grasps(tmp_path, capsys):
    # Recording where the gripper stays completely flat (never closes).
    root = synth.write_v21(
        str(tmp_path / "flat_grip"), n_episodes=4, seed=3, n_frames=120
    )

    def _flatten(d):
        for col in ("action", "observation.state"):
            d[col] = [row[:-1] + [0.5] for row in d[col]]

    _rewrite_parquet(root, _flatten)

    repo = fake_openvla(tmp_path / "repo_flat", grip=STOCK, extra="")
    rc, out = _run_cli(
        capsys, "setup-check", root, "--repo", repo, "--key", "libero_10_no_noops", "--env", "libero"
    )
    assert rc == 2, out
    assert "CANNOT TELL" in out


def test_offline_cannot_tell_out_of_range_unnormalized(libero_rec, tmp_path, capsys):
    # Right direction (5 = close, 95 = open), outside [-1, 1], with no config to check normalization -> CANNOT TELL.
    dst = str(tmp_path / "oor_ds")
    shutil.copytree(libero_rec, dst)

    def _scale_pos(d):
        for col in ("action", "observation.state"):
            d[col] = [row[:-1] + [50.0 - 45.0 * row[-1]] for row in d[col]]

    _rewrite_parquet(dst, _scale_pos)
    repo = fake_openvla(tmp_path / "repo_oor", grip="gripper_action", extra="", config=False)
    rc, out = _run_cli(
        capsys, "setup-check", dst, "--repo", repo, "--key", "libero_10_no_noops", "--env", "libero"
    )
    assert rc == 2, out
    assert "CANNOT TELL" in out
    assert "outside" in out.lower() or "range" in out.lower()


def test_offline_cannot_tell_unreplayable_transform(libero_rec, tmp_path, capsys):
    # Transform calls a non-existent external helper that cannot be replayed.
    repo = fake_openvla(
        tmp_path / "repo_unrep",
        grip="mystery_external_lib.transform_gripper(gripper_action)",
        extra="",
    )
    rc, out = _run_cli(
        capsys, "setup-check", libero_rec, "--repo", repo, "--key", "libero_10_no_noops", "--env", "libero"
    )
    assert rc == 2, out
    assert "CANNOT TELL" in out


def test_offline_bad_repo(libero_rec, tmp_path, capsys):
    bad = str(tmp_path / "does_not_exist")
    rc, out = _run_cli(
        capsys, "setup-check", libero_rec, "--repo", bad, "--key", "libero_10_no_noops"
    )
    assert rc == 2, out
    assert "does not exist" in out.lower() or "not found" in out.lower()


def test_offline_bad_key_did_you_mean(libero_rec, tmp_path, capsys):
    repo = fake_openvla(tmp_path / "repo_badkey", grip=STOCK, extra="")
    rc, out = _run_cli(
        capsys, "setup-check", libero_rec, "--repo", repo, "--key", "libero_10_no_noop"
    )
    assert rc == 2, out
    assert "did you mean" in out.lower()
    assert "libero_10_no_noops" in out
