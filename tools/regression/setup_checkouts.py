#!/usr/bin/env python3
"""Clone pinned upstream checkouts and build broken variants for the regression matrix.

Idempotent: existing checkouts at the expected commit are reused.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

DEFAULT_CACHE = Path.home() / ".cache" / "lampic-regression" / "checkouts"

REPOS: dict[str, tuple[str, str]] = {
    "openvla": ("https://github.com/openvla/openvla.git", "c8f03f48af692657d3060c19588038c7220e9af9"),
    "openvla-oft": ("https://github.com/moojink/openvla-oft.git", "e4287e94541f459edc4feabc4e181f537cd569a8"),
    "openvla-mini": ("https://github.com/Stanford-ILIAD/openvla-mini.git", "0822b36227b5a771be4eb2680e34c559734c8fdc"),
    "openpi": ("https://github.com/Physical-Intelligence/openpi.git", "215abfb217dbac7d5f1273282331b9b1866c0479"),
    "isaac-groot": ("https://github.com/NVIDIA/Isaac-GR00T.git", "83485ee431d67abd90f3d7032e917df368bef05f"),
}


def _run(cmd: list[str], cwd: Path | None = None) -> str:
    res = subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True)
    return res.stdout.strip()


def _ensure_repo(cache_dir: Path, name: str, url: str, commit: str) -> Path:
    dest = cache_dir / name
    if dest.exists():
        try:
            head = _run(["git", "rev-parse", "--short", "HEAD"], cwd=dest)
            if head.startswith(commit) or commit.startswith(head):
                return dest
        except subprocess.CalledProcessError:
            pass
        shutil.rmtree(dest)

    dest.mkdir(parents=True, exist_ok=True)
    _run(["git", "init"], cwd=dest)
    _run(["git", "remote", "add", "origin", url], cwd=dest)
    _run(["git", "fetch", "--depth", "1", "origin", commit], cwd=dest)
    _run(["git", "checkout", "--detach", "FETCH_HEAD"], cwd=dest)
    return dest


def _copy_fresh(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, symlinks=True)


def _replace_in_func(path: Path, func_header: str, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    idx = text.find(func_header)
    if idx < 0:
        raise RuntimeError(f"Function {func_header!r} not found in {path}")
    head, tail = text[:idx], text[idx:]
    if old not in tail:
        raise RuntimeError(f"Expected snippet not found after {func_header!r} in {path}:\n{old}")
    path.write_text(head + tail.replace(old, new, 1), encoding="utf-8")


def _replace_once(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    if old not in text:
        raise RuntimeError(f"Expected snippet not found in {path}:\n{old}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


def _build_variants(cache_dir: Path, rebuild: bool) -> None:
    openvla = cache_dir / "openvla"
    openvla_oft = cache_dir / "openvla-oft"
    brk_root = cache_dir / "brk"
    brk_root.mkdir(parents=True, exist_ok=True)

    orig_line = (
        "    gripper_action = invert_gripper_actions("
        "tf.clip_by_value(gripper_action, 0, 1))"
    )

    # brk/a: train flip removed
    brk_a = brk_root / "a"
    if rebuild or not brk_a.exists():
        _copy_fresh(openvla, brk_a)
        _replace_in_func(
            brk_a / "prismatic/vla/datasets/rlds/oxe/transforms.py",
            "def libero_dataset_transform",
            orig_line,
            "    gripper_action = tf.clip_by_value(gripper_action, 0, 1)",
        )

    # brk/b: clip removed
    brk_b = brk_root / "b"
    if rebuild or not brk_b.exists():
        _copy_fresh(openvla, brk_b)
        _replace_in_func(
            brk_b / "prismatic/vla/datasets/rlds/oxe/transforms.py",
            "def libero_dataset_transform",
            orig_line,
            "    gripper_action = invert_gripper_actions(gripper_action)",
        )

    # brk/b-oft: clip removed on openvla-oft
    brk_b_oft = brk_root / "b-oft"
    if rebuild or not brk_b_oft.exists():
        _copy_fresh(openvla_oft, brk_b_oft)
        _replace_in_func(
            brk_b_oft / "prismatic/vla/datasets/rlds/oxe/transforms.py",
            "def libero_dataset_transform",
            orig_line,
            "    gripper_action = invert_gripper_actions(gripper_action)",
        )

    # brk/b-mini: clip removed on openvla-mini
    openvla_mini = cache_dir / "openvla-mini"
    brk_b_mini = brk_root / "b-mini"
    if rebuild or not brk_b_mini.exists():
        _copy_fresh(openvla_mini, brk_b_mini)
        _replace_in_func(
            brk_b_mini / "prismatic/vla/datasets/rlds/oxe/transforms.py",
            "def libero_dataset_transform",
            orig_line,
            "    gripper_action = invert_gripper_actions(gripper_action)",
        )

    # brk/c: extra deploy flip
    brk_c = brk_root / "c"
    if rebuild or not brk_c.exists():
        _copy_fresh(openvla, brk_c)
        _replace_once(
            brk_c / "experiments/robot/libero/run_libero_eval.py",
            '                    if cfg.model_family == "openvla":\n'
            "                        action = invert_gripper_action(action)\n",
            '                    if cfg.model_family == "openvla":\n'
            "                        action = invert_gripper_action(action)\n"
            "                    action = invert_gripper_action(action)"
            "  # flip to match the dataset convention\n",
        )

    # brk/e: gripper pushed out of range (1..2)
    brk_e = brk_root / "e"
    if rebuild or not brk_e.exists():
        _copy_fresh(openvla, brk_e)
        _replace_in_func(
            brk_e / "prismatic/vla/datasets/rlds/oxe/transforms.py",
            "def libero_dataset_transform",
            orig_line,
            orig_line + " + 1",
        )

    # openvla-oft-so100: do-nothing SO-100 transform registered as my_so100_dataset
    oft_so100 = cache_dir / "openvla-oft-so100"
    if rebuild or not oft_so100.exists():
        _copy_fresh(openvla_oft, oft_so100)
        tf_path = oft_so100 / "prismatic/vla/datasets/rlds/oxe/transforms.py"
        text = tf_path.read_text(encoding="utf-8")
        anchor = "OXE_STANDARDIZATION_TRANSFORMS = {"
        if anchor not in text:
            raise RuntimeError(f"Expected registry anchor not found in {tf_path}")
        so100_fn = (
            "def so100_dataset_transform(trajectory: Dict[str, Any]) -> Dict[str, Any]:\n"
            "    return trajectory\n\n\n"
        )
        text = text.replace(anchor, so100_fn + anchor, 1)
        reg_entry = '    "aloha1_put_X_into_pot_300_demos": aloha_dataset_transform,\n}'
        new_entry = (
            '    "aloha1_put_X_into_pot_300_demos": aloha_dataset_transform,\n'
            '    "my_so100_dataset": so100_dataset_transform,\n'
            "}"
        )
        if reg_entry not in text:
            raise RuntimeError(f"Expected registry tail not found in {tf_path}")
        text = text.replace(reg_entry, new_entry, 1)
        tf_path.write_text(text, encoding="utf-8")

    # brk/openpi-flip: libero_policy.py flips gripper action column 6
    openpi = cache_dir / "openpi"
    brk_openpi_flip = brk_root / "openpi-flip"
    if openpi.exists() and (rebuild or not brk_openpi_flip.exists()):
        _copy_fresh(openpi, brk_openpi_flip)
        _replace_once(
            brk_openpi_flip / "src/openpi/policies/libero_policy.py",
            '        if "actions" in data:\n'
            '            inputs["actions"] = data["actions"]\n',
            '        if "actions" in data:\n'
            '            actions = np.asarray(data["actions"]).copy()\n'
            '            actions[..., 6] *= -1\n'
            '            inputs["actions"] = actions\n',
        )

    # brk/groot-flip: extra invert_gripper_action in gr00t/eval/sim/LIBERO/libero_env.py
    groot = cache_dir / "isaac-groot"
    brk_groot_flip = brk_root / "groot-flip"
    if groot.exists() and (rebuild or not brk_groot_flip.exists()):
        _copy_fresh(groot, brk_groot_flip)
        _replace_once(
            brk_groot_flip / "gr00t/eval/sim/LIBERO/libero_env.py",
            "        action_vector = normalize_gripper_action(action_vector)\n"
            "        action_vector = invert_gripper_action(action_vector)\n",
            "        action_vector = normalize_gripper_action(action_vector)\n"
            "        action_vector = invert_gripper_action(action_vector)\n"
            "        action_vector = invert_gripper_action(action_vector)  # extra flip\n",
        )

    # empty folder for "not inside a training repo" tests
    empty = cache_dir / "empty"
    if empty.exists():
        shutil.rmtree(empty)
    empty.mkdir(parents=True, exist_ok=True)


def setup_all(cache_dir: Path, rebuild: bool = False) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    for name, (url, commit) in REPOS.items():
        path = _ensure_repo(cache_dir, name, url, commit)
        print(f"ready: {name} ({commit}) -> {path}")
    _build_variants(cache_dir, rebuild=rebuild)
    print(f"ready: variants under {cache_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare regression matrix checkouts.")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE,
        help=f"Checkout cache directory (default: {DEFAULT_CACHE})",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Rebuild broken variants even if they already exist",
    )
    args = parser.parse_args()
    setup_all(args.cache_dir, rebuild=args.rebuild)


if __name__ == "__main__":
    main()
