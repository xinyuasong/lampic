"""Two OpenVLA setups: the dataset key, what the training code does to the gripper, and what the eval code sends."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from .row import DIFFERS, NOT_COMPARED, SAME, Row, both_sources
from .runfile import RunFile

_UNCHECKED = "not checked"


@dataclass
class OpenVLARun:
    name: str
    dataset: str
    key: str
    env: str | None
    transform: str                          # function (file:line)
    train_steps: str | None                 # None: the code could not be replayed on this recording
    taught: tuple[float, float] | None      # while closing, while open
    normalized: bool | None
    regression_head: bool
    token_range: tuple[float, float] | None
    deploy_steps: str | None
    deploy_file: str | None
    robot: tuple[float, float] | None       # what the robot is sent, closing and open
    why: str                                # the setup-check verdict: says why something wasn't replayed


def _line(lines: list[str], head: str) -> str:
    return next((ln[len(head):].strip() for ln in lines if ln.startswith(head)), "")


def resolve(run: RunFile) -> OpenVLARun:
    from ..loaders import load
    from ..loaders import resolve as find
    from ..setupcheck.check import check_openvla, open_openvla

    repo, dataset, key, env = run.path_of("repo"), run.path_of("dataset"), run.get("key"), run.get("env")
    ov = open_openvla(repo, key, env)
    reg = ov.registry()[key]
    ds = load(find(dataset, max_episodes=20, video=False, revision=run.get("revision"), hint=key),
              max_episodes=20, video=False)
    grip = run.get("gripper")
    res = check_openvla(ds, repo, key, env=env, explicit_gripper=[grip] if isinstance(grip, str) else grip,
                        closes_at=run.get("closes_at"))
    d, tokens = res.data, ov.token_range()
    def pair(what: str) -> tuple[float, float] | None:
        return (round(d[f"{what}_close"], 3), round(d[f"{what}_open"], 3)) if f"{what}_close" in d else None

    taught, robot = pair("taught"), pair("robot")
    return OpenVLARun(
        name=run.get("name") or os.path.basename(os.path.normpath(repo)), dataset=run.get("dataset"), key=key, env=env,
        transform=f"{reg.func} ({reg.file}:{reg.def_line})",
        train_steps=_line(res.lines, "train ") if taught else None, taught=taught,
        normalized=ov.gripper_normalization(key)[0], regression_head=ov.has_regression_head(),
        token_range=tokens[:2] if tokens else None,
        deploy_steps=_line(res.lines, "deploy ") if robot else None, deploy_file=ov.eval_script, robot=robot,
        why=_line(res.lines, "verdict "))


def _row(setting: str, good: str, bad: str, key_good: Any, key_bad: Any, source: str, to_test: str) -> Row:
    status = NOT_COMPARED if key_good is None or key_bad is None else SAME if key_good == key_bad else DIFFERS
    return Row(setting, good, bad, status, source, to_test if status == DIFFERS else None)


def compare(good: OpenVLARun, bad: OpenVLARun) -> list[Row]:
    def data(r: OpenVLARun) -> str:
        return f"{r.dataset} (key={r.key}, env={r.env})"

    def train(r: OpenVLARun) -> str:
        return (f"{r.transform}: {_UNCHECKED} ({r.why})" if r.taught is None else
                f"{r.transform}: {r.train_steps}; taught {r.taught[0]:.3g} while closing, {r.taught[1]:.3g} while open")

    def head(r: OpenVLARun) -> str:
        return f"normalized={r.normalized}, regression_head={r.regression_head}, token_range={r.token_range}"

    def deploy(r: OpenVLARun) -> str:
        if r.robot is None:
            return f"{_UNCHECKED} ({'no env in the run file' if not r.env else r.why})"
        return f"{r.deploy_steps}; the robot is sent {r.robot[0]:.3g} to close, {r.robot[1]:.3g} to open"

    def scale(r: OpenVLARun) -> tuple | None:
        return None if r.normalized is None else (r.normalized, r.regression_head, r.token_range)

    return [
        _row("Dataset and key", data(good), data(bad), (good.dataset, good.key, good.env), (bad.dataset, bad.key, bad.env),
             "stated in run file", f"Run with dataset={good.dataset}, key={good.key}, env={good.env}."),
        _row("Action transform", train(good), train(bad),
             good.taught and (good.transform.split(" ")[0], good.train_steps, good.taught),
             bad.taught and (bad.transform.split(" ")[0], bad.train_steps, bad.taught),
             both_sources(good.transform, bad.transform),
             f"In {bad.transform}, match the good run's gripper transform ({good.train_steps})."),
        _row("Gripper normalization and head", head(good), head(bad), scale(good), scale(bad),
             "configs.py / materialize.py / action_tokenizer.py",
             "Match the gripper normalization mask and action head configuration to the good run."),
        _row("Deploy code", deploy(good), deploy(bad), good.robot and (good.deploy_steps, good.robot),
             bad.robot and (bad.deploy_steps, bad.robot),
             both_sources(good.deploy_file or "no eval script found", bad.deploy_file or "no eval script found"),
             f"Match the eval deploy calls to {good.deploy_steps}."),
    ]
