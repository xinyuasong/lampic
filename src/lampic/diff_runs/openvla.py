"""Two OpenVLA setups: the dataset key, what the training code does to the gripper, and what the eval code sends."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from .row import DIFFERS, NOT_COMPARED, SAME, Row, both_sources
from .runfile import RunFile

if TYPE_CHECKING:
    from ..setupcheck.openvla import OpenVLA

_UNCHECKED = "not checked"
Arm = list[np.ndarray] | None               # None: the code could not be replayed


@dataclass
class OpenVLARun:
    name: str
    dataset: str
    revision: str | None
    dataset_at: str | None                  # the folder the run file means, or the name on the Hub
    key: str
    env: str | None
    transform: str                          # function (file:line)
    train_steps: str | None                 # None: the code could not be replayed on this recording
    train_code: list[str]
    taught: tuple[float, float] | None      # while closing, while open
    normalized: bool | None
    regression_head: bool
    token_range: tuple[float, float] | None
    deploy_steps: str | None
    deploy_code: list[str]
    deploy_file: str | None
    robot: tuple[float, float] | None       # what the robot is sent, closing and open
    why: str                                # the setup-check verdict: says why something wasn't replayed
    code: OpenVLA
    recording: list[tuple[np.ndarray, np.ndarray | None]]       # the action and state of its episodes

    def teaches(self, recording: list[tuple[np.ndarray, np.ndarray | None]]) -> Arm:
        """The arm values this run's transform makes of RECORDING."""
        return _arm(lambda x: self.code.train_action(self.key, *x)[0], recording) if self.taught else None

    def sends(self, width: int) -> Arm:
        """The arm values its eval code sends for a few made-up answers of the model, gripper closed and open."""
        said = [np.append(np.linspace(-0.6, 0.5, width - 1) * sign, grip) for sign in (1, -0.5) for grip in (0.0, 1.0)]
        return _arm(lambda x: self.code.deploy_action(x)[0][None], said) if self.robot else None


def _arm(replay: Any, inputs: list) -> Arm:
    from ..setupcheck.pyreplay import Unsupported

    try:
        return [np.asarray(replay(x), dtype=float)[:, :-1] for x in inputs]
    except (Unsupported, IndexError, ValueError, TypeError):      # or code that was written for an arm with other columns
        return None


def _arm_differs(good: Arm, bad: Arm) -> str | None:
    """Where the arm values of the two are furthest apart. "": they could not be compared. None: nowhere."""
    if good is None or bad is None:
        return ""
    worst, said = 0.0, None
    for x, y in zip(good, bad, strict=True):        # one episode at a time: a recording can hold two robots
        if not x.size and not y.size:
            continue
        if x.shape[1] != y.shape[1]:
            return f"the arm has {y.shape[1]} columns, not {x.shape[1]}" if x.shape[1] and y.shape[1] else ""
        if x.shape != y.shape:
            return f"{len(y)} rows of an episode are left, not {len(x)}"
        gap = np.where((x == y) | (np.isnan(x) & np.isnan(y)), 0.0, np.abs(x - y))
        gap = np.where(np.isnan(gap), np.inf, gap)
        known = np.abs(x[np.isfinite(x)])
        if gap.max() > max(worst, 1e-6 * max(1.0, float(known.max()) if known.size else 0.0)):
            row, col = np.unravel_index(int(gap.argmax()), gap.shape)
            worst = float(gap.max())
            said = f"the arm values differ, for example {y[row, col]:.3g} instead of {x[row, col]:.3g} in action column {col}"
    return said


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
        name=run.get("name") or os.path.basename(os.path.normpath(repo)), dataset=run.get("dataset"),
        revision=run.get("revision"), dataset_at=run.identity("dataset"), key=key, env=env,
        transform=f"{reg.func} ({reg.file}:{reg.def_line})",
        train_steps=_line(res.lines, "train ") if taught else None,
        train_code=d.get("transform_code", []), taught=taught,
        normalized=ov.gripper_normalization(key)[0], regression_head=ov.has_regression_head(),
        token_range=tokens[:2] if tokens else None,
        deploy_steps=_line(res.lines, "deploy ") if robot else None, deploy_code=d.get("deploy_code", []),
        deploy_file=ov.eval_script, robot=robot, why=_line(res.lines, "verdict "), code=ov,
        recording=[(e.action, e.state) for e in ds.episodes if e.action is not None and len(e.action)])


def _row(setting: str, good: str, bad: str, key_good: Any, key_bad: Any, source: str, to_test: str) -> Row:
    status = NOT_COMPARED if key_good is None or key_bad is None else SAME if key_good == key_bad else DIFFERS
    return Row(setting, good, bad, status, source, to_test if status == DIFFERS else None)


def compare(good: OpenVLARun, bad: OpenVLARun) -> list[Row]:
    one_name = good.dataset == bad.dataset and good.dataset_at != bad.dataset_at        # two folders: say which

    def data(r: OpenVLARun) -> str:
        return (r.dataset_at if one_name else r.dataset) + (f" @ {r.revision}" if r.revision else "")

    def dataset(r: OpenVLARun) -> str:
        return f"{data(r)} (key={r.key}, env={r.env})"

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

    # Both transforms on one recording, and both eval scripts on the same answers of the model.
    width = good.recording[0][0].shape[1] if good.recording else 7
    taught = _arm_differs(good.teaches(good.recording), bad.teaches(good.recording))
    sent = _arm_differs(good.sends(width), bad.sends(width))

    def arm(row: Row, differs: str | None) -> Row:
        if row.status == NOT_COMPARED or differs is None:
            return row
        row.bad += f"; {differs or 'the arm values could not be compared'}"
        if differs and row.status == SAME:
            row.status = DIFFERS
            row.to_test = "Make the arm part of the bad run's code do what the good run's does."
        elif not differs and row.status == SAME:
            row.status = NOT_COMPARED
        return row

    return [
        _row("Dataset and key", dataset(good), dataset(bad), (good.dataset_at, good.revision, good.key, good.env),
             (bad.dataset_at, bad.revision, bad.key, bad.env), "stated in run file",
             f"Run with dataset={data(good)}, key={good.key}, env={good.env}."),
        arm(_row("Action transform", train(good), train(bad),
                 good.taught and (good.transform.split(" ")[0], good.train_code, good.taught),
                 bad.taught and (bad.transform.split(" ")[0], bad.train_code, bad.taught),
                 both_sources(good.transform, bad.transform),
                 f"In {bad.transform}, match the good run's gripper transform ({good.train_steps})."), taught),
        _row("Gripper normalization and head", head(good), head(bad), scale(good), scale(bad),
             "configs.py / materialize.py / action_tokenizer.py",
             "Match the gripper normalization mask and action head configuration to the good run."),
        arm(_row("Deploy code", deploy(good), deploy(bad), good.robot and (good.deploy_code, good.robot),
                 bad.robot and (bad.deploy_code, bad.robot),
                 both_sources(good.deploy_file or "no eval script found", bad.deploy_file or "no eval script found"),
                 f"Match the eval deploy calls to {good.deploy_steps}."), sent),
    ]
