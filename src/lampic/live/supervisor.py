"""Per-episode live auditor and shift accumulator reusing lampic's existing checks."""

from __future__ import annotations

import ntpath
import os
import posixpath
import re
import shlex
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import NamedTuple

import numpy as np

from .. import __version__
from ..checks import integrity, norm, sync
from ..checks import video as video_checks
from ..checks._util import action_is_delta, row_clock
from ..config import Thresholds
from ..context import Context, build_context, no_place
from ..engine import Checks, _drop_misshapen, _expected_pictures, _video_job, joint_checks
from ..schema import ERROR, INFO, WARN, Dataset, Episode, Finding, VideoFeatures, declared_camera_fps
from .stream import own_command

KEEP = "keep"
RERECORD = "re-record"
DISCARD = "discard"
LOCAL_REPO_ID = "local/dataset"


class DeleteCommand(NamedTuple):
    text: str               # to be pasted into a terminal
    open_in: str | None     # the folder to open that terminal in, None for any
    result: str             # the folder it writes


def delete_command(root: str, repo_id: str, episodes: list[int], windows: bool) -> DeleteCommand:
    """The lerobot-edit-dataset command that copies the dataset in ROOT without EPISODES to a new folder beside it.

    Never in place: LeRobot would first delete what an earlier edit left in ROOT_old, and move a folder that a terminal
    may be open in. Without --new_root the copy would end up in LeRobot's cache folder.

    Windows has two shells. Inside double quotes both take a name as it is, except for the characters below: they start
    a variable or a command in one of them, or end the quotes. A path with those is not made part of the command."""
    path = ntpath if windows else posixpath

    def unsafe(name: str) -> bool:
        return windows and re.search('[$`%"\u201c\u201d\u201e]', name) is not None

    open_in = root if unsafe(root) else None
    result = base = path.join(path.dirname(root), "kept") if open_in else f"{root}_kept"
    i = 2
    while os.path.lexists(result):
        result, i = f"{base}{i}", i + 1
    source, target = (".", f"../{path.basename(result)}") if open_in else (root, result)
    words = ["lerobot-edit-dataset", "--repo_id", LOCAL_REPO_ID if unsafe(repo_id) else repo_id, "--root", source,
             "--new_root", target, "--operation.type", "delete_episodes",
             "--operation.episode_indices", str(sorted(set(episodes)))]
    if not windows:
        return DeleteCommand(shlex.join(words), open_in, result)
    quoted = [w if re.fullmatch(r"[A-Za-z0-9_./:\\-]+", w) else f'"{w}"' for w in words]
    return DeleteCommand(" ".join(quoted), open_in, result)


def _fmt_ts(sec: float) -> str:
    sec = max(0.0, float(sec))
    return f"{int(sec // 60):02d}:{int(sec % 60):02d}"


def format_one_line(f: Finding, fps: float, clock: np.ndarray | None = None) -> str:
    """Turn a Finding into a short operator-friendly one-line reason. CLOCK: the second at which each row begins, and the last
    one ends, for a recording in which rows are missing. No picture needs to be missing there."""
    if f.camera or f.code.startswith("video."):
        clock = None

    def second(row: int) -> float:
        return row / fps if clock is None or not len(clock) else float(clock[min(max(row, 0), len(clock) - 1)])

    cam = f.camera.split(".")[-1] if f.camera else None
    at = ""
    if f.frames is not None and fps > 0:
        at = f" at {_fmt_ts(second(f.frames[0]))}"
    dur = ""
    if f.frames is not None and fps > 0 and f.frames[1] > f.frames[0]:
        dur = f" {second(f.frames[1] + 1) - second(f.frames[0]):.1f} s"

    if f.code == "video.frozen":
        return f"{cam + ' cam' if cam else 'all cameras'} froze{dur}{at}"
    if f.code == "video.black" and cam:
        return f"{cam} cam black/blank{dur}{at}"
    if f.code == "video.dropped_frames" and cam:
        return f"{cam} cam dropped frames{at}"
    if f.code == "video.missing_frames" and cam:
        return f"{cam} cam missing frames"
    if f.code == "lag.desync" and cam:
        val = f" {f.value:+.0f} ms" if f.value is not None else ""
        return f"{cam} cam desync{val}"
    if f.code == "gripper.polarity_flip":
        return f"gripper {f.joint or ''} polarity flipped".strip()
    if f.code == "gripper.convention_mismatch":
        return f"gripper {f.joint or ''} mismatches target convention".strip()
    if f.code == "sign.inverted":
        return f"{f.joint or 'joint'} command/state sign inverted"
    if f.code == "integrity.stuck_zero":
        return f"{f.joint or 'encoder'} stuck at 0.0{dur}{at}"
    if f.code == "integrity.frozen_encoder":
        return f"{f.joint or 'encoder'} frozen{dur}{at}"
    if f.code == "integrity.froze_then_jumped":
        then = f" at {_fmt_ts(second(f.frames[1] + 1))}" if f.frames is not None and fps > 0 else ""
        return f"joint readings froze{dur}, then jumped{then}"
    if f.code == "integrity.nan_inf":
        return f"{f.joint or 'signal'} NaN/Inf{at}"
    if f.code in ("idle.dead_episode", "idle.leading", "idle.trailing", "idle.live_stretch"):
        return f"idle{dur}{at}"
    if f.code == "idle.command_ignored":
        return "robot never moved, but its command did"
    if f.code in ("spikes.glitch", "spikes.zero_dropout", "spikes.step"):
        return f"{f.joint or 'joint'} spike/dropout{at}"
    if f.code in ("schema.camera_swap", "schema.camera_role_swap"):
        return f"camera keys swapped ({cam or 'check wiring'})"
    if f.code == "schema.key_swap":
        return f"joint/action key swap ({f.joint or 'check wiring'})"
    # Fallback: truncate existing message cleanly
    msg = f.message.strip()
    return msg if len(msg) <= 88 else msg[:85] + "..."


# For the operator's one-line reason: errors first, and among them the direct observations
# (a frozen picture, a flipped sign) before the cross-joint inferences they can trigger
# (a flipped gripper also makes its action look like it tracks another joint: schema.key_swap).
_REASON_FIRST = (
    "video.frozen", "video.black", "video.uniform", "video.dropped_frames", "video.missing_frames",
    "integrity.nan_inf", "integrity.stuck_zero", "integrity.froze_then_jumped", "integrity.frozen_encoder",
    "sign.inverted", "gripper.polarity_flip", "gripper.convention_mismatch",
    "spikes.glitch", "spikes.zero_dropout", "lag.desync",
)


def _reason_rank(f: Finding) -> tuple[int, int]:
    sev = -{ERROR: 2, WARN: 1, INFO: 0}.get(f.severity, 0)
    pri = _REASON_FIRST.index(f.code) if f.code in _REASON_FIRST else len(_REASON_FIRST)
    return (sev, pri)


def _reason_line(ranked: list[Finding], fps: float, clock: np.ndarray | None = None) -> str:
    """Up to two distinct problems of the top severity, e.g. 'top cam froze 2.0 s at 00:01; ...'."""
    if not ranked:
        return "clean"
    top = ranked[0].severity
    parts: list[str] = []
    for f in ranked:
        if f.severity != top:
            break
        line = format_one_line(f, fps, clock)
        if line not in parts:
            parts.append(line)
    more = len(parts) - 2
    return "; ".join(parts[:2]) + (f" (+{more} more)" if more > 0 else "")


@dataclass
class EpisodeSummary:
    episode: int
    label: str | None
    duration_s: float
    audit_s: float
    verdict: str                    # "pass" | "warn" | "fail"
    reason: str
    findings: list[Finding] = field(default_factory=list)
    decision: str = KEEP            # "keep" | "re-record" | "discard"
    fps: float = 30.0
    dataset_episode: int | None = None  # index the take got in the dataset once saved (None = not saved)
    recorded_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))

    def to_json(self) -> dict:
        return {
            "episode": self.episode,
            "label": self.label,
            "duration_s": round(self.duration_s, 2),
            "fps": self.fps,
            "audit_s": round(self.audit_s, 3),
            "verdict": self.verdict,
            "reason": self.reason,
            "decision": self.decision,
            "dataset_episode": self.dataset_episode,
            "recorded_utc": self.recorded_utc,
            "findings": [f.to_json() for f in self.findings],
        }


class LiveSupervisor:
    """Audits each saved episode incrementally in <3s by reusing existing lampic checks.

    Maintains a rolling cache of decoded VideoFeatures and Episodes from the current shift
    so dataset-relative scales (joint motion p95, camera motion baseline, typical lag,
    gripper polarity consensus) tighten automatically as episodes accumulate without
    re-decoding older videos.
    """

    def __init__(
        self,
        source: str,
        th: Thresholds | None = None,
        video: bool = True,
        target: str | None = None,
        grippers: list[str] | None = None,
        norm_stats: dict | None = None,
        fail_on: str = ERROR,
        max_history: int = 24,
    ) -> None:
        self.source = source
        self.th = th or Thresholds()
        self.video = video
        self.target = target
        self.grippers = grippers
        self.norm_stats = norm_stats
        self.fail_on = fail_on
        self.max_history = max_history

        self.started_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        self._episodes: list[Episode] = []
        self._videos: dict[int, list[VideoFeatures]] = {}
        self._labels: dict[int, str] = {}
        self._fmt: str = "lerobot"
        self._version: str = "live"
        self._robot_type: str | None = None
        self._features: dict = {}
        self.records: list[EpisodeSummary] = []
        # Set by the lerobot-record hook: where the takes went, and which saved episodes the
        # operator discarded (they stay in the dataset: see delete_command).
        self.dataset_root: str | None = None
        self.repo_id: str | None = None
        self.discarded_dataset_episodes: list[int] = []

    def audit_episode(
        self,
        ep: Episode,
        fmt: str = "lerobot",
        version: str = "live",
        robot_type: str | None = None,
        features: dict | None = None,
        label: str | None = None,
        stream_findings: list[Finding] | None = None,
        load_findings: list[Finding] | None = None,
    ) -> EpisodeSummary:
        """Audit a single newly saved episode against the rolling shift history."""
        t0 = time.perf_counter()
        self._fmt = fmt
        self._version = version
        if robot_type:
            self._robot_type = robot_type
        if features:
            self._features = features
        if label:
            self._labels[ep.index] = label

        # Replace if re-recording the same episode index
        self._episodes = [e for e in self._episodes if e.index != ep.index]
        self._episodes.append(ep)
        if len(self._episodes) > self.max_history:
            dropped = self._episodes[:-self.max_history]
            self._episodes = self._episodes[-self.max_history:]
            for d in dropped:
                self._videos.pop(d.index, None)

        ds = Dataset(
            root=self.source,
            fmt=self._fmt,
            version=self._version,
            fps=ep.fps,
            episodes=list(self._episodes),
            features=self._features,
            robot_type=self._robot_type,
            episode_labels=dict(self._labels),
            grippers=self.grippers or None,
        )
        # A check that fails is a warning here: a bug in Lampic must not throw an operator's take away.
        checks = Checks([*ep.load_findings, *(load_findings or ())], severity=WARN)
        ds, odd = _drop_misshapen(ds)
        checks.findings += odd
        ctx = checks.value("schema", build_context, ds, otherwise=Context(fps=ep.fps))
        ctx.all_loaded = False
        checks.run("schema", integrity.check_schema, ds, ctx)
        ds = integrity.with_filled_clocks(ds)
        checks.run("integrity", integrity.check_nan_inf, ds, ctx)
        joint_checks(checks, ds, ctx, self.th, self.target, self.grippers, self.norm_stats)
        checks.run("flat", norm.check_take, ep, self.norm_stats)
        if self.video and ep.videos:
            self._camera_checks(checks, ep, ds, ctx)

        given = {id(f) for f in load_findings or ()}
        ep_f = [f for f in checks.findings if f.episode == ep.index or f.episode is None and (
            id(f) in given or f.code.endswith(".check_failed") or f.severity == ERROR and (
                f.code in ("gripper.convention_mismatch", "schema.camera_role_swap") or ep.index in (f.episodes or ())))]
        # Merge any live streaming findings not already represented by code
        if stream_findings:
            seen_codes = {(f.code, f.camera, f.joint) for f in ep_f}
            told = [str(n) for n in ep.names.get("action") or []]
            read = [str(n) for n in ep.names.get("observation.state") or []]
            for sf in stream_findings:
                if sf.code == "integrity.frozen_encoder" and told:      # compared with a speed or a step, which is no place
                    own = own_command(read.index(sf.joint), read, told) if sf.joint in read else len(told)
                    if own < len(told) and no_place(told[own]) or not any(map(no_place, told)) and action_is_delta(ds):
                        continue
                key = (sf.code, sf.camera, sf.joint)
                if key not in seen_codes:
                    ep_f.append(sf)
                    seen_codes.add(key)

        has_error = any(f.severity == ERROR for f in ep_f)
        has_warn = any(f.severity == WARN for f in ep_f)
        if has_error or (self.fail_on == WARN and any(f.severity == WARN and not f.code.endswith(".check_failed") for f in ep_f)):
            verdict = "fail"
        elif has_warn:
            verdict = "warn"
        else:
            verdict = "pass"

        # Pick highest-severity finding for the one-line operator summary
        ranked = sorted(ep_f, key=_reason_rank)
        reason = _reason_line(ranked, ep.fps, row_clock(ep) if ep.fps > 0 else None)

        duration_s = float(ep.length / ep.fps) if ep.fps > 0 else 0.0
        audit_s = time.perf_counter() - t0
        summary = EpisodeSummary(
            episode=ep.index,
            label=label,
            duration_s=duration_s,
            fps=float(ep.fps),
            audit_s=audit_s,
            verdict=verdict,
            reason=reason,
            findings=ep_f,
        )
        self.records.append(summary)
        return summary

    def _camera_checks(self, checks: Checks, ep: Episode, ds: Dataset, ctx: Context) -> None:
        """Decode this take's videos, in this process (starting workers takes longer), and check them with the ones
        of the takes before it."""
        vfs: list[VideoFeatures] = []
        for ref in ep.videos:
            got = checks.value("video", _video_job, (ep.index, ref, ep.fps, _expected_pictures(self._fmt, ep),
                                                     declared_camera_fps(self._features, ref.key), self.th), otherwise=None)
            if got is not None:
                vfs.append(got[1])
        self._videos[ep.index] = vfs
        videos = {e.index: self._videos[e.index] for e in ds.episodes if e.index in self._videos}
        sees = checks.value("video", video_checks.camera_sees_motion, ctx, videos, ds, self.th, otherwise={})
        # the first takes: one in which the camera's picture changes most of the time is enough
        for vf in vfs:
            if vf.camera not in sees and len(vf.diff) > 1 and float((vf.diff > self.th.frozen_diff).mean()) > 0.3:
                sees[vf.camera] = True
        checks.run("video", video_checks.check_video, ds, ctx, videos, self.th, sees)
        checks.run("video", video_checks.check_hung_cameras, ds, ctx, videos, self.th, checks.findings)
        if len(videos) >= 2:
            checks.run("video", video_checks.check_camera_swap, videos, ds=ds)
        roles, rf = checks.value("video", video_checks.check_camera_roles, videos, otherwise=({}, []))
        checks.findings += rf
        checks.findings += checks.value("lag", sync.check_lag, ds, ctx, videos, self.th, roles, otherwise=([], []))[0]

    def record_load_failure(
        self,
        episode: int,
        error: str,
        label: str | None = None,
    ) -> EpisodeSummary:
        """Record a take that could not be loaded as a failed take so it is reported once."""
        finding = Finding(
            "schema", "schema.unreadable_episode", ERROR,
            f"could not load take: {error}", episode=episode,
        )
        summary = EpisodeSummary(
            episode=episode,
            label=label,
            duration_s=0.0,
            fps=0.0,
            audit_s=0.0,
            verdict="fail",
            reason=f"could not load take: {error}",
            findings=[finding],
        )
        self.records.append(summary)
        return summary

    def record_unchecked(self, episode: int, duration_s: float, fps: float, error: str,
                         label: str | None = None) -> EpisodeSummary:
        """Note a take that Lampic itself failed on. It is kept: nothing says that the recording is bad."""
        reason = f"Lampic could not check this take ({error}). Please report this as a bug"
        summary = EpisodeSummary(
            episode=episode, label=label, duration_s=duration_s, fps=fps, audit_s=0.0, verdict="warn", reason=reason,
            findings=[Finding("schema", "schema.check_failed", WARN, reason, episode=episode)],
        )
        self.records.append(summary)
        return summary

    def record_decision(self, summary: EpisodeSummary, decision: str) -> None:
        if decision not in (KEEP, RERECORD, DISCARD):
            raise ValueError(f"invalid decision {decision!r}")
        summary.decision = decision
        if decision != KEEP:      # the next takes are compared with the ones that stay
            self._episodes = [e for e in self._episodes if e.index != summary.episode]
            self._videos.pop(summary.episode, None)

    def shift_stats(self) -> dict:
        command = None
        if self.discarded_dataset_episodes and self.dataset_root:
            command = delete_command(os.path.abspath(self.dataset_root), self.repo_id or LOCAL_REPO_ID,
                                     self.discarded_dataset_episodes, windows=os.name == "nt")
        total = len(self.records)
        kept = sum(1 for r in self.records if r.decision == KEEP)
        rerecorded = sum(1 for r in self.records if r.decision == RERECORD)
        discarded = sum(1 for r in self.records if r.decision == DISCARD)
        passed = sum(1 for r in self.records if r.verdict == "pass")
        warned = sum(1 for r in self.records if r.verdict == "warn")
        failed = sum(1 for r in self.records if r.verdict == "fail")

        total_s = sum(r.duration_s for r in self.records)
        usable_s = sum(r.duration_s for r in self.records if r.decision == KEEP and r.verdict != "fail")
        yield_pct = round(100.0 * usable_s / total_s, 1) if total_s > 0 else 0.0

        cause_counts: Counter[str] = Counter()
        cause_examples: dict[str, str] = {}
        for r in self.records:
            seen_in_ep: set[str] = set()
            for f in r.findings:
                if f.severity in (ERROR, WARN) and f.code not in seen_in_ep:
                    seen_in_ep.add(f.code)
                    cause_counts[f.code] += 1
                    cause_examples.setdefault(f.code, format_one_line(f, r.fps))

        ranked_causes = [
            {
                "code": code,
                "count": cnt,
                "pct": round(100.0 * cnt / total, 1) if total else 0.0,
                "example": cause_examples.get(code, ""),
            }
            for code, cnt in cause_counts.most_common()
        ]
        audit_times = sorted(r.audit_s for r in self.records)
        median_audit = audit_times[len(audit_times) // 2] if audit_times else 0.0

        return {
            "tool_version": __version__,
            "source": self.source,
            "started_utc": self.started_utc,
            "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "episodes_recorded": total,
            "episodes_kept": kept,
            "episodes_rerecorded": rerecorded,
            "episodes_discarded": discarded,
            "episodes_passed": passed,
            "episodes_warned": warned,
            "episodes_failed": failed,
            "total_minutes": round(total_s / 60.0, 2),
            "usable_minutes": round(usable_s / 60.0, 2),
            "yield_pct": yield_pct,
            "median_audit_s": round(median_audit, 3),
            "ranked_causes": ranked_causes,
            "dataset_root": self.dataset_root,
            "discarded_dataset_episodes": list(self.discarded_dataset_episodes),
            "delete_discarded_command": command and command.text,
            "delete_discarded_in": command and command.open_in,
            "delete_discarded_to": command and command.result,
            "episodes": [r.to_json() for r in self.records],
        }
