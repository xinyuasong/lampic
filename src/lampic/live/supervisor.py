"""Per-episode live auditor and shift accumulator reusing lampic's existing checks."""

from __future__ import annotations

import os
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone

from .. import __version__
from ..checks import gripper, integrity, kinematics, norm, stats, sync
from ..checks import video as video_checks
from ..config import Thresholds
from ..context import build_context
from ..engine import _video_job
from ..schema import ERROR, INFO, WARN, Dataset, Episode, Finding, VideoFeatures

KEEP = "keep"
RERECORD = "re-record"
DISCARD = "discard"


def _fmt_ts(sec: float) -> str:
    sec = max(0.0, float(sec))
    return f"{int(sec // 60):02d}:{int(sec % 60):02d}"


def format_one_line(f: Finding, fps: float) -> str:
    """Turn a Finding into a short operator-friendly one-line reason."""
    cam = f.camera.split(".")[-1] if f.camera else None
    at = ""
    if f.frames is not None and fps > 0:
        at = f" at {_fmt_ts(f.frames[0] / fps)}"
    dur = ""
    if f.frames is not None and fps > 0 and f.frames[1] > f.frames[0]:
        dur = f" {(f.frames[1] - f.frames[0] + 1) / fps:.1f} s"

    if f.code == "video.frozen" and cam:
        return f"{cam} cam froze{dur}{at}"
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
    if f.code == "integrity.nan_inf":
        return f"{f.joint or 'signal'} NaN/Inf{at}"
    if f.code in ("idle.dead_episode", "idle.leading", "idle.trailing", "idle.live_stretch"):
        return f"idle{dur}{at}"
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
    "integrity.nan_inf", "integrity.stuck_zero", "integrity.frozen_encoder",
    "sign.inverted", "gripper.polarity_flip", "gripper.convention_mismatch",
    "spikes.glitch", "spikes.zero_dropout", "lag.desync",
)


def _reason_rank(f: Finding) -> tuple[int, int]:
    sev = -{ERROR: 2, WARN: 1, INFO: 0}.get(f.severity, 0)
    pri = _REASON_FIRST.index(f.code) if f.code in _REASON_FIRST else len(_REASON_FIRST)
    return (sev, pri)


def _reason_line(ranked: list[Finding], fps: float) -> str:
    """Up to two distinct problems of the top severity, e.g. 'top cam froze 2.0 s at 00:01; ...'."""
    if not ranked:
        return "clean"
    top = ranked[0].severity
    parts: list[str] = []
    for f in ranked:
        if f.severity != top:
            break
        line = format_one_line(f, fps)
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
        # operator discarded (they stay on disk until deleted with lerobot-edit-dataset).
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
        )
        ctx = build_context(ds)
        ctx.all_loaded = False

        # Run existing numeric checks on the rolling shift dataset, then filter to this episode
        all_f: list[Finding] = list(ep.load_findings)
        if load_findings:
            all_f += [f for f in load_findings if f.episode in (None, ep.index)]
        all_f += integrity.check_schema(ds, ctx)
        all_f += integrity.check_nan_inf(ds, ctx)
        all_f += integrity.check_frozen_encoder(ds, ctx)
        all_f += stats.check_flat(ds, ctx)
        all_f += norm.check_norm(ds, ctx, self.norm_stats)
        all_f += stats.check_idle(
            ds, ctx,
            deadband=self.th.idle_deadband,
            min_tail_s=self.th.idle_tail_s,
            min_tail_frac=self.th.idle_tail_frac,
        )
        all_f += kinematics.check_spikes(ds, ctx)
        all_f += kinematics.check_sign(ds, ctx)
        all_f += gripper.check_gripper(ds, ctx, self.target, self.grippers)

        # Decode ONLY this episode's videos in-process (no process-pool spawn overhead)
        if self.video and ep.videos:
            exp = ep.length if self._fmt == "lerobot" else None
            vfs: list[VideoFeatures] = []
            for ref in ep.videos:
                _, vf = _video_job((ep.index, ref, ep.fps, exp, self.th))
                vfs.append(vf)
            self._videos[ep.index] = vfs

            sees = video_checks.camera_sees_motion(ctx, self._videos, ds, self.th)
            # Single-episode fallback: if we only have 1 episode so far, check_video still runs
            # when the camera moves at least once in this episode
            for vf in vfs:
                if vf.camera not in sees and len(vf.diff) > 1 and float((vf.diff > self.th.frozen_diff).mean()) > 0.3:
                    sees[vf.camera] = True
            all_f += video_checks.check_video(ds, ctx, self._videos, self.th, sees)
            if len(self._videos) >= 2:
                all_f += video_checks.check_camera_swap(self._videos)
            roles, rf = video_checks.check_camera_roles(self._videos)
            all_f += rf
            lf, _ = sync.check_lag(ds, ctx, self._videos, self.th, roles)
            all_f += lf

        # Keep findings for this episode, plus dataset-level convention/role/load errors that affect it
        load_set = set(id(f) for f in (load_findings or ()))
        ep_f = [
            f for f in all_f
            if f.episode == ep.index
            or id(f) in load_set
            or (f.episode is None and f.severity == ERROR and f.code in (
                "gripper.convention_mismatch", "schema.camera_role_swap", "flat.quantile_blowup",
                "flat.norm_stats_stale",
            ))
        ]
        # Merge any live streaming findings not already represented by code
        if stream_findings:
            seen_codes = {(f.code, f.camera, f.joint) for f in ep_f}
            for sf in stream_findings:
                key = (sf.code, sf.camera, sf.joint)
                if key not in seen_codes:
                    ep_f.append(sf)
                    seen_codes.add(key)

        has_error = any(f.severity == ERROR for f in ep_f)
        has_warn = any(f.severity == WARN for f in ep_f)
        if has_error or (self.fail_on == WARN and has_warn):
            verdict = "fail"
        elif has_warn:
            verdict = "warn"
        else:
            verdict = "pass"

        # Pick highest-severity finding for the one-line operator summary
        ranked = sorted(ep_f, key=_reason_rank)
        reason = _reason_line(ranked, ep.fps)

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

    def record_decision(self, summary: EpisodeSummary, decision: str) -> None:
        if decision not in (KEEP, RERECORD, DISCARD):
            raise ValueError(f"invalid decision {decision!r}")
        summary.decision = decision

    def delete_discarded_command(self) -> str | None:
        """lerobot-edit-dataset command that removes the discarded takes from the dataset."""
        if not self.discarded_dataset_episodes or not self.dataset_root:
            return None
        ids = ", ".join(str(i) for i in sorted(set(self.discarded_dataset_episodes)))
        repo = self.repo_id or "local/dataset"
        return (f'lerobot-edit-dataset --repo_id {repo} --root "{os.path.abspath(self.dataset_root)}" '
                f'--operation.type delete_episodes --operation.episode_indices "[{ids}]"')

    def shift_stats(self) -> dict:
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
            "delete_discarded_command": self.delete_discarded_command(),
            "episodes": [r.to_json() for r in self.records],
        }
