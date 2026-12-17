"""Runs all checks on a loaded dataset. Video decoding is spread over worker processes."""

from __future__ import annotations

import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from . import video_decode as vd
from .checks import gripper, integrity, kinematics, norm, split, stats, sync
from .checks import video as video_checks
from .checks._util import _runs
from .config import Thresholds
from .context import Context, build_context
from .schema import ERROR, SEVERITY_RANK, Dataset, Finding, VideoFeatures

CHECKS = [
    ("schema", "Schema / key swaps"),
    ("integrity", "NaN/Inf and frozen encoders"),
    ("flat", "q01/q99 normalisation blow-ups, stale stats"),
    ("idle", "Dead-band idle tails"),
    ("spikes", "Joint velocity/jerk spikes"),
    ("video", "Black / frozen / dropped frames"),
    ("lag", "Camera-to-joint lag (ms)"),
    ("sign", "Command/measured sign and calibration"),
    ("gripper", "Gripper open/close convention"),
    ("split", "Train/validation split risks"),
]


@dataclass
class AuditResult:
    dataset: Dataset
    ctx: Context
    findings: list[Finding]
    lag: list[sync.LagEstimate]
    videos: dict[int, list[VideoFeatures]]
    thresholds: Thresholds
    seconds: float
    checks_run: list[str] = field(default_factory=list)

    def episode_findings(self, ep: int) -> list[Finding]:
        return [f for f in self.findings if f.episode == ep]

    @property
    def quarantined(self) -> list[int]:
        return sorted({f.episode for f in self.findings if f.episode is not None and f.severity == ERROR})

    @property
    def warned(self) -> list[int]:
        q = set(self.quarantined)
        return sorted({f.episode for f in self.findings
                       if f.episode is not None and f.severity == "warn" and f.episode not in q})

    def failed(self, fail_on: str = ERROR) -> bool:
        lim = SEVERITY_RANK[fail_on]
        return any(SEVERITY_RANK[f.severity] >= lim for f in self.findings)


def _video_job(args) -> tuple[int, VideoFeatures]:
    ei, ref, fps, expected, th = args
    if ref.kind == "mp4":
        dec = vd.decode_mp4(ref.path, ref.from_ts, ref.to_ts, fps)
    elif ref.kind == "hdf5":
        dec = vd.decode_hdf5(ref.path, ref.dataset_path, fps,
                             timestamps=ref.timestamps, compress_len=ref.compress_len)
    else:
        dec = vd.decode_frames(ref.frames or [])
    luma, lstd, diff, flow, cells, coh = vd.frame_signals(dec)
    n = len(dec.t)
    cand: set[int] = set()
    for a, b in _runs(lstd < th.uniform_std)[:5]:
        cand.update([a, b])
    still = diff <= max(th.frozen_diff, 0.05)
    if n:
        still[0] = False
    for a, b in _runs(still)[:5]:
        if b - a + 2 >= th.frozen_min_frames:
            cand.update([max(a - 1, 0), (a + b) // 2, b])
    if n > 2:
        period = 1.0 / fps if ref.kind in ("mp4", "hdf5") else float(np.median(np.diff(dec.t)))
        for i in np.nonzero(np.diff(dec.t) > th.video_gap_periods * period)[0][:3]:
            cand.update([int(i), int(i) + 1])
    thumbs = {i: vd.jpeg(dec.thumbs[i]) for i in sorted(cand) if i < n}
    strip_idx = np.linspace(0, n - 1, 6).round().astype(int).tolist() if n >= 6 else list(range(n))
    strip = [(i, vd.jpeg(dec.thumbs[i], 70)) for i in strip_idx]
    changing = None
    if n >= 10:
        G = np.stack([vd._norm_light(g) for g in dec.gray[::2]]).astype(np.float32)  # flicker-proof
        changing = float((G.std(axis=0) > 8.0).mean())
    mean_img = None
    if n:
        acc = np.zeros((12, 16, 3), dtype=np.float64)
        step = max(1, n // 60)
        k = 0
        for i in range(0, n, step):
            acc += vd.cv2.resize(dec.thumbs[i], (16, 12), interpolation=vd.cv2.INTER_AREA)
            k += 1
        mean_img = (acc / k).astype(np.float32)
    vf = VideoFeatures(camera=ref.key, kind=ref.kind, t=dec.t, luma=luma, luma_std=lstd, diff=diff,
                       flow=flow, flow_cells=cells, flow_coh=coh, changing=changing, expected=expected, errors=dec.errors, thumbs=thumbs, strip=strip,
                       mean_img=mean_img)
    return ei, vf


def run_audit(ds: Dataset, th: Thresholds | None = None, workers: int | None = None,
              video: bool = True, all_loaded: bool = True, progress=None,
              target: str | None = None, grippers: list[str] | None = None,
              norm_stats: dict | None = None) -> AuditResult:
    th = th or Thresholds()
    t0 = time.time()
    ctx = build_context(ds)
    ctx.all_loaded = all_loaded
    findings: list[Finding] = list(ds.load_findings)
    findings += integrity.check_schema(ds, ctx)
    findings += integrity.check_nan_inf(ds, ctx)
    findings += integrity.check_frozen_encoder(ds, ctx)
    findings += stats.check_flat(ds, ctx)
    findings += norm.check_norm(ds, ctx, norm_stats)
    findings += stats.check_idle(ds, ctx, deadband=th.idle_deadband, min_tail_s=th.idle_tail_s,
                                 min_tail_frac=th.idle_tail_frac)
    findings += kinematics.check_spikes(ds, ctx)
    findings += kinematics.check_sign(ds, ctx)
    findings += gripper.check_gripper(ds, ctx, target, grippers, th.gripper_overload_gap, th.gripper_overload_s)
    findings += stats.check_stats_file(ds, ctx)
    checks_run = ["schema", "integrity", "flat", "idle", "spikes", "sign", "gripper"]

    videos: dict[int, list[VideoFeatures]] = {}
    lag: list[sync.LagEstimate] = []
    jobs = []
    if video:
        for ep in ds.episodes:
            for ref in ep.videos:
                exp = ep.length if ds.fmt in ("lerobot", "hdf5") else None
                jobs.append((ep.index, ref, ep.fps, exp, th))
    if jobs:
        workers = workers or max(1, min(os.cpu_count() or 1, 8))
        done = 0
        def _run_serial():
            nonlocal done
            for ei, vf in map(_video_job, jobs):
                videos.setdefault(ei, []).append(vf)
                done += 1
                if progress:
                    progress(done, len(jobs))

        if workers == 1:
            _run_serial()
        else:
            try:
                # spawn, not fork: forking a process that already runs decoder threads can deadlock
                with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
                    for ei, vf in pool.map(_video_job, jobs, chunksize=1):
                        videos.setdefault(ei, []).append(vf)
                        done += 1
                        if progress:
                            progress(done, len(jobs))
            except PermissionError:
                _run_serial()
        sees = video_checks.camera_sees_motion(ctx, videos, ds, th)
        findings += video_checks.check_video(ds, ctx, videos, th, sees)
        findings += video_checks.check_camera_swap(videos)
        roles, rf = video_checks.check_camera_roles(videos)
        findings += rf
        lf, lag = sync.check_lag(ds, ctx, videos, th, roles)
        findings += lf
        checks_run += ["video", "lag"]
    else:
        roles = {}
    findings += split.check_split(ds, ctx, videos, roles)
    checks_run.append("split")
    return AuditResult(ds, ctx, findings, lag, videos, th, time.time() - t0, checks_run)
