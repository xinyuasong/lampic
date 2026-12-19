"""Runs all checks on a loaded dataset. Video decoding is spread over worker processes."""

from __future__ import annotations

import dataclasses
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np


class _LazyVideo:
    """video_decode needs OpenCV (the "video" extra); import it only when a camera is decoded."""

    def __getattr__(self, name):
        from . import video_decode

        return getattr(video_decode, name)


vd = _LazyVideo()
from .checks import gripper, integrity, kinematics, norm, split, stats, sync
from .checks import video as video_checks
from .checks._util import _runs
from .config import Thresholds
from .context import Context, build_context
from .schema import ERROR, INFO, SEVERITY_RANK, WARN, Dataset, Finding, VideoFeatures

CHECKS = [
    ("schema", "Broken or mislabelled columns"),
    ("integrity", "Bad values, stuck sensors, duplicates"),
    ("flat", "Normalisation stats that blow up"),
    ("idle", "Robot not moving"),
    ("spikes", "Glitches and spikes"),
    ("video", "Bad video (black, frozen, lost or torn frames)"),
    ("lag", "Camera late vs joints"),
    ("sign", "Command and reading disagree"),
    ("gripper", "Gripper direction"),
    ("split", "Train/validation split risks"),
]

CHECK_LABELS: dict[str, str] = dict(CHECKS)


def check_plain_name(code_or_check: str) -> str:
    """Map a check key or finding code (e.g. 'idle.leading') to its plain-English check name."""
    key = code_or_check.split(".", 1)[0]
    if key in CHECK_LABELS:
        return CHECK_LABELS[key]
    raise KeyError(f"unknown check family {key!r} (from {code_or_check!r})")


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
    px, torn = vd.frame_extras(dec)
    for k, L in torn:
        # a torn burst is a jump away and back, not motion: keep it out of the flow-based checks
        # (scene change, camera lag), which would read it as something moving in view
        for i in range(k, k + L + 1):
            if 0 < i < len(flow):
                flow[i], cells[i], coh[i], px[i] = flow[k - 1], cells[k - 1], coh[k - 1], px[k - 1]
    n = len(dec.t)
    cand: set[int] = set()
    for k, L in torn[:3]:
        cand.update([k - 1, k, k + L])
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
                       flow=flow, flow_cells=cells, flow_coh=coh, changed_px=px, torn=torn, changing=changing, expected=expected, errors=dec.errors, thumbs=thumbs, strip=strip,
                       mean_img=mean_img)
    return ei, vf


def _mean_job(job):
    _, ref = job
    return vd.mean_image_mp4(ref.path, ref.from_ts, ref.to_ts)


def _map_jobs(fn, jobs, workers):
    if workers == 1 or len(jobs) < 4:
        return list(map(fn, jobs))
    try:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            return list(pool.map(fn, jobs, chunksize=4))
    except PermissionError:
        return list(map(fn, jobs))


def _drop_misshapen(ds: Dataset) -> tuple[Dataset, list[Finding]]:
    """Episodes whose signals have a different width than the rest of the dataset, or whose action
    and state row counts differ, get an ERROR and are left out of the cross-episode maths (which
    would otherwise crash on them)."""
    out: list[Finding] = []
    widths: dict[str, list[int]] = {}
    for e in ds.episodes:
        for k, x in e.signals.items():
            if x is not None and getattr(x, "ndim", 0) == 2:
                widths.setdefault(k, []).append(x.shape[1])
    usual = {k: max(set(v), key=v.count) for k, v in widths.items()}
    keep = []
    for e in ds.episodes:
        bad = [f"{k} has {x.shape[1]} channels (the rest of the dataset has {usual[k]})"
               for k, x in e.signals.items() if x is not None and getattr(x, "ndim", 0) == 2 and k in usual
               and x.shape[1] != usual[k]]
        lens = {len(x) for x in (e.state, e.action) if x is not None}
        if len(lens) > 1:
            bad.append(f"action has {len(e.action)} rows but observation.state has {len(e.state)}")
        if bad:
            out.append(Finding("schema", "schema.shape_mismatch", ERROR,
                               "; ".join(bad) + ": left out of the other checks", episode=e.index))
        elif e.length < 3:
            out.append(Finding("schema", "schema.too_short", ERROR,
                               f"episode has {e.length} row{'s' if e.length != 1 else ''}: an aborted or "
                               f"broken recording with nothing to learn from", episode=e.index,
                               value=float(e.length)))
        else:
            keep.append(e)
    if len(keep) == len(ds.episodes):
        return ds, out
    return dataclasses.replace(ds, episodes=keep), out


def run_audit(ds: Dataset, th: Thresholds | None = None, workers: int | None = None,
              video: bool = True, all_loaded: bool = True, progress=None,
              target: str | None = None, grippers: list[str] | None = None,
              norm_stats: dict | None = None, video_episodes: int | None = None,
              on_joints_done=None) -> AuditResult:
    th = th or Thresholds()
    t0 = time.time()
    full = ds
    findings: list[Finding] = list(ds.load_findings)
    ds, odd = _drop_misshapen(ds)
    findings += odd
    ctx = build_context(ds)
    ctx.all_loaded = all_loaded
    ctx.all_indices = [e.index for e in full.episodes]   # episodes left out above still exist

    def safe(key: str, fn, *a, **k) -> list[Finding]:
        """One check failing on an unusual dataset must not lose the whole report."""
        try:
            return fn(*a, **k)
        except Exception as e:  # noqa: BLE001
            return [Finding(key, f"{key}.check_failed", WARN,
                            f"the {fn.__name__} check could not run on this dataset ({type(e).__name__}: {e}); "
                            f"its problems, if any, are not reported")]

    findings += safe("schema", integrity.check_schema, ds, ctx)
    findings += safe("integrity", integrity.check_nan_inf, ds, ctx)
    findings += safe("integrity", integrity.check_frozen_encoder, ds, ctx)
    findings += safe("integrity", integrity.check_duplicate_episodes, ds, ctx)
    findings += safe("flat", stats.check_flat, ds, ctx)
    findings += safe("flat", norm.check_norm, ds, ctx, norm_stats)
    findings += safe("idle", stats.check_idle, ds, ctx, deadband=th.idle_deadband, min_tail_s=th.idle_tail_s,
                     min_tail_frac=th.idle_tail_frac)
    findings += safe("spikes", kinematics.check_spikes, ds, ctx)
    findings += safe("spikes", kinematics.check_pose_targets, ds, ctx)
    findings += safe("sign", kinematics.check_sign, ds, ctx)
    findings += safe("sign", kinematics.check_command_lag, ds, ctx, th.command_lag_s, th.command_lag_frames)
    findings += safe("gripper", gripper.check_gripper, ds, ctx, target, grippers, th.gripper_overload_gap,
                     th.gripper_overload_s)
    findings += safe("flat", stats.check_stats_file, ds, ctx)
    checks_run = ["schema", "integrity", "flat", "idle", "spikes", "sign", "gripper"]

    videos: dict[int, list[VideoFeatures]] = {}
    lag: list[sync.LagEstimate] = []
    jobs = []
    light_jobs: list = []
    mean_imgs: dict[int, dict[str, np.ndarray]] = {}
    if video:
        vids = [ep for ep in ds.episodes if ep.videos]
        if video_episodes is not None and len(vids) > video_episodes > 0:
            # decoding every frame is most of the run time; an evenly spread sample still measures
            # the dataset's typical camera lag, camera roles and swaps
            pick = sorted({int(round(i)) for i in np.linspace(0, len(vids) - 1, video_episodes)})
            # also decode episodes where the arm stands still for a long stretch: that is where a
            # person's hand doing the task (or resetting the scene) shows up on camera
            idle_share = []
            for i, ep in enumerate(vids):
                m = ctx.motion.get(ep.index)
                if i not in pick and m is not None and len(m):
                    idle_share.append((float(np.mean(m <= th.moving)), i))
            extra = [i for sh, i in sorted(idle_share, reverse=True) if sh >= 0.5][:video_episodes]
            pick = sorted(set(pick) | set(extra))
            findings.append(Finding("video", "video.sampled", INFO,
                                    f"video decoded for {len(pick)} of {len(vids)} episodes (evenly spread, plus those where the arm is "
                                    f"mostly still) "
                                    f"(episodes {', '.join(str(vids[i].index) for i in pick)}); the joint checks cover "
                                    f"all {len(ds.episodes)}. Run with --full-video to check every episode's video",
                                    value=float(len(pick))))
            # every episode (sampled ones too, so all pictures are made the same way)
            light_jobs = [(ep.index, ref) for ep in vids for ref in ep.videos if ref.kind == "mp4"]
            vids = [vids[i] for i in pick]
        for ep in vids:
            for ref in ep.videos:
                exp = ep.length if ds.fmt in ("lerobot", "hdf5") else None
                jobs.append((ep.index, ref, ep.fps, exp, th))
    if jobs:
        if on_joints_done is not None:
            on_joints_done(list(findings))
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
        if light_jobs:
            # the episodes left out of the sample still get an average picture (a dozen seeks each)
            # so the split check can compare every episode with its neighbours
            for (ei, ref), img in zip(light_jobs, _map_jobs(_mean_job, light_jobs, workers), strict=False):
                if img is not None:
                    mean_imgs.setdefault(ei, {})[ref.key] = img
        sees = video_checks.camera_sees_motion(ctx, videos, ds, th)
        findings += safe("video", video_checks.check_video, ds, ctx, videos, th, sees)
        # frames lost while recording show up twice: the metadata segment is short (schema) and the
        # decoded video is short (video). The video finding names the cause and where; keep that one.
        lost = {(f.episode, f.camera) for f in findings if f.code == "video.missing_frames"}
        findings = [f for f in findings if not (f.code == "schema.video_span" and (f.episode, f.camera) in lost)]
        findings += safe("video", video_checks.check_camera_swap, videos)
        still = {ei for ei, m in ctx.motion.items() if len(m) and float(np.mean(m > th.idle_deadband)) < 0.1}
        cams = sorted({vf.camera for vfs in videos.values() for vf in vfs})
        parked = video_checks.parked_cameras(ds, cams)
        roles, rf = video_checks.check_camera_roles(videos, still_episodes=still, parked=parked)
        findings += rf
        findings += safe("video", video_checks.check_scene_change, ds, ctx, videos, th, roles)
        lf, lag = sync.check_lag(ds, ctx, videos, th, roles)
        findings += lf
        checks_run += ["video", "lag"]
    else:
        roles = {}
    findings += safe("split", split.check_split, ds, ctx, videos, roles, mean_imgs)
    checks_run.append("split")
    return AuditResult(full, ctx, findings, lag, videos, th, time.time() - t0, checks_run)
