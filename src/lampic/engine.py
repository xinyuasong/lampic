"""Runs all checks on a loaded dataset. Video decoding is spread over worker processes."""

from __future__ import annotations

import dataclasses
import functools
import multiprocessing
import os
import time
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field

import numpy as np


class _LazyVideo:
    """video_decode needs OpenCV (the "video" extra); import it only when a camera is decoded."""

    def __getattr__(self, name):
        from . import video_decode

        return getattr(video_decode, name)


vd = _LazyVideo()
from ._memory import out_of_memory
from .checks import capture, gripper, integrity, kinematics, norm, person, split, stats, sync
from .checks import video as video_checks
from .checks._util import _runs
from .config import Thresholds
from .context import Context, build_context
from .schema import ERROR, INFO, SEVERITY_RANK, WARN, Dataset, Episode, Finding, VideoFeatures, declared_camera_fps

# Quick-look screen (episodes left out of the video sample). Two looks half a second apart show the
# same picture when their mean gray-level change (0-255, 80x60) is at or below SCREEN_SAME: a repeated
# frame decodes to within a few hundredths, while even a slow arm move changes the picture by 0.25 or
# more. The arm counts as not parked when its mean motion between the two looks is above
# SCREEN_MOVING (the 0.5.7 frozen check also catches freezes during slow moves, so this is low).
SCREEN_SAME = 0.1
SCREEN_MOVING = 0.05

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
    screen_hits: set[int] = field(default_factory=set)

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


def _own_rate(t: np.ndarray, rows: int | None, fps: float, declared: float | None) -> float | None:
    """The rate of a camera that doesn't take one picture per row (30 a second beside 50 rows), else None. The dataset
    has to DECLARE that rate, the clock T of the video has to run at it, and the number of pictures has to fit it: a
    recorder that wrote a picture per row on a wrong clock, or lost two of five, is judged by its rows."""
    if not (declared and rows and fps > 0) or len(t) < 3 or abs(declared / fps - 1) <= 0.05:
        return None
    steps = np.diff(t)
    steps = steps[steps > 0]
    if not len(steps) or abs(1 / (float(np.median(steps)) * declared) - 1) > 0.05:
        return None
    fits = len(t) <= rows * declared / fps + 2 if declared < fps else len(t) > rows + 2
    return declared if fits else None


def _video_job(args) -> tuple[int, VideoFeatures]:
    ei, ref, fps, expected, declared, th = args
    dec = vd.decode(ref, fps)
    luma, lstd, diff, flow, cells, coh = vd.frame_signals(dec)
    px, torn = vd.frame_extras(dec)
    for k, L in torn:
        # a torn burst is a jump away and back, not motion: keep it out of the flow-based checks
        # (scene change, camera lag), which would read it as something moving in view
        for i in range(k, k + L + 1):
            if 0 < i < len(flow):
                flow[i], cells[i], coh[i], px[i] = flow[k - 1], cells[k - 1], coh[k - 1], px[k - 1]
    n = len(dec.t)
    own_fps = _own_rate(dec.t, expected, fps, declared) if ref.kind == "mp4" else None
    if own_fps:
        expected = round(expected * own_fps / fps)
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
        period = 1.0 / (own_fps or fps) if ref.kind in ("mp4", "hdf5") else float(np.median(np.diff(dec.t)))
        for i in np.nonzero(np.diff(dec.t) > th.video_gap_periods * period)[0][:3]:
            cand.update([int(i), int(i) + 1])
    thumbs = {i: vd.jpeg(dec.thumbs[i]) for i in sorted(cand) if i < n}
    strip_idx = np.linspace(0, n - 1, 6).round().astype(int).tolist() if n >= 6 else list(range(n))
    strip = [(i, vd.jpeg(dec.thumbs[i], 70)) for i in strip_idx]
    changing = _changing(dec.gray[::2]) if n >= 10 else None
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
                       mean_img=mean_img, own_fps=own_fps, same_since=vd.same_since(dec.gray))
    return ei, vf


def _changing(gray) -> float:
    """The share of the picture whose brightness changes over the episode, apart from flicker and black pictures."""
    seen = [g for g in gray if np.std(g) >= 2.0]
    gray = seen if len(seen) >= 5 else gray
    return float((np.stack([vd._norm_light(g) for g in gray]).astype(np.float32).std(axis=0) > 8.0).mean())


def _look_job(job) -> VideoFeatures:
    """What one camera shows, without the parts that take time: enough to tell if the arm it rides on stood still."""
    ref, fps = job
    dec = vd.decode(ref, fps)
    n = len(dec.t)
    luma, std = (np.array([f(g) for g in dec.gray]) for f in (np.mean, np.std))
    return VideoFeatures(ref.key, ref.kind, dec.t, luma, std, np.zeros(n), np.zeros(n), None, dec.errors,
                         changing=_changing(dec.gray[::2]) if n >= 10 else None)


def _light_job(job) -> tuple[np.ndarray | None, float]:
    """One camera of one episode: its average picture, and (when MOTION is given) the quick-look
    score of _screen_score. Scored here, in the worker, so only two small values come back."""
    _, ref, motion, fps, th, clock = job
    if ref.kind != "mp4":
        try:
            return None, _screen_score(vd.looks_images(ref, fps), ref.key, motion, clock, th)
        except (OSError, KeyError, ValueError, TypeError, vd.cv2.error):
            return None, 2.0  # let the full decoder report unreadable images
    img = vd.mean_image_mp4(ref.path, ref.from_ts, ref.to_ts)
    if motion is None:
        return img, 0.0
    return img, _screen_score(vd.looks_mp4(ref.path, ref.from_ts, ref.to_ts), ref.key, motion, clock, th)


def _screen_score(looks, camera: str, motion: np.ndarray | None, clock: np.ndarray, th: Thresholds) -> float:
    """How strongly a quick look at one camera suggests a short camera fault: 2 for a blank frame,
    1 for two looks in a row that show the same picture while the arm is not parked, 0 for neither.
    LOOKS yields (seconds on the episode clock, 80x60 gray frame); it stops at the first hit."""
    blank_ok = "depth" not in camera.lower()
    prev = None
    for t, g in looks:
        if blank_ok and float(g.std()) < th.uniform_std:
            return 2.0
        if prev is not None and motion is not None and len(motion):
            pt, pg = prev
            if float(np.abs(g.astype(np.int16) - pg).mean()) <= SCREEN_SAME:
                start, stop = video_checks._robot_frame(clock, np.array([pt, t]))
                seg = motion[start:stop + 1]
                if len(seg) and float(np.mean(seg)) > SCREEN_MOVING:
                    return 1.0
        prev = (t, g)
    return 0.0


def _camera_names(ds: Dataset) -> list[str]:
    """Cameras the dataset has, whether or not their videos were loaded (LeRobot leaves the video
    references out when video is off, so look at the declared features too)."""
    names = {ref.key for ep in ds.episodes for ref in ep.videos}
    names |= {k for k, v in (ds.features or {}).items()
              if isinstance(v, dict) and v.get("dtype") in ("video", "image")}
    return sorted(names)


class OutOfMemory(str):
    """Why a job failed, when it wasn't the job's fault."""


def _try(fn, job) -> tuple:
    try:
        return fn(job), None
    except Exception as e:  # noqa: BLE001  one unreadable video must not lose the others
        if out_of_memory(e):
            return None, OutOfMemory("this computer ran out of memory")
        return None, f"{type(e).__name__}: {e}"


def _ready() -> None:
    """Asked of a new worker: it has loaded this module, and with it the video decoder."""


def _map_jobs(fn, jobs: list, workers: int, chunksize: int = 1) -> Iterator[tuple]:
    """(result, None), or (None, why it failed), for every job in order, worked out in WORKERS processes.

    A job that takes its process down (a crash in the video decoder, out of memory) breaks the whole pool.
    The next few jobs then run one at a time, which shows the job to blame, and the rest go on as before. When none of
    them is to blame there were too many at once, and half as many go on. So too for a job that ran out of memory."""
    run = functools.partial(_try, fn)
    done, careful, blamed, pooled = 0, False, False, workers > 1
    while pooled and done < len(jobs):
        before, started = done, False
        alone = careful or workers == 1
        try:
            # spawn, not fork: forking a process that already runs decoder threads can deadlock
            with ProcessPoolExecutor(max_workers=1 if alone else workers,
                                     mp_context=multiprocessing.get_context("spawn")) as pool:
                pool.submit(_ready).result()
                started = True
                batch = jobs[done:done + 3 * workers * chunksize] if careful else jobs[done:]
                results = pool.map(run, batch, chunksize=1 if alone else chunksize)
                for result in results:
                    if isinstance(result[1], OutOfMemory):
                        if not alone:
                            results.close()        # drops the jobs that have not begun
                            break
                        blamed = True
                    yield result
                    done += 1
                else:
                    if careful and not blamed:
                        workers = max(1, workers // 2)
                    careful = blamed = False
                    continue
            careful = True
        except (BrokenProcessPool, OSError):
            if not started:
                break       # no worker can start here: do the work in this process
            if alone and done == before:
                yield None, "the process that read it stopped (out of memory, or a crash in the video decoder)"
                done += 1
                blamed = True
            careful = True
    yield from map(run, jobs[done:])


def _drop_misshapen(ds: Dataset) -> tuple[Dataset, list[Finding]]:
    """Episodes whose signals have a different width than the rest of the dataset, or whose action,
    state and times differ in how many rows they have, get an ERROR and are left out of the cross-episode
    maths (which would otherwise crash on them)."""
    out: list[Finding] = []
    # a signal without a single column holds nothing: the same as none
    empty = {e.index: [k for k, x in e.signals.items() if getattr(x, "ndim", 0) == 2 and not x.shape[1]] for e in ds.episodes}
    had = [k for ks in empty.values() for k in ks]
    ds = dataclasses.replace(ds, episodes=[
        dataclasses.replace(e, signals={k: x for k, x in e.signals.items() if k not in empty[e.index]})
        if empty[e.index] else e for e in ds.episodes])
    widths: dict[str, list[int]] = {k: [0] * had.count(k) for k in had}
    for e in ds.episodes:
        for k, x in e.signals.items():
            if x is not None and getattr(x, "ndim", 0) == 2:
                widths.setdefault(k, []).append(x.shape[1])
    usual = {k: max(set(v), key=v.count) for k, v in widths.items()}
    needed = [k for k in ("observation.state", "action") if usual.get(k) and len(widths[k]) > len(ds.episodes) / 2]
    keep = []
    for e in ds.episodes:
        if not (np.isfinite(e.fps) and e.fps > 0):
            out.append(Finding("schema", "schema.bad_fps", ERROR,
                               f"a frame rate of {e.fps} can't be used: left out of the other checks", episode=e.index))
            continue
        lacking = [k for k in needed if k not in e.signals]
        if lacking:
            out.append(Finding("schema", "schema.missing_signal", ERROR,
                               f"no {' and no '.join(lacking)} in this episode, but the others have it", episode=e.index))
            continue
        bad = [f"{k} has {x.shape[1]} channels (the rest of the dataset has {usual[k]})"
               for k, x in e.signals.items() if x is not None and getattr(x, "ndim", 0) == 2 and k in usual
               and x.shape[1] != usual[k]]
        bad += [f"{k} has 0 channels (the rest of the dataset has {usual[k]})" for k in empty[e.index] if usual[k]]
        lens = {len(x) for x in (e.state, e.action) if x is not None}
        if len(lens) > 1:
            bad.append(f"action has {len(e.action)} rows but observation.state has {len(e.state)}")
        elif lens and lens != {e.length}:
            k, n = "observation.state" if e.state is not None else "action", lens.pop()
            bad.append(f"{k} has {n} row{'s' if n != 1 else ''} but the episode has {e.length} timestamps")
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


class Checks:
    """Runs checks and collects what they find.

    An unusual dataset may make a check fail. The rest of the report is still worth having, but a dataset must not
    pass on checks that never ran, so a failure is a finding of its own."""

    def __init__(self, findings: list[Finding], severity: str = ERROR) -> None:
        self.findings, self.severity = findings, severity

    def value(self, key: str, fn, *a, otherwise, **k):
        """What FN returns, or OTHERWISE when it fails."""
        try:
            return fn(*a, **k)
        except Exception as e:  # noqa: BLE001
            self.findings.append(Finding(key, f"{key}.check_failed", self.severity,
                                         f"{getattr(fn, '__name__', 'a check')} could not run on this dataset "
                                         f"({type(e).__name__}: {e}), so the problems it looks for are not reported. "
                                         f"Please report this as a Lampic bug"))
            return otherwise

    def run(self, key: str, fn, *a, **k) -> None:
        """Add the findings that FN returns."""
        self.findings += self.value(key, fn, *a, otherwise=[], **k)


def joint_checks(checks: Checks, ds: Dataset, ctx: Context, th: Thresholds, target: str | None = None,
                 grippers: list[str] | None = None, norm_stats: dict | None = None) -> None:
    """The checks on joints and commands that `audit` and `watch` have in common."""
    checks.run("integrity", integrity.check_frozen_encoder, ds, ctx)
    checks.run("integrity", integrity.check_hand_updates, ds, ctx)
    checks.run("integrity", integrity.check_marked_missing, ds, ctx)
    checks.run("flat", stats.check_flat, ds, ctx)
    checks.run("flat", norm.check_norm, ds, ctx, norm_stats)
    checks.run("idle", stats.check_idle, ds, ctx, deadband=th.idle_deadband, min_tail_s=th.idle_tail_s,
               min_tail_frac=th.idle_tail_frac)
    checks.run("spikes", kinematics.check_spikes, ds, ctx)
    checks.run("spikes", kinematics.check_pose_targets, ds, ctx)
    checks.run("sign", kinematics.check_sign, ds, ctx)
    checks.run("sign", kinematics.check_command_lag, ds, ctx, th.command_lag_s, th.command_lag_frames)
    checks.run("gripper", gripper.check_gripper, ds, ctx, target, grippers, th.gripper_overload_gap,
               th.gripper_overload_s)


def _expected_pictures(fmt: str, ep: Episode) -> int | None:
    """How many pictures each camera should have, in formats that store one per row."""
    return ep.length if fmt in ("lerobot", "hdf5", "rlds") else None


def run_audit(ds: Dataset, th: Thresholds | None = None, workers: int | None = None,
              video: bool = True, all_loaded: bool = True, progress=None,
              target: str | None = None, grippers: list[str] | None = None,
              norm_stats: dict | None = None, video_episodes: int | None = None,
              on_joints_done=None, video_missing_extra: bool = False) -> AuditResult:
    th = th or Thresholds()
    t0 = time.time()
    full = ds
    findings: list[Finding] = list(ds.load_findings)
    for ep in ds.episodes:
        findings += ep.load_findings

    checks = Checks(findings)

    ds, odd = _drop_misshapen(ds)
    findings += odd
    ctx = checks.value("schema", build_context, ds, otherwise=Context(fps=ds.fps))
    ctx.all_loaded = all_loaded
    ctx.all_indices = [e.index for e in full.episodes]   # episodes left out above still exist

    checks.run("schema", integrity.check_schema, ds, ctx)
    ds = integrity.with_filled_clocks(ds)
    if grippers:
        ds = dataclasses.replace(ds, grippers=grippers)
    checks.run("integrity", integrity.check_nan_inf, ds, ctx)
    worn = ds.fmt == "webdataset"    # video from a person's camera: no joints or commands to check
    if worn:
        checks.run("integrity", capture.check_duplicates, ds)
        checks.run("integrity", capture.check_small_sensor_flaws, ds)
        checks.run("schema", capture.check_labels, ds)
        checks_run = ["schema", "integrity"]
    else:
        joint_checks(checks, ds, ctx, th, target, grippers, norm_stats)
        checks.run("integrity", person.check_hands, ds)
        checks.run("integrity", person.check_worn_sensors, ds)
        checks.run("integrity", person.check_worn_poses, ds)
        checks.run("integrity", integrity.check_duplicate_episodes, ds, ctx)
        checks.run("flat", stats.check_stats_file, ds, ctx)
        checks_run = ["schema", "integrity", "flat", "idle", "spikes", "sign", "gripper"]

    videos: dict[int, list[VideoFeatures]] = {}
    lag: list[sync.LagEstimate] = []
    jobs = []
    light_jobs: list = []
    screen_hits: set[int] = set()
    mean_imgs: dict[int, dict[str, np.ndarray]] = {}
    if video:
        vids = [ep for ep in ds.episodes if ep.videos]
        if video_episodes is not None and len(vids) > video_episodes > 0:
            # decoding every frame is most of the run time; an evenly spread sample still measures
            # the dataset's typical camera lag, camera roles and swaps
            pick = sorted({int(round(i)) for i in np.linspace(0, len(vids) - 1, video_episodes)})
            # (robot data only) also decode episodes where the arm stands still for a long stretch: that is where a
            # person's hand doing the task (or resetting the scene) shows up on camera
            idle_share = []
            for i, ep in enumerate(vids):
                m = ctx.motion.get(ep.index)
                if ds.fmt != "webdataset" and i not in pick and m is not None and len(m):
                    idle_share.append((float(np.mean(m <= th.moving)), i))
            extra = [i for sh, i in sorted(idle_share, reverse=True) if sh >= 0.5][:video_episodes]
            pick = sorted(set(pick) | set(extra))
            # every episode gets an average picture for the split check (a dozen seeks each, the same
            # way for all). The episodes left out of the sample also get a quick look for short camera
            # faults (a frame every half second): one with a blank frame, or with two looks in a row
            # that show the same picture while the arm is not parked, is decoded in full too, so the
            # usual video checks decide on it
            workers = workers or max(1, min(os.cpu_count() or 1, 8))
            picked = {vids[i].index for i in pick}
            light_jobs = [(ep.index, ref, ctx.motion.get(ep.index), ep.fps, th, ep.t)
                          for ep in vids for ref in ep.videos if ref.kind == "mp4" or ep.index not in picked]
            if light_jobs and on_joints_done is not None:
                on_joints_done(list(findings))
                on_joints_done = None
            # sampled episodes only need the picture: their full decode looks at every frame anyway
            light_jobs = [(ei, ref, None if ei in picked else m, fps, t, clock)
                          for ei, ref, m, fps, t, clock in light_jobs]
            scores: dict[int, float] = {}
            looks = _map_jobs(_light_job, light_jobs, workers if len(light_jobs) >= 4 else 1, chunksize=4)
            for (ei, ref, *_), (look, failed) in zip(light_jobs, looks, strict=True):
                img, score = (None, 2.0) if failed else look    # a full decode says what is wrong with it
                if img is not None:
                    mean_imgs.setdefault(ei, {})[ref.key] = img
                scores[ei] = max(scores.get(ei, 0.0), score)
            pos = {ep.index: i for i, ep in enumerate(vids)}
            hits = [(sc, pos[ei]) for ei, sc in scores.items() if sc > 0 and ei not in picked]
            screen_extra = [i for _, i in sorted(hits, reverse=True)][:video_episodes]
            pick = sorted(set(pick) | set(screen_extra))
            screen_hits = {vids[i].index for i in screen_extra}
            why = "evenly spread" + ("" if ds.fmt == "webdataset" else ", plus those where the arm is mostly still")
            if screen_extra:
                why += f", plus {len(screen_extra)} where a quick look found a blank or unchanging picture"
            other = "file and sensor" if worn else "joint"
            findings.append(Finding("video", "video.sampled", INFO,
                                    f"video decoded for {len(pick)} of {len(vids)} episodes ({why}) "
                                    f"(episodes {', '.join(str(vids[i].index) for i in pick)}); the {other} checks cover "
                                    f"all {len(ds.episodes)}. Run with --full-video to check every episode's video",
                                    value=float(len(pick))))
            vids = [vids[i] for i in pick]
        for ep in vids:
            for ref in ep.videos:
                jobs.append((ep.index, ref, ep.fps, _expected_pictures(ds.fmt, ep),
                             declared_camera_fps(ds.features, ref.key), th))
    if jobs:
        if on_joints_done is not None:
            on_joints_done(list(findings))
        workers = workers or max(1, min(os.cpu_count() or 1, 8))
        for i, ((ei, ref, *_), (got, failed)) in enumerate(zip(jobs, _map_jobs(_video_job, jobs, workers), strict=True), 1):
            if isinstance(failed, OutOfMemory):
                findings.append(Finding("video", "video.not_checked", WARN,
                                        f"{ref.key}: not checked, because {failed} while reading it. Close other programs, or "
                                        "try again with --workers 1", episode=ei, camera=ref.key))
            elif failed:
                findings.append(Finding("video", "video.decode_error", ERROR,
                                        f"{ref.key}: could not be checked: {failed}", episode=ei, camera=ref.key))
            else:
                videos.setdefault(ei, []).append(got[1])
            if progress:
                progress(i, len(jobs))
    if jobs and worn:
        checks.run("video", video_checks.check_video, ds, ctx, videos, th, {})
        checks.run("video", capture.check_frozen_view, ds, videos, th)
        lf, lag = checks.value("lag", capture.check_gyro_lag, ds, videos, th, otherwise=([], []))
        findings += lf
        roles = {}
        checks_run += ["video"] + (["lag"] if lag else [])
    elif jobs:
        # dataset-wide measures (what each camera sees, camera roles, swaps, scene changes, camera lag)
        # come from the sample only: the episodes the quick look sent in are there because they look
        # faulty, and would skew them in a way --full-video does not
        pooled = {ei: v for ei, v in videos.items() if ei not in screen_hits}
        sees = checks.value("video", video_checks.camera_sees_motion, ctx, pooled, ds, th, otherwise={})
        still = {ei for ei, m in ctx.motion.items() if len(m) and float(np.mean(m > th.idle_deadband)) < 0.1}
        cams = sorted({vf.camera for vfs in pooled.values() for vf in vfs})
        parked = checks.value("video", video_checks.parked_cameras, ds, cams, otherwise={})
        roles, rf = checks.value("video", video_checks.check_camera_roles, pooled, still_episodes=still, parked=parked,
                            otherwise=({}, []))
        checks.run("video", video_checks.check_video, ds, ctx, videos, th, sees, roles)
        checks.run("video", video_checks.check_hung_cameras, ds, ctx, videos, th, findings)
        blind = {e.index for e in ds.episodes if e.state is None and e.action is None} & videos.keys()
        if blind:
            checks.run("video", capture.check_frozen_view, ds, {ei: videos[ei] for ei in blind}, th)
            findings.append(Finding("video", "video.no_joints", INFO,
                                    f"{len(blind)} episode{'s have' if len(blind) > 1 else ' has'} no joints or commands to "
                                    "compare the pictures with: a camera that is late, or stuck for a second or two, "
                                    "can't be found there"))
        # frames lost while recording show up twice: the metadata segment is short (schema) and the
        # decoded video is short (video). The video finding names the cause and where; keep that one.
        lost = {(f.episode, f.camera) for f in findings if f.code == "video.missing_frames"}
        findings[:] = [f for f in findings if not (f.code == "schema.video_span" and (f.episode, f.camera) in lost)]
        # and rows without a picture, which the loader has already counted
        empty = {(f.episode, f.camera) for f in findings if f.code == "schema.no_pictures"}
        findings[:] = [f for f in findings if not (f.code in ("video.missing_frames", "video.dropped_frames")
                                                   and (f.episode, f.camera) in empty)]
        checks.run("video", video_checks.check_camera_swap, pooled, ds=ds)
        checks.run("video", video_checks.check_frame_rate, ds, videos)
        findings += rf
        checks.run("video", video_checks.check_scene_change, ds, ctx, pooled, th, roles)
        if person.person_data(ds) and any(person.turn_rate(e) for e in ds.episodes if e.index in videos):
            lf, lag = checks.value("lag", person.check_clock, ds, videos, th, otherwise=([], []))
            rest = person.not_on_head(pooled, lag)
            if any(rest.values()):      # cameras that don't ride on the head are judged by the joints, as on a robot
                lf2, lag2 = checks.value("lag", sync.check_lag, ds, ctx, rest, th, roles, otherwise=([], []))
                lf, lag = lf + lf2, lag + lag2
        else:
            lf, lag = checks.value("lag", sync.check_lag, ds, ctx, pooled, th, roles, otherwise=([], []))
        findings += lf
        checks_run += ["video", "lag"]
    else:
        roles = {}
        if video_missing_extra:
            cams = _camera_names(ds)
            if cams:
                # a plain `pip install lampic` has no video decoder: say so in the report and the JSON,
                # not only in one stderr line, so a PASS is never read as "the cameras are fine"
                more = f" and {len(cams) - 3} more" if len(cams) > 3 else ""
                findings.append(Finding(
                    "video", "video.not_checked", WARN,
                    f"camera checks did not run: the dataset has {len(cams)} camera{'s' if len(cams) != 1 else ''} "
                    f"({', '.join(cams[:3])}{more}) but the video decoder is not installed. Black, frozen, lost "
                    f"or torn frames and camera lag were not checked. Install it with "
                    f"pip install \"lampic[video]\" and run again", value=float(len(cams))))
    looks: dict[int, list[VideoFeatures]] = {}
    if video and not worn:
        # an arm that stands still for a whole episode: its own wrist cameras tell whether the joints or the arm stopped.
        # The sample may have missed the episode, so look at them now
        ask, by_index = [], {ep.index: ep for ep in ds.episodes}
        for ei, (side, _) in checks.value("integrity", integrity.still_arms, ds, otherwise={}).items():
            if not (integrity.base_drives(by_index[ei], ctx) or any(integrity.rides_on(vf.camera, side) for vf in videos.get(ei, []))):
                ask += [(ei, (ref, by_index[ei].fps)) for ref in by_index[ei].videos if integrity.rides_on(ref.key, side)]
        got = _map_jobs(_look_job, [job for _, job in ask], workers or max(1, min(os.cpu_count() or 1, 8)))
        for (ei, _), (vf, _) in zip(ask, got, strict=True):
            if vf is not None:
                looks.setdefault(ei, []).append(vf)
    seen = {ei: videos.get(ei, []) + looks.get(ei, []) for ei in videos.keys() | looks.keys()}
    checks.run("integrity", integrity.check_frozen_arm, ds, ctx, seen, _camera_names(ds))
    if not worn:
        checks.run("split", split.check_split, ds, ctx, videos, roles, mean_imgs)
        checks_run.append("split")
    return AuditResult(full, ctx, findings, lag, videos, th, time.time() - t0, checks_run, screen_hits)
