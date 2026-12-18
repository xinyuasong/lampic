"""Check 6: black/uniform, frozen and dropped camera frames, and frame-count vs row mismatches.

Runs on the per-frame signals from video_decode.py. A frozen camera is only reported when the
robot is moving during the frozen stretch AND this camera normally sees robot motion, so a
static scene or an arm that is out of view is not called frozen.
"""

from __future__ import annotations

import re

import numpy as np

from ..config import Thresholds
from ..context import Context
from ..schema import ERROR, WARN, Dataset, Finding, VideoFeatures
from ._util import _runs


def _thumbs(vf: VideoFeatures, frames: list[int]) -> list[tuple[int, bytes]]:
    out = []
    for f in frames:
        if f in vf.thumbs:
            out.append((f, vf.thumbs[f]))
    return out


def _cam_rate(vf: VideoFeatures, fallback_fps: float) -> tuple[float, float]:
    """Return (fps, period) from the camera's own timestamps when positive, else fallback_fps."""
    if len(vf.t) > 2:
        dt = np.diff(vf.t)
        pos = dt[dt > 0]
        if len(pos):
            period = float(np.median(pos))
            return 1.0 / period, period
    fps = float(fallback_fps) if fallback_fps > 0 else 30.0
    return fps, 1.0 / fps


def _robot_frame(ep_t: np.ndarray, vt: np.ndarray) -> np.ndarray:
    """Index of the joint sample nearest to each video frame time."""
    if not len(ep_t):
        return np.zeros(len(vt), dtype=int)
    idx = np.searchsorted(ep_t, vt)
    idx = np.clip(idx, 0, len(ep_t) - 1)
    prev = np.clip(idx - 1, 0, len(ep_t) - 1)
    use_prev = np.abs(ep_t[prev] - vt) < np.abs(ep_t[idx] - vt)
    return np.where(use_prev, prev, idx)


def check_video(ds: Dataset, ctx: Context, videos: dict[int, list[VideoFeatures]],
                th: Thresholds, sees_motion: dict[str, bool]) -> list[Finding]:
    out: list[Finding] = []
    eps = {e.index: e for e in ds.episodes}
    for ei, vfs in videos.items():
        ep = eps[ei]
        motion = ctx.motion.get(ei, np.zeros(ep.length))
        for vf in vfs:
            cam = vf.camera
            for err in vf.errors:
                out.append(Finding("video", "video.decode_error", ERROR, f"{cam}: {err}", episode=ei, camera=cam))
            n = len(vf.t)
            if n == 0:
                out.append(Finding("video", "video.no_frames", ERROR, f"{cam}: no frames for this episode",
                                   episode=ei, camera=cam))
                continue
            # frame count vs joint rows
            if vf.expected:
                miss = vf.expected - n
                if miss > 0:
                    sev = ERROR if miss >= max(3, 0.02 * vf.expected) else WARN
                    out.append(Finding("video", "video.missing_frames", sev,
                                       f"{cam}: {n} video frames for {vf.expected} data rows ({miss} missing): frames and joints misalign",
                                       episode=ei, camera=cam, value=float(miss)))
                elif miss < -1:
                    out.append(Finding("video", "video.extra_frames", WARN,
                                       f"{cam}: {n} video frames for {vf.expected} data rows ({-miss} extra)",
                                       episode=ei, camera=cam, value=float(-miss)))
            cam_fps, cam_period = _cam_rate(vf, ep.fps)
            # timestamp gaps inside the stream (dropped frames)
            if n > 2:
                dt = np.diff(vf.t)
                if np.all(dt == 0):
                    out.append(Finding("video", "video.timestamps_constant", ERROR,
                                       f"{cam}: all {n} video timestamps are identical ({vf.t[0]:.3f} s)",
                                       episode=ei, camera=cam, value=float(n)))
                else:
                    period = cam_period
                    gaps = np.nonzero(dt > th.video_gap_periods * period)[0]
                    if len(gaps):
                        lost = int(np.sum(np.round(dt[gaps] / period) - 1))
                        i = int(gaps[0])
                        out.append(Finding("video", "video.dropped_frames", ERROR if lost >= 3 else WARN,
                                           f"{cam}: {len(gaps)} timestamp gaps (~{lost} frames dropped, largest {dt.max() * 1000:.0f} ms)",
                                           episode=ei, camera=cam, frames=(i, i + 1), value=float(lost),
                                           thumbs=_thumbs(vf, [i, i + 1])))
            # black / uniform frames
            uni = vf.luma_std < th.uniform_std
            if uni.any():
                k = int(uni.sum())
                first = int(np.argmax(uni))
                black = bool(np.median(vf.luma[uni]) < th.black_luma)
                kind = "black" if black else "blank (uniform colour)"
                sev = ERROR if (k >= 3 or k >= 0.01 * n) else WARN
                runs = _runs(uni)
                ev = [a for a, _ in runs[:3]]
                out.append(Finding("video", "video.black" if black else "video.uniform", sev,
                                   f"{cam}: {k} {kind} frames ({len(runs)} stretches, first at frame {first})",
                                   episode=ei, camera=cam, frames=(first, runs[0][1]), value=float(k),
                                   thumbs=_thumbs(vf, ev)))
            # frozen while the robot moves
            if not sees_motion.get(cam, False):
                continue
            rf = _robot_frame(ep.t, vf.t)
            mv = motion[rf] > th.moving
            still = (vf.diff <= th.frozen_diff) & ~uni
            still[0] = False
            min_run = max(th.frozen_min_frames, int(round(th.frozen_min_s * cam_fps)))
            for a, b in _runs(still):
                a0 = max(a - 1, 0)   # frame a repeats frame a-1
                L = b - a0 + 1
                if min_run > L:
                    continue
                why = "the robot is moving"
                if mv[a0: b + 1].mean() < 0.5:
                    # robot still (often the first seconds): frozen if another camera keeps changing,
                    # e.g. a camera whose stream started late repeating its first picture. A fixed view of a
                    # still scene can repeat for a moment, so this needs a longer run.
                    if L / cam_fps < th.frozen_still_s:
                        continue
                    other = None
                    for v2 in vfs:
                        if v2 is vf or len(v2.t) < 3:
                            continue
                        j = _robot_frame(v2.t, vf.t[a0: b + 1])
                        if np.mean(v2.diff[j] > 2 * th.frozen_diff) >= 0.8:
                            other = v2.camera
                            break
                    if other is None:
                        continue
                    why = f"{other} keeps changing"
                out.append(Finding("video", "video.frozen", ERROR,
                                   f"{cam}: image frozen for {L} frames ({L / cam_fps:.2f} s) while {why}",
                                   episode=ei, camera=cam, frames=(a0, b), value=float(L),
                                   thumbs=_thumbs(vf, [a0, (a0 + b) // 2, b])))
    return out


def _hold(mask: np.ndarray, k: int) -> np.ndarray:
    """True only where MASK is true for every frame within +-k (erosion of a 1-D boolean mask)."""
    if k <= 0 or not len(mask):
        return mask.copy()
    c = np.concatenate([[0], np.cumsum(~mask)])
    i = np.arange(len(mask))
    lo, hi = np.clip(i - k, 0, len(mask)), np.clip(i + k + 1, 0, len(mask))
    return (c[hi] - c[lo]) == 0


def local_flow(cells: np.ndarray) -> np.ndarray:
    """Per frame: how much the busiest grid cell moves beyond the typical cell. A hand or a
    person moves a few cells; a camera that shakes or a bumped tripod moves all of them
    alike, which this cancels."""
    return cells.max(axis=1) - np.median(cells, axis=1)


def scene_change_segments(ep, motion: np.ndarray, vf: VideoFeatures, th: Thresholds, thr: float):
    """Runs of video frames where the arm is still (with half a second of margin) but part of the
    picture moves: [(first_frame, last_frame, peak_flow)], plus the strict-still mask."""
    cam_fps, _ = _cam_rate(vf, ep.fps)
    rf = _robot_frame(ep.t, vf.t)
    still = _hold(motion[rf] <= th.moving, int(round(0.5 * cam_fps)))
    still[0] = False
    peak = local_flow(vf.flow_cells)
    hit = still & (peak > thr)
    segs = []
    gap = int(round(0.5 * cam_fps))
    for a, b in _runs(hit):
        if segs and a - segs[-1][1] <= gap:
            segs[-1] = (segs[-1][0], b, max(segs[-1][2], float(peak[a:b + 1].max())))
        else:
            segs.append((a, b, float(peak[a:b + 1].max())))
    return segs, still


def _mounted(cam: str, roles: dict[str, str] | None) -> bool:
    """Riding on the arm, judged by how the picture behaves (names lie), else by the name."""
    if roles and cam in roles:
        return roles[cam] == "mounted"
    return camera_role_from_name(cam) == "mounted"


def scene_thresholds(ds: Dataset, ctx: Context, videos: dict[int, list[VideoFeatures]],
                     th: Thresholds, roles: dict[str, str] | None = None) -> dict[str, float]:
    """Per camera: how much local motion counts as 'something moved', from that camera's own
    still-arm frames across the dataset (wrist cameras shake more than fixed ones)."""
    eps = {e.index: e for e in ds.episodes}
    noise: dict[str, list[np.ndarray]] = {}
    for ei, vfs in videos.items():
        ep = eps.get(ei)
        if ep is None:
            continue
        m = ctx.motion.get(ei, np.zeros(ep.length))
        for vf in vfs:
            if vf.flow_cells is None or len(vf.t) < 3 or _mounted(vf.camera, roles):
                continue
            rf = _robot_frame(ep.t, vf.t)
            st = _hold(m[rf] <= th.moving, int(round(0.5 * ep.fps)))
            st[0] = False
            if st.sum() >= 10:
                # the 75th percentile is robust to a hand passing through part of the episode
                noise.setdefault(vf.camera, []).append(float(np.percentile(local_flow(vf.flow_cells)[st], 75)))
    return {cam: max(th.scene_flow_min, th.scene_noise_mult * float(np.median(v))) for cam, v in noise.items()}


def check_scene_change(ds: Dataset, ctx: Context, videos: dict[int, list[VideoFeatures]],
                       th: Thresholds, roles: dict[str, str] | None = None) -> list[Finding]:
    """Something moves in the picture while the arm stands still: usually a person's hand doing
    the task or resetting the scene during the recording. The policy then learns from frames where
    the world changes without the robot causing it."""
    out: list[Finding] = []
    eps = {e.index: e for e in ds.episodes}
    thr = scene_thresholds(ds, ctx, videos, th, roles)
    for ei, vfs in videos.items():
        ep = eps.get(ei)
        if ep is None:
            continue
        m = ctx.motion.get(ei, np.zeros(ep.length))
        for vf in vfs:
            # a camera riding on the arm shakes with it; only fixed cameras can tell scene from robot
            if _mounted(vf.camera, roles):
                continue
            if vf.camera not in thr or vf.flow_cells is None or len(vf.t) < 3:
                continue
            cam_fps, _ = _cam_rate(vf, ep.fps)
            segs, still = scene_change_segments(ep, m, vf, th, thr[vf.camera])
            total = sum(b - a + 1 for a, b, _ in segs) / cam_fps
            if total < th.scene_min_s:
                continue
            a, b = segs[0][0], segs[-1][1]
            when = ", ".join(f"{vf.t[x]:.1f}-{vf.t[y]:.1f} s" for x, y, _ in segs[:3]) + (" ..." if len(segs) > 3 else "")
            whole = still.mean() > 0.9
            out.append(Finding(
                "video", "video.scene_change", WARN,
                f"{vf.camera}: something other than the robot moves in the picture for {total:.1f} s "
                f"({when}) while the arm is {'still for the whole recording' if whole else 'still'}. "
                f"Usually a person's hand doing the task or resetting the scene, or someone walking past: the policy sees the world "
                f"change without the robot causing it. Trim those frames or drop the recording "
                f"(run with --detect to name what moved)",
                episode=ei, camera=vf.camera, frames=(int(a), int(b)),
                value=float(max(p for _, _, p in segs)),
                thumbs=_thumbs(vf, [a, (a + b) // 2, b])))
    return out


def camera_sees_motion(ctx: Context, videos: dict[int, list[VideoFeatures]], ds: Dataset,
                       th: Thresholds) -> dict[str, bool]:
    """A camera 'sees motion' if its picture almost never repeats exactly while the robot moves.
    Only then can a repeated picture during motion be called frozen.

    Judged per episode, leaving out that episode's longest repeated stretch, and then by the
    median over episodes. Otherwise one 2 s freeze in a short dataset (or in the first take of
    a live shift) pushes the camera's repeat rate over the bar and hides itself."""
    eps = {e.index: e for e in ds.episodes}
    moving_frames: dict[str, int] = {}
    rates: dict[str, list[float]] = {}
    for ei, vfs in videos.items():
        m = ctx.motion.get(ei)
        if m is None or len(m) == 0:
            continue
        for vf in vfs:
            if len(vf.t) < 3:
                continue
            rf = _robot_frame(eps[ei].t, vf.t)
            mv = (m[rf] > th.moving)
            mv[0] = False
            ok = vf.luma_std >= th.uniform_std
            same = vf.diff <= th.frozen_diff
            keep = np.ones(len(vf.diff), dtype=bool)
            runs = _runs(same)
            if runs:
                a, b = max(runs, key=lambda r: r[1] - r[0])
                keep[max(a - 1, 0): b + 1] = False
            n = int((mv & ok & keep).sum())
            moving_frames[vf.camera] = moving_frames.get(vf.camera, 0) + n
            if n >= 10:
                rates.setdefault(vf.camera, []).append(float((mv & ok & keep & same).sum()) / n)
    return {c: n >= 50 and bool(rates.get(c)) and float(np.median(rates[c])) < 0.02
            for c, n in moving_frames.items()}


def check_camera_swap(videos: dict[int, list[VideoFeatures]], min_episodes: int = 5) -> list[Finding]:
    """Camera keys swapped in some episodes (wrist stream saved under the top-camera key, etc.).

    Each camera gets a fingerprint: the median of its per-episode average picture (16x12 colour).
    An episode whose camera X looks much more like camera Y's fingerprint than X's own is swapped.
    """
    out: list[Finding] = []
    per_cam: dict[str, dict[int, np.ndarray]] = {}
    for ei, vfs in videos.items():
        for vf in vfs:
            if vf.mean_img is not None:
                per_cam.setdefault(vf.camera, {})[ei] = vf.mean_img.astype(np.float64)
    cams = [c for c, d in per_cam.items() if len(d) >= min_episodes]
    if len(cams) < 2:
        return out
    ref = {c: np.median(np.stack(list(per_cam[c].values())), axis=0) for c in cams}
    for c in cams:
        own = {ei: float(np.abs(img - ref[c]).mean()) for ei, img in per_cam[c].items()}
        typical = float(np.median(list(own.values()))) + 1e-6
        for ei, img in per_cam[c].items():
            for o in cams:
                if o == c:
                    continue
                d_other = float(np.abs(img - ref[o]).mean())
                if own[ei] > 3 * typical and d_other < 0.5 * own[ei] and d_other < 2 * typical + 5:
                    out.append(Finding("schema", "schema.camera_swap", ERROR,
                                       f"camera '{c}' in this episode looks like '{o}' (picture distance {d_other:.1f} vs {own[ei]:.1f} to its own key; typical {typical:.1f}): camera keys swapped",
                                       episode=ei, camera=c, value=d_other))
                    break
    return out


MOUNTED = re.compile(r"(wrist|hand|gripper|eef|ee_|_ee|end_?effector|tool|finger|palm)", re.I)
FIXED = re.compile(r"(top|high|low|front|side|up|overhead|scene|third|static|global|external|agent|base|room|exo|left_?cam|right_?cam|cam_?\d)", re.I)


def camera_role_from_name(key: str) -> str | None:
    name = key.split(".")[-1]
    if MOUNTED.search(name):
        return "mounted"
    if FIXED.search(name):
        return "fixed"
    return None


def check_camera_roles(videos: dict[int, list[VideoFeatures]], min_episodes: int = 3,
                       mounted_share: float = 0.85, still_episodes: set[int] | None = None,
                       ) -> tuple[dict[str, str], list[Finding]]:
    """Does each camera behave like its name says: riding on the arm (wrist) or standing still?

    A camera on the arm sees almost every pixel change during an episode (the whole view slides);
    a fixed camera only sees the arm's region change. On the public SO-100/101 and ALOHA datasets
    wrist cameras score 0.94-1.00 and fixed ones 0.23-0.71 (share of 80x60 pixels whose brightness
    std over the episode exceeds 8/255). When a wrist-named key behaves fixed and a fixed-named key
    behaves mounted in most episodes, the keys are swapped for the whole dataset, which the
    per-episode fingerprint check cannot see (every episode agrees with the others)."""
    out: list[Finding] = []
    per: dict[str, list[float]] = {}
    for ei, vfs in videos.items():
        if still_episodes and ei in still_episodes:
            continue  # the arm never moves: a wrist camera sees a still picture there too
        for vf in vfs:
            if vf.changing is not None:
                per.setdefault(vf.camera, []).append(vf.changing)
    share = {c: float(np.median(v)) for c, v in per.items() if len(v) >= min_episodes}
    roles = {c: ("mounted" if s >= mounted_share else "fixed") for c, s in share.items()}
    named = {c: camera_role_from_name(c) for c in share}
    wrong = {c: named[c] for c in share if named[c] and named[c] != roles[c]}
    for c, want in wrong.items():
        # a swap partner: a camera named the other way that also behaves the other way
        partner = [o for o, w in wrong.items() if o != c and w != want]
        if want == "mounted":
            if partner:
                o = partner[0]
                out.append(Finding("schema", "schema.camera_role_swap", ERROR,
                                   f"'{c}' is named like a wrist camera but behaves like a fixed one "
                                   f"({share[c] * 100:.0f}% of pixels change; wrist cameras see ~95-100%), while '{o}' "
                                   f"behaves like a wrist camera ({share[o] * 100:.0f}%): the two keys look swapped in "
                                   f"{len(per[c])} episodes, i.e. the whole dataset",
                                   camera=c, value=share[c]))
            else:
                out.append(Finding("schema", "schema.camera_role", WARN,
                                   f"'{c}' is named like a wrist camera but only {share[c] * 100:.0f}% of its pixels change "
                                   f"(wrist cameras see ~95-100%): check that this stream really comes from the arm",
                                   camera=c, value=share[c]))
        elif not partner:
            out.append(Finding("schema", "schema.camera_role", WARN,
                               f"'{c}' is named like a fixed camera but {share[c] * 100:.0f}% of its pixels change, "
                               f"as on a camera riding on the arm (or on a robot that drives around): check the key",
                               camera=c, value=share[c]))
    return roles, out
