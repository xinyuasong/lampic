"""Check 6: black/uniform, frozen and dropped camera frames, and frame-count vs row mismatches.

Runs on the per-frame signals from video_decode.py. A frozen camera is only reported when the
robot is moving during the frozen stretch AND this camera normally sees robot motion, so a
static scene or an arm that is out of view is not called frozen.
"""

from __future__ import annotations

import re

import numpy as np

from ..config import Thresholds
from ..context import Context, is_gripper, is_rate, parked_sides, position_columns
from ..schema import ERROR, INFO, WARN, Dataset, Finding, VideoFeatures
from ._util import _runs, side_of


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


def _clock(sec: float) -> str:
    sec = max(0.0, sec)
    return f"{int(sec // 60)}:{int(sec % 60):02d}"


def movement_starts(ep, ctx: Context, pause_s: float = 1.0, level: float = 0.5) -> list[int]:
    """Rows where the arm starts moving after at least pause_s of standing still: any position joint
    steps by more than `level` times its usual moving step. Velocity/torque columns are left out."""
    if ep.state is None or "observation.state" not in ctx.scales or len(ep.state) < 3:
        return []
    sc = ctx.scales["observation.state"]
    w = min(ep.state.shape[1], len(sc))
    pm = position_columns(ep.names.get("observation.state"), w)
    step = np.array([max(sc[j].step, 1e-9) for j in range(w)])
    dd = np.abs(np.diff(ep.state[:, :w], axis=0)) / step
    mv = np.r_[False, np.nan_to_num(dd[:, pm], nan=0.0).max(axis=1) > level] if pm.any() else np.zeros(len(ep.state), bool)
    gap = max(1, int(round(pause_s * ep.fps)))
    return [i for i in range(gap, len(mv)) if mv[i] and not mv[i - gap:i].any()]


def locate_slip(starts: list[int], px: np.ndarray, miss: int, fps: float) -> dict | None:
    """Where did a camera lose its frames? At each movement start, find when the picture starts
    changing; the offset (video frame - data row) is steady latency before the loss and drops by
    `miss` after it. Returns the rows between which it drops, or None when the movement starts do not
    show one clear step of that size (too few starts, too noisy, or the loss is spread out)."""
    if miss < 8 or len(starts) < 6:
        return None  # a step of a few frames is inside the onset jitter: can't be told from latency
    w = max(int(2.5 * fps), miss + int(fps))
    pts: list[tuple[int, int]] = []
    for j0 in starts:
        a, b = j0 - w, j0 + w
        if a < 0 or b > len(px):
            continue
        pre = px[max(0, a - int(3 * fps)): a]
        if len(pre) < fps:
            continue
        thr = max(3 * float(np.percentile(pre, 99)), 0.004)
        seg = px[a:b]
        hit = [h for h in np.nonzero(seg > thr)[0] if (seg[h:h + 6] > thr).sum() >= 3]
        if hit:
            pts.append((j0, a + int(hit[0]) - j0))
    if len(pts) < 6:
        return None
    rows = np.array([p[0] for p in pts])
    off = np.array([p[1] for p in pts], dtype=float)
    tol = max(3.0, 0.2 * miss)
    best = None
    for k in range(3, len(pts) - 2):
        B, A = off[:k], off[k:]
        mb, ma = float(np.median(B)), float(np.median(A))
        if abs((mb - ma) - miss) > max(tol, 0.25 * miss):
            continue
        ib, ia = np.abs(B - mb) <= tol, np.abs(A - ma) <= tol
        if ib.sum() < 3 or ia.sum() < 3 or ib.mean() < 0.6 or ia.mean() < 0.6:
            continue
        score = int(ib.sum() + ia.sum())
        if best is None or score > best[0]:
            last_ok = int(rows[:k][ib][-1])
            first_bad = int(rows[k:][ia][0])
            best = (score, dict(last_ok=last_ok, first_bad=first_bad, before=mb, after=ma, starts=len(pts)))
    return best[1] if best else None


def another_changes(vfs: list[VideoFeatures], vf: VideoFeatures, when: np.ndarray, th: Thresholds) -> str | None:
    """A camera of the same episode whose picture keeps changing at the times WHEN, in which VF repeats one."""
    for v2 in vfs:
        if v2 is not vf and len(v2.t) >= 3 and np.mean(v2.diff[_robot_frame(v2.t, when)] > 2 * th.frozen_diff) >= 0.8:
            return v2.camera
    return None


def _stretches(vf: VideoFeatures) -> list[tuple[int, int]]:
    """(first, last) frame of each stretch in which nothing in the picture changes, see video_decode.same_since."""
    if vf.same_since is None or not len(vf.same_since):
        return []
    a = np.unique(vf.same_since)
    return list(zip(a.tolist(), [*(a[1:] - 1).tolist(), len(vf.same_since) - 1], strict=True))


HUNG_S = 2.0     # every camera of an episode shows one picture for this long while the robot moves
DIM_STD = 5.0    # gray-level std below this = so dark that a moving arm changes no more than the video compression does


def _travels(ep, ctx: Context, rows: np.ndarray, least: float = 0.15, only: list[int] | None = None) -> bool:
    """Do two or more joints (of ONLY these columns) really go somewhere in these rows? Noise in a speed, a column with the
    time, or one finger that closes also count as motion elsewhere, and a camera need not see them."""
    key = "observation.state" if ep.state is not None else "action"
    x, sc = ep.signals.get(key), ctx.scales.get(key, [])
    k = max(1, int(round(0.5 * ep.fps)))
    if x is None or len(rows) < 2 * k:
        return False
    x = x[rows[: len(rows) // k * k]]
    with np.errstate(all="ignore"):
        way = np.ptp(np.nan_to_num(x[:, : len(sc)]).reshape(-1, k, min(x.shape[1], len(sc))).mean(axis=1), axis=0)
    goes = [w >= least * s.range > 0 for w, s in zip(way, sc, strict=False)]
    if only is not None:
        return sum(goes[j] for j in only if j < len(goes)) >= 2
    return int(sum(goes)) >= min(2, x.shape[1])


def check_hung_cameras(ds: Dataset, ctx: Context, videos: dict[int, list[VideoFeatures]], th: Thresholds,
                       known: list[Finding]) -> list[Finding]:
    """Every camera shows one still picture while the robot moves. One camera alone may look at nothing that moves, or repeat
    pictures all the time because it is slower than the rows, so check_video leaves it alone then. All of them can't, but an arm
    can start or reach outside every picture. Held back only when it lasts for the whole episode: those pictures teach nothing."""
    out: list[Finding] = []
    eps = {e.index: e for e in ds.episodes}
    for ei, vfs in videos.items():
        ep = eps[ei]
        cams = [v for v in vfs if len(v.t) and "depth" not in v.camera.lower() and float(np.median(v.luma_std)) >= th.uniform_std]
        dim = [float(np.median(v.luma_std)) < DIM_STD for v in cams]
        said = {f.camera for f in known if f.episode == ei and f.code == "video.frozen"}
        if len(cams) < 2 or said >= {v.camera for v in cams} or not ep.length or all(dim):
            continue
        common = [(-np.inf, np.inf)]
        for v in cams:
            # a camera that works has some noise, so a picture of a scene at rest is seldom an exact repeat
            own = [(v.t[a], v.t[b]) for a, b in _stretches(v) if b > a and (v.diff[a + 1:b + 1] <= th.frozen_diff).mean() >= 0.4]
            common = [(max(a, c), min(b, d)) for a, b in common for c, d in own if min(b, d) - max(a, c) >= HUNG_S]
        motion, busy = ctx.motion.get(ei), ctx.busy.get(ei)
        if motion is None or len(motion) != ep.length:
            continue
        moves = (motion > th.moving) | (busy if busy is not None and len(busy) == ep.length else False)
        hung = []
        for a, b in common:
            rows = np.nonzero((ep.t >= a) & (ep.t <= b))[0]
            if len(rows) and moves[rows].mean() >= 0.5 and _travels(ep, ctx, rows) and not _command_holds(ep, ctx, rows):
                hung.append((float(a), float(b)))
        if not hung:
            continue
        a, b = max(hung, key=lambda x: x[1] - x[0])
        v = cams[0]
        i, j = (int(np.argmin(np.abs(v.t - x))) for x in (a, b))
        total = sum(y - x for x, y in hung)
        most = total >= 0.9 * float(ep.t[-1] - ep.t[0]) and not any(dim)      # a dark one may have seen the arm
        out.append(Finding("video", "video.frozen", ERROR if most else WARN,
                           f"all {len(cams)} cameras show one still picture for {total:.1f} s "
                           f"({_clock(a)} to {_clock(b)}{', and more' if len(hung) > 1 else ''}) while the robot is moving "
                           f"({', '.join(x.camera for x in cams)}){'' if most else '. Look at the video: did they hang, or was the robot out of view?'}",
                           episode=ei, frames=(i, j), value=float(j - i + 1), thumbs=_thumbs(v, [i, (i + j) // 2, j])))
    return out + _hung_wrists(ctx, eps, videos, th, [*known, *out])


# the joints that carry a wrist camera, and what else can stand under such a name
_CARRIES = re.compile(r"joint|shoulder|elbow|waist", re.I)
_NO_JOINT = re.compile(r"grip|hand|finger|thumb|jaw|claw|leg|hip|knee|ankle|tau|torque|effort|force|(?:^|[_.])ft(?:$|[_.\d])|wrench|load|current|volt|"
                       r"temp|vel|speed|rpm|acc|gyro|imu|pose|quat|(?:^|[_.])[xyz](?:$|[_.])|time|stamp|status|err|obj|target|goal", re.I)


def _carrier(ep, ctx: Context, cam: str) -> list[int]:
    """The joints of the arm that CAM sits on. Only for a wrist camera and joints that both say left or right: without that,
    nobody can tell a camera on an arm from one beside it, or one arm from the other. And only when that arm is used: one
    that is parked in every recording still drifts a little."""
    name = cam.rsplit(".", 1)[-1]
    own, scales = side_of(name), ctx.scales.get("observation.state", [])
    if ep.state is None or own is None or "wrist" not in name.lower() or "depth" in name.lower():
        return []
    names = [str(n) for n in ep.names.get("observation.state") or []][: min(ep.state.shape[1], len(scales))]
    joints = [j for j, n in enumerate(names) if side_of(n) and _CARRIES.search(n) and not _NO_JOINT.search(n) and not is_rate(n)]
    if not joints:
        return []
    least = max(0.05, 0.25 * float(np.percentile([scales[j].range for j in joints], 75)))
    return [j for j in joints if side_of(names[j]) == own and scales[j].range >= least]


def _stands(vf: VideoFeatures, a: float, b: float) -> float:
    """The part of the time from A to B in which VF shows one picture for a second or more, or has none at all."""
    t = vf.t[np.isfinite(vf.t)]
    if not len(t) or vf.same_since is None or b <= a:
        return 1.0
    still = [(vf.t[i], vf.t[j]) for i, j in _stretches(vf) if vf.t[j] - vf.t[i] >= 1.0]
    none = (b - a) - max(0.0, min(b, float(t.max())) - max(a, float(t.min())))
    return (none + sum(max(0.0, min(b, d) - max(a, c)) for c, d in still)) / (b - a)


def _hung_wrists(ctx: Context, eps: dict, videos: dict[int, list[VideoFeatures]], th: Thresholds, known: list[Finding]) -> list[Finding]:
    """A wrist camera that gives one and the same picture for half the episode or longer, while its own arm travels and another
    camera goes on. check_video says nothing about a camera that repeats pictures all the time, and this one can't look at
    nothing that moves: it moves itself. Another recording has to show that its picture changes when the arm moves."""
    said = {(f.episode, c) for f in known if f.code == "video.frozen" and (f.camera or f.severity == ERROR)
            for c in ([f.camera] if f.camera else [v.camera for v in videos.get(f.episode, [])])}
    hung, works = [], set()
    for ei, vfs in videos.items():
        ep = eps[ei]
        for v in vfs:
            if len(v.t) < 3 or not np.isfinite(v.t).all() or v.t[-1] - v.t[0] < HUNG_S or not ep.length:
                continue
            arm = _carrier(ep, ctx, v.camera)
            if not arm or float(np.median(v.luma_std)) < DIM_STD:
                continue
            a, b = max(_stretches(v), key=lambda s: v.t[s[1]] - v.t[s[0]], default=(0, 0))
            t0, t1, long = float(v.t[a]), float(v.t[b]), float(v.t[b] - v.t[a])
            if long < 0.5 * float(v.t[-1] - v.t[0]):
                if _stands(v, float(v.t[0]), float(v.t[-1])) < 0.5 and _travels(ep, ctx, np.arange(ep.length), only=arm):
                    works.add(v.camera)
                continue
            # one that hangs repeats its picture to the last bit, one that sees something faint go by doesn't
            if long < HUNG_S or (v.diff[a + 1:b + 1] == 0).mean() < 0.9 or (ei, v.camera) in said:
                continue
            rows = np.nonzero((ep.t >= t0) & (ep.t <= t1))[0]
            other = next((w.camera for w in vfs if w is not v and len(w.t) > 2 and "depth" not in w.camera.lower() and _stands(w, t0, t1) < 0.5), None)
            if other and _travels(ep, ctx, rows, only=arm) and not _command_holds(ep, ctx, rows):
                hung.append((ei, v, a, b, other))
    return [Finding("video", "video.frozen", ERROR,
                    f"{v.camera}: one still picture for {v.t[b] - v.t[a]:.1f} s ({_clock(float(v.t[a]))} to {_clock(float(v.t[b]))}) "
                    f"while the arm it sits on moves and {other} goes on",
                    episode=ei, camera=v.camera, frames=(int(a), int(b)), value=float(b - a + 1), thumbs=_thumbs(v, [a, (a + b) // 2, b]))
            for ei, v, a, b, other in hung if v.camera in works]


def check_video(ds: Dataset, ctx: Context, videos: dict[int, list[VideoFeatures]],
                th: Thresholds, sees_motion: dict[str, bool],
                roles: dict[str, str] | None = None) -> list[Finding]:
    out: list[Finding] = []
    eps = {e.index: e for e in ds.episodes}
    capture = ds.fmt == "webdataset"
    for ei, vfs in videos.items():
        ep = eps[ei]
        motion = ctx.motion.get(ei, np.zeros(ep.length))
        starts = movement_starts(ep, ctx) if any(v.expected and v.expected > len(v.t) and not v.own_fps for v in vfs) else None
        for vf in vfs:
            cam = vf.camera
            if vf.torn:
                k = len(vf.torn)
                k0, L0 = vf.torn[0]
                nfr = sum(L for _, L in vf.torn)
                out.append(Finding("video", "video.torn_frames", WARN,
                                   f"{cam}: {k} time{'s' if k > 1 else ''} the whole picture jumps away for "
                                   f"{'one frame' if max(L for _, L in vf.torn) == 1 else '1 to ' + str(max(L for _, L in vf.torn)) + ' frames'}"
                                   f" and comes straight back ({nfr} frames in all: "
                                   f"torn, shifted or corrupted), first at {_clock(vf.t[k0])} "
                                   f"(frames {', '.join(str(a) for a, _ in vf.torn[:5])}{', ...' if k > 5 else ''})",
                                   episode=ei, camera=cam, frames=(k0, k0 + L0 - 1), value=float(nfr),
                                   thumbs=_thumbs(vf, [k0 - 1, k0, k0 + L0])))
            for err in vf.errors:
                out.append(Finding("video", "video.decode_error", ERROR, f"{cam}: {err}", episode=ei, camera=cam))
            n = len(vf.t)
            if n == 0:
                out.append(Finding("video", "video.no_frames", ERROR, f"{cam}: no frames for this episode",
                                   episode=ei, camera=cam))
                continue
            # frame count vs joint rows
            if vf.expected and vf.own_fps:
                miss = vf.expected - n
                dark = float(ep.t[-1] - ep.t[0] - vf.t[-1]) if len(ep.t) else 0.0       # rows after the last picture
                # up to 2: the camera starts and stops a little beside the rows. But without its last two pictures it ends two
                # of its periods before them
                if abs(miss) >= 3 or miss > 0 and dark >= 1.98 / vf.own_fps:
                    lost = miss > 0
                    out.append(Finding("video", "video.missing_frames" if lost else "video.extra_frames",
                                       ERROR if lost else WARN,
                                       f"{cam}: {n} video frames for {ep.length / ep.fps:.1f} s at {vf.own_fps:g} pictures a "
                                       f"second ({abs(miss)} {'missing' if lost else 'extra'})"
                                       + (": frames and joints misalign" if lost else ""),
                                       episode=ei, camera=cam, value=float(abs(miss))))
            elif vf.expected:
                miss = vf.expected - n
                gaps_in_t = n > 2 and bool(np.any(np.diff(vf.t) > th.video_gap_periods / max(ep.fps, 1e-9)))
                if miss > 0 and not gaps_in_t:
                    # frames are missing but the timestamps run on without a gap: the recorder dropped
                    # them and kept counting, so every frame after the loss plays early
                    lag_s = miss / ep.fps
                    slip = None
                    if vf.changed_px is not None and starts is not None:
                        slip = locate_slip(starts, vf.changed_px, miss, ep.fps)
                    head = (f"{cam}: {miss} frame{'s' if miss != 1 else ''} lost while recording ({n} video frames for "
                            f"{vf.expected} data rows)")
                    if miss < 3:
                        msg = (f"{head}: under 0.1 s of drift, but the last {miss} row{'s have' if miss != 1 else ' has'} "
                               f"no picture, and LeRobot's loader stops with FrameTimestampError if training samples "
                               f"{'one of them' if miss != 1 else 'it'}. Cut the last {miss} row{'s' if miss != 1 else ''}")
                        rng = None
                    elif slip:
                        a, b = ep.t[slip["last_ok"]] - ep.t[0], ep.t[slip["first_bad"]] - ep.t[0]
                        msg = (f"{head}. Up to {_clock(a)} the picture matches the joints; by {_clock(b)} it runs "
                               f"{lag_s:.1f} s ahead of them and stays ahead to the end (found from "
                               f"{slip['starts']} movement starts). Keep only the part before {_clock(a)}, or drop "
                               f"the episode")
                        rng = (int(slip["last_ok"]), int(vf.expected - 1))
                    else:
                        msg = (f"{head}: after the loss the picture runs ahead of the joints, by {lag_s:.1f} s at "
                               f"the end. Where the frames were lost can't be told from this episode (too few clear "
                               f"movement starts)")
                        rng = None
                    out.append(Finding("video", "video.missing_frames", ERROR if miss >= 3 else WARN, msg,
                                       episode=ei, camera=cam, frames=rng, value=float(miss)))
                elif miss > 0:
                    sev = ERROR if miss >= 3 else WARN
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
                    lost = int(np.sum(np.round(dt[gaps] / period) - 1)) if len(gaps) else 0
                    sev = ERROR if lost >= 3 else WARN
                    if capture:
                        # minutes of a person's day, not one short robot take: a phone skips a frame now
                        # and then, and nothing is lined up row by row with the pictures
                        big = float(dt.max())
                        sev = ERROR if lost >= 0.03 * n or big >= 1.0 else WARN
                        if lost < 0.01 * n and big < 0.5:
                            gaps = gaps[:0]
                    if len(gaps):
                        i = int(gaps[0])
                        out.append(Finding("video", "video.dropped_frames", sev,
                                           f"{cam}: {len(gaps)} timestamp gaps (~{lost} frames dropped, largest {dt.max() * 1000:.0f} ms)",
                                           episode=ei, camera=cam, frames=(i, i + 1), value=float(lost),
                                           thumbs=_thumbs(vf, [i, i + 1])))
            # black / uniform frames (not on depth streams: a depth map rendered as video is dark and
            # low-contrast by design, so the RGB thresholds read every frame of it as black)
            uni = vf.luma_std < th.uniform_std
            if uni.any() and "depth" not in cam.lower():
                k = int(uni.sum())
                first = int(np.argmax(uni))
                black = bool(np.median(vf.luma[uni]) < th.black_luma)
                kind = "black" if black else "blank (uniform colour)"
                sev = ERROR if (k >= 3 or k >= 0.01 * n) else WARN
                runs = _runs(uni)
                # a camera that was still waking up, or was already closed: cut that off and the rest is fine
                last = len(uni) - 1
                edges = [(a, b) for a, b in runs if (a == 0) != (b == last) and vf.t[b] - vf.t[a] < 1.0]
                advice = ""
                if len(edges) == len(runs) and k <= 0.1 * len(uni):
                    sev = WARN
                    advice = ": cut " + " and ".join(
                        f"the {'first' if a == 0 else 'last'} {(b - a + 1) / cam_fps:.2f} s" for a, b in edges)
                if capture and k < 0.01 * n and max(b - a + 1 for a, b in runs) < cam_fps:
                    sev = WARN
                ev = [a for a, _ in runs[:3]]
                out.append(Finding("video", "video.black" if black else "video.uniform", sev,
                                   f"{cam}: {k} {kind} frames ({len(runs)} stretches, first at frame {first}){advice}",
                                   episode=ei, camera=cam, frames=(first, runs[0][1]), value=float(k),
                                   thumbs=_thumbs(vf, ev)))
            # frozen while the robot moves
            if not sees_motion.get(cam, False):
                continue
            rf = _robot_frame(ep.t, vf.t)
            mv = motion[rf] > th.moving
            # a slow, steady move reads as still on the step-based motion signal, but the camera still
            # sees the arm travel (ctx.busy): a long freeze during it is a frozen camera too
            busy = ctx.busy.get(ei)
            slow = (busy[: ep.length][rf] & ~mv) if busy is not None and len(busy) >= ep.length else np.zeros_like(mv)
            still = (vf.diff <= th.frozen_diff) & ~uni
            still[0] = False
            min_run = max(th.frozen_min_frames, int(round(th.frozen_min_s * cam_fps)))
            # A stream stuck for most of the take is a freeze even when its pieces show no clear
            # edges (codec blips split one long freeze into runs that start and end quietly).
            mostly_still = float(still.mean()) >= 0.5
            for a, b in _runs(still):
                a0 = max(a - 1, 0)   # frame a repeats frame a-1
                L = b - a0 + 1
                if min_run > L:
                    continue
                moving = mv[a0: b + 1].mean() >= 0.5
                why = "the robot is moving"
                if not moving and (mv[a0: b + 1] | slow[a0: b + 1]).mean() >= 0.8 \
                        and L / cam_fps >= th.frozen_still_s and not _command_holds(ep, ctx, rf[a0: b + 1]):
                    why = "the robot is moving slowly"
                elif not moving:
                    # robot still (often the first seconds): frozen if another camera keeps changing,
                    # e.g. a camera whose stream started late repeating its first picture. A fixed view of a
                    # still scene can repeat for a moment, so this needs a longer run.
                    if L / cam_fps < th.frozen_still_s:
                        continue
                    other = another_changes(vfs, vf, vf.t[a0: b + 1], th)
                    if other is None:
                        continue
                    why = f"{other} keeps changing"
                # A fixed view can lose sight of the arm mid-take. Compression noise
                # crosses the repeat threshold even in a quiet scene. Look for a
                # visible transition into or out of the run before holding it.
                fixed = (roles or {}).get(cam, camera_role_from_name(cam)) == "fixed"
                # Slow moves need little pixel change. Keep their existing test,
                # as well as freezes corroborated by another active camera.
                if moving and vf.changed_px is not None and fixed and not mostly_still and not _mounted(cam, None):
                    edges = np.r_[vf.changed_px[max(1, a0 - 1):a0 + 1], vf.changed_px[b + 1:b + 3]]
                    # A small but abrupt restart still looks like a real freeze.
                    boundary = np.r_[vf.diff[a0:a0 + 1], vf.diff[b + 1:b + 2]]
                    if not len(edges) or (np.max(edges) <= 0.005 and np.max(boundary) < 0.5):
                        out.append(Finding("video", "video.static_view", WARN,
                                           f"{cam}: repeated image with no clear motion at its edges, "
                                           "check whether the arm is visible",
                                           episode=ei, camera=cam, frames=(a0, b), value=float(L)))
                        continue
                out.append(Finding("video", "video.frozen", ERROR,
                                   f"{cam}: image frozen for {L} frames ({L / cam_fps:.2f} s) while {why}",
                                   episode=ei, camera=cam, frames=(a0, b), value=float(L),
                                   thumbs=_thumbs(vf, [a0, (a0 + b) // 2, b])))
    return out


def _command_holds(ep, ctx: Context, rows: np.ndarray, frac: float = 0.005) -> bool:
    """The recorded command does not change over ROWS (under FRAC of each column's range). Then a
    "slow move" read from the state is sensor drift or settling, not the arm travelling (Behavior-1K:
    a constant action for 3 s while force and base channels wander), and a still picture is expected."""
    a = ep.signals.get("action")
    sc = ctx.scales.get("action", [])
    if a is None or len(rows) < 2 or not sc:
        return False
    rows = rows[(rows >= 0) & (rows < len(a))]
    if len(rows) < 2:
        return False
    seg = np.nan_to_num(a[rows].astype(np.float64))
    rng = np.array([sc[j].range if j < len(sc) else 0.0 for j in range(seg.shape[1])])
    ok = rng > 1e-6
    if not ok.any():
        return False
    return bool((np.ptp(seg[:, ok], axis=0) / rng[ok] < frac).all())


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


def arm_still(motion: np.ndarray, peak: np.ndarray | None, th: Thresholds,
              busy: np.ndarray | None = None) -> np.ndarray:
    """Per joint row: the arm as a whole is still AND no single joint is clearly moving AND (when
    known) no joint drifts slowly within +-0.5 s and no mobile-base command is non-zero."""
    st = motion <= th.moving
    if peak is not None and len(peak) == len(motion):
        st &= peak <= 2 * th.moving
    if busy is not None and len(busy) == len(motion):
        st &= ~busy
    return st


def scene_change_segments(ep, motion: np.ndarray, vf: VideoFeatures, th: Thresholds, thr: float,
                          motion_peak: np.ndarray | None = None, busy: np.ndarray | None = None):
    """Runs of video frames where the arm is still (with half a second of margin) but part of the
    picture moves: [(first_frame, last_frame, peak_flow)], plus the strict-still mask. Frames lost
    while recording shift the picture against the joints by up to that many frames, so the margin
    grows by that much."""
    cam_fps, _ = _cam_rate(vf, ep.fps)
    rf = _robot_frame(ep.t, vf.t)
    lost = max(0, (vf.expected or 0) - len(vf.t))
    still = _hold(arm_still(motion, motion_peak, th, busy)[rf], int(round(0.5 * cam_fps)) + lost)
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
        pk = ctx.motion_peak.get(ei)
        for vf in vfs:
            if vf.flow_cells is None or len(vf.t) < 3 or _mounted(vf.camera, roles):
                continue
            rf = _robot_frame(ep.t, vf.t)
            cam_fps, _ = _cam_rate(vf, ep.fps)
            st = _hold(arm_still(m, pk, th, getattr(ctx, "busy", {}).get(ei))[rf], int(round(0.5 * cam_fps)))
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
            segs, still = scene_change_segments(ep, m, vf, th, thr[vf.camera], ctx.motion_peak.get(ei),
                                                getattr(ctx, "busy", {}).get(ei))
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


def check_frame_rate(ds: Dataset, videos: dict[int, list[VideoFeatures]]) -> list[Finding]:
    """A camera with a rate of its own loses nothing, but LeRobot's loader wants a picture within 0.1 ms of every row."""
    eps = {e.index: e for e in ds.episodes}
    off: dict[str, tuple[float, float]] = {}
    for ei, vfs in videos.items():
        for vf in vfs:
            if vf.own_fps:
                t = eps[ei].t
                away = np.abs(vf.t[_robot_frame(vf.t, t)] - t)
                away = away[away <= 1.0 / vf.own_fps]        # further away: a picture is missing, which has its own finding
                off[vf.camera] = (vf.own_fps, max(off.get(vf.camera, (0.0, 0.0))[1], float(away.max(initial=0.0))))
    out = []
    for own in sorted({r for r, s in off.values() if s > 1e-4}):
        cams = sorted(c for c, (r, s) in off.items() if r == own and s > 1e-4)
        seen = max(off[c][1] for c in cams)
        need = max(seen, 0.5 / own)      # half a picture, which an episode that wasn't looked at can reach
        out.append(Finding(
            "video", "video.frame_rate", WARN,
            f"{', '.join(cams)}: {own:g} pictures a second beside {ds.fps:g} rows, so a row is up to {1000 * seen:.0f} ms away "
            f"from its picture. LeRobot's loader stops there with FrameTimestampError: train with tolerance_s="
            f"{np.ceil(need * 200 - 1e-6) / 200:g}, or let `lampic export` write one picture per row",
            camera=cams[0] if len(cams) == 1 else None, value=seen))
    return out


def _working_arms(ds: Dataset) -> dict[int, str]:
    """The side that does the task while the other one rests, in the episodes where that is clear. An arm rests when none of
    its joints covers a tenth of what it covers in another episode, so an arm that never works never counts as resting."""
    eps = [e for e in ds.episodes if e.state is not None and len(e.state) > 1]
    cols: dict[str, list[int]] = {}
    for j, n in enumerate((eps[0].names.get("observation.state") or []) if eps else []):
        if (sd := side_of(str(n))) and not is_gripper(str(n)) and not is_rate(str(n)):
            cols.setdefault(sd, []).append(j)
    eps = [e for e in eps if e.names.get("observation.state") == eps[0].names.get("observation.state")]
    if set(cols) != {"left", "right"}:
        return {}
    # how far each joint travels in each episode. A joint without a single reading says nothing about its arm there: NaN
    moved = np.full((len(eps), max(map(max, cols.values())) + 1), np.nan)
    for i, e in enumerate(eps):
        for j in (j for c in cols.values() for j in c if j < e.state.shape[1]):
            x = e.state[np.isfinite(e.state[:, j]), j]
            if len(x) > 1:
                moved[i, j] = np.percentile(x, 99) - np.percentile(x, 1)
    top = np.max(np.nan_to_num(moved), axis=0)
    share = moved / np.maximum(top, 1e-9)
    # a joint that no episode uses has only its noise, and that is as large in one as in the next. Its travel is tiny also
    # beside that of the others, but 18 cm are no noise beside 40 degrees
    most = {sd: share[:, [j for j in c if top[j] >= min(0.02 * top[c].max(), 0.01)]].max(axis=1) for sd, c in cols.items()}
    return {e.index: sd for i, e in enumerate(eps) for sd, other in (("left", "right"), ("right", "left"))
            if most[other][i] < 0.1 < most[sd][i]}


def _other_arm_works(arms: dict[int, str], ei: int, usual: list[int], a: VideoFeatures, b: VideoFeatures) -> bool:
    """Do two wrist cameras look like each other's usual picture because the arms took turns? Then this episode is done by the
    arm that rests in most of the USUAL ones, and its camera is the one that sees everything move."""
    sides = {side_of(v.camera): v.changing for v in (a, b) if MOUNTED.search(v.camera)}
    busy = arms.get(ei)
    if busy is None or set(sides) != {"left", "right"} or None in sides.values():
        return False
    rest = "right" if busy == "left" else "left"
    turns = [arms.get(i) == rest for i in usual]
    return bool(turns) and float(np.mean(turns)) > 0.5 and sides[busy] > sides[rest] + 0.3


def check_camera_swap(videos: dict[int, list[VideoFeatures]], min_episodes: int = 5, ds: Dataset | None = None) -> list[Finding]:
    """Camera keys swapped in some episodes (wrist stream saved under the top-camera key, etc.).

    Each camera gets a fingerprint: the median of its per-episode average picture (16x12 colour).
    An episode whose camera X looks much more like camera Y's fingerprint than X's own is swapped. Two wrist cameras also
    look like that when the other arm does the task this time, and then the joints of DS clear them.
    """
    arms: dict[int, str] | None = None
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
                    arms = arms if arms is not None else _working_arms(ds) if ds is not None else {}
                    seen = {vf.camera: vf for vf in videos[ei]}
                    usual = [i for i, d in own.items() if d <= 3 * typical]
                    if o in seen and _other_arm_works(arms, ei, usual, seen[c], seen[o]):
                        break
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


SIDE = re.compile(r"(left|right)", re.I)


def parked_cameras(ds: Dataset, cameras: list[str], ratio: float = 0.1) -> dict[str, str]:
    """Wrist cameras whose arm never really moves (a bimanual rig run one-handed): camera -> side.
    The side's joints (by a left/right name prefix) cover under RATIO of the other side's range."""
    sides = parked_sides(ds, ratio=ratio)
    out = {}
    for cam in cameras:
        if camera_role_from_name(cam) != "mounted":
            continue
        m = SIDE.search(cam.split(".")[-1])
        if m and m.group(1).lower() in sides:
            out[cam] = m.group(1).lower()
    return out


def check_camera_roles(videos: dict[int, list[VideoFeatures]], min_episodes: int = 3,
                       mounted_share: float = 0.85, still_episodes: set[int] | None = None,
                       parked: dict[str, str] | None = None, mounted_sure: float = 0.94,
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
    parked = parked or {}
    for c, side in parked.items():
        if c in share:
            # its arm stays put: the camera works as a fixed one (and can see a person or the other
            # arm move), which is not a mislabelled key
            roles[c] = "fixed"
            out.append(Finding("schema", "schema.parked_arm", INFO,
                               f"the {side} arm barely moves in this dataset, so '{c}' films from a fixed spot "
                               f"({share[c] * 100:.0f}% of pixels change); it is checked like a fixed camera",
                               camera=c, value=share[c]))
    # a fixed camera with the arm right in front of it can change over most of the picture (85-93%);
    # only call a fixed-named key "riding on the arm" when it changes like a real wrist camera, and
    # until then believe its name
    for c in share:
        if named[c] == "fixed" and roles[c] == "mounted" and share[c] < mounted_sure:
            roles[c] = "fixed"
    wrong = {c: named[c] for c in share if named[c] and named[c] != roles[c] and c not in parked
             and not (named[c] == "fixed" and share[c] < mounted_sure)}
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
                # 0.5.7: a lone mismatch is a note. On 160 real datasets it was a head camera on a humanoid or
                # mobile base, or a wrist camera on an arm that barely moves, every time. Only a swap partner
                # (above) makes it a real problem.
                out.append(Finding("schema", "schema.camera_role", INFO,
                                   f"'{c}' is named like a wrist camera but only {share[c] * 100:.0f}% of its pixels change "
                                   f"(wrist cameras see ~95-100%): check that this stream really comes from the arm",
                                   camera=c, value=share[c]))
        elif not partner:
            out.append(Finding("schema", "schema.camera_role", INFO,
                               f"'{c}' is named like a fixed camera but {share[c] * 100:.0f}% of its pixels change, "
                               f"as on a camera riding on the arm (or on a robot that drives around): check the key",
                               camera=c, value=share[c]))
    return roles, out
