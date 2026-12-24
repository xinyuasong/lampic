"""Check 7: camera-to-joint lag in milliseconds.

For each episode and camera: cross-correlate robot joint speed (from the measured state) with
image motion (optical-flow magnitude) over +/- lag_window_s. The peak gives how much later the
camera sees motion than the joints report it. Positive lag = the video is late.

Absolute lag includes real camera latency, so the check mainly compares each episode to the
dataset's typical lag for that camera: one session recorded with a stalled USB hub or a
different capture pipeline stands out. Episodes with little motion give no reliable estimate
and are reported as unmeasured, not as failures.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np

from ..config import Thresholds
from ..context import Context, position_columns
from ..schema import ERROR, INFO, WARN, Dataset, Finding, VideoFeatures


@dataclass
class LagEstimate:
    episode: int
    camera: str
    lag_ms: float
    corr: float
    lags_ms: np.ndarray
    curve: np.ndarray


def _z(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(x.astype(np.float64))
    s = x.std()
    return (x - x.mean()) / s if s > 1e-12 else x * 0


def _band(x: np.ndarray, fps: float) -> np.ndarray:
    """Light smoothing (3 frames) minus a ~1 s moving average: keeps the motion onsets and stops
    that pin down timing, drops the slow envelope that makes the correlation peak broad."""
    if len(x) < 5:
        return x - x.mean() if len(x) else x
    k3 = np.ones(3) / 3
    w = min(max(5, int(round(fps))), len(x))
    xs = np.convolve(x, k3, mode="same")
    return xs - np.convolve(xs, np.ones(w) / w, mode="same")


def _video_signal(vf: VideoFeatures, cell_w: np.ndarray | None) -> np.ndarray:
    """Image motion per frame: flow in the grid cells where the arm is (learned), else whole-frame flow."""
    if cell_w is not None and vf.flow_cells is not None and len(vf.flow_cells) == len(vf.t):
        return vf.flow_cells @ cell_w
    return vf.flow


def estimate_lag(ep_t: np.ndarray, motion: np.ndarray, vf: VideoFeatures, fps: float,
                 window_s: float, cell_w: np.ndarray | None = None) -> tuple[float, float, np.ndarray, np.ndarray]:
    if len(vf.t) < 20 or len(ep_t) < 20:
        return float("nan"), float("nan"), np.zeros(0), np.zeros(0)
    # put both signals on the joint timeline
    sig = _video_signal(vf, cell_w)
    v = np.interp(ep_t, vf.t[1:], sig[1:], left=np.nan, right=np.nan)
    ok = np.isfinite(v)
    if ok.sum() < 20:
        return float("nan"), float("nan"), np.zeros(0), np.zeros(0)
    m = motion.copy()
    m[0] = m[1] if len(m) > 1 else 0
    a = _z(_band(m[ok], fps))
    b = _z(_band(v[ok], fps))
    n = len(a)
    K = max(1, int(round(window_s * fps)))
    if n < 2 * K + 10:
        K = max(1, (n - 10) // 2)
    lags = np.arange(-K, K + 1)
    curve = np.empty(len(lags))
    for i, k in enumerate(lags):
        if k >= 0:
            x, y = a[: n - k], b[k:]
        else:
            x, y = a[-k:], b[: n + k]
        curve[i] = float(np.mean(x * y)) if len(x) else np.nan
    j = int(np.nanargmax(curve))
    peak = curve[j]
    # sub-frame refinement with a parabola through the peak and its neighbours
    off = 0.0
    if 0 < j < len(curve) - 1:
        y0, y1, y2 = curve[j - 1], curve[j], curve[j + 1]
        den = y0 - 2 * y1 + y2
        if abs(den) > 1e-12:
            off = float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5))
    at_edge = j in (0, len(curve) - 1)
    lag_ms = (lags[j] + off) / fps * 1000.0
    return (float("nan") if at_edge else lag_ms), float(peak), lags / fps * 1000.0, curve


def _joint_speeds(ep, ctx: Context) -> np.ndarray | None:
    """(T, D) per-joint speed, each joint scaled by its dataset p95 step."""
    feat = "observation.state" if ep.state is not None else "action"
    x = ep.signals.get(feat)
    sc = ctx.scales.get(feat)
    if x is None or sc is None or len(x) < 3:
        return None
    d = np.abs(np.diff(x, axis=0)) / np.array([max(s.step, 1e-9) for s in sc])[: x.shape[1]]
    d = np.nan_to_num(np.minimum(d, 10.0))
    d[:, ~position_columns(ep.names.get(feat), d.shape[1])] = 0.0
    return np.vstack([d[:1], d])


def _nnls(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Non-negative least squares with an intercept (small active-set loop; X has few columns)."""
    X1 = np.hstack([X, np.ones((len(X), 1))])
    active = list(range(X.shape[1]))
    w = np.zeros(X.shape[1])
    for _ in range(X.shape[1]):
        cols = active + [X.shape[1]]
        sol, *_ = np.linalg.lstsq(X1[:, cols], y, rcond=None)
        neg = [c for c, v in zip(active, sol[:-1], strict=False) if v < 0]
        if not neg:
            w[:] = 0
            w[active] = sol[:-1]
            break
        active = [c for c in active if c not in neg]
        if not active:
            break
    return w


def _smooth(x: np.ndarray, k: int = 5) -> np.ndarray:
    """Box filter along time, so a fit is not thrown by a few frames of lag."""
    if len(x) < k:
        return x
    ker = np.ones(k) / k
    if x.ndim == 1:
        return np.convolve(x, ker, mode="same")
    return np.stack([np.convolve(x[:, i], ker, mode="same") for i in range(x.shape[1])], axis=1)


def _pairs(videos, speeds, eps, cell_w=None):
    """camera -> list of (joint speeds, video motion, cells) on the joint timeline, per episode."""
    rows: dict[str, list] = {}
    for ei, vfs in videos.items():
        S = speeds.get(ei)
        if S is None:
            continue
        t = eps[ei].t
        for vf in vfs:
            if len(vf.t) < 20:
                continue
            sig = _video_signal(vf, (cell_w or {}).get(vf.camera))
            v = np.interp(t, vf.t[1:], sig[1:], left=np.nan, right=np.nan)
            C = None
            if vf.flow_cells is not None and len(vf.flow_cells) == len(vf.t):
                C = np.stack([np.interp(t, vf.t[1:], vf.flow_cells[1:, i], left=np.nan, right=np.nan)
                              for i in range(vf.flow_cells.shape[1])], axis=1)
            ok = np.isfinite(v)
            rows.setdefault(vf.camera, []).append((S[ok], v[ok], None if C is None else C[ok]))
    return rows


def _camera_weights(videos, speeds, eps, cell_w=None) -> dict[str, np.ndarray]:
    """Which joints does each camera actually see move? Non-negative least squares fit of the
    camera's image motion on per-joint speeds, pooled over all episodes. A joint that is out of
    view (or too small to see) gets ~0 weight, so it no longer blurs the timing signal."""
    out = {}
    for cam, parts in _pairs(videos, speeds, eps, cell_w).items():
        X = np.concatenate([_smooth(p[0]) for p in parts])
        y = np.concatenate([_smooth(p[1]) for p in parts])
        if len(y) < 50:
            continue
        w = _nnls(X, y)
        if w.sum() > 0:
            out[cam] = w / w.sum()
    return out


def _cell_weights(videos, speeds, eps, joint_w) -> dict[str, np.ndarray]:
    """Where in the picture is the arm? Fit the predicted arm motion on per-cell optical flow
    (non-negative, pooled over episodes). Cells that only see a person walking by, a screen or a
    flickering lamp do not follow the joints and get ~0 weight."""
    out = {}
    for cam, parts in _pairs(videos, speeds, eps).items():
        if cam not in joint_w or any(p[2] is None for p in parts):
            continue
        m = np.concatenate([_smooth(p[0] @ joint_w[cam]) for p in parts])
        C = np.concatenate([_smooth(p[2]) for p in parts])
        ok = np.isfinite(C).all(axis=1) & np.isfinite(m)
        if ok.sum() < 50:
            continue
        a = _nnls(C[ok], m[ok])
        if a.sum() > 0:
            out[cam] = a / a.sum()
    return out


def _episode_cells(ep, m, vf: VideoFeatures, cell_w, shift: int = 0, k: int | None = None):
    """Re-fit the arm's cells on this episode alone, among the cells the arm uses dataset-wide.
    A cell spoiled here (someone walking through, a reflection) does not follow this episode's
    joints and loses its weight. Heavy smoothing (0.5 s) keeps the fit blind to a few frames of lag."""
    if cell_w is None or vf.flow_cells is None or len(vf.flow_cells) != len(vf.t) or len(vf.t) < 40:
        return cell_w
    sel = np.nonzero(cell_w >= 0.02)[0]
    if len(sel) < 2:
        return cell_w
    t = ep.t
    C = np.stack([np.interp(t, vf.t[1:], vf.flow_cells[1:, i], left=np.nan, right=np.nan) for i in sel], axis=1)
    ok = np.isfinite(C).all(axis=1) & np.isfinite(m)
    if ok.sum() < 40:
        return cell_w
    if shift:                                  # line the joints up with the video first
        m = np.concatenate([np.full(shift, m[0]), m[:-shift]]) if shift > 0 else np.concatenate([m[-shift:], np.full(-shift, m[-1])])
    k = k or max(5, int(round(ep.fps / 2)))
    a = _nnls(_smooth(C[ok], k), _smooth(m[ok], k))
    if a.sum() <= 0:
        return cell_w
    w = np.zeros_like(cell_w)
    w[sel] = a / a.sum()
    return w


def _half_lags(ep, m: np.ndarray, vf: VideoFeatures, cw, th) -> list[float]:
    """Lag measured separately on the first and second half of the episode (nan if unmeasurable)."""
    import dataclasses

    n = len(ep.t)
    pad = int(round(th.lag_window_s * ep.fps))
    res = []
    for a, b in ((0, n // 2 + pad), (n // 2 - pad, n)):
        a, b = max(a, 0), min(b, n)
        t = ep.t[a:b]
        if len(t) < 20:
            res.append(float("nan"))
            continue
        keep = (vf.t >= t[0] - 1e-6) & (vf.t <= t[-1] + 1e-6)
        sub = {f.name: (getattr(vf, f.name)[keep] if isinstance(getattr(vf, f.name), np.ndarray)
                        and getattr(vf, f.name).shape[:1] == vf.t.shape else getattr(vf, f.name))
               for f in dataclasses.fields(vf)}
        lag, c, _, _ = estimate_lag(t, m[a:b], dataclasses.replace(vf, **sub), ep.fps, th.lag_window_s, cw)
        res.append(lag if np.isfinite(c) and c >= th.lag_min_corr else float("nan"))
    return res


def _mask_base_motion(ds: Dataset, ctx: Context, videos: dict[int, list[VideoFeatures]],
                      pad_s: float = 0.5) -> dict[int, list[VideoFeatures]]:
    """On a mobile robot, driving or turning the base moves every camera while the arm joints stand
    still, so that image motion has nothing to do with joint timing. Blank those frames (plus PAD_S
    either side) before matching camera motion to joint motion."""
    import dataclasses

    base = getattr(ctx, "base", {}) or {}
    if not any(np.any(b) for b in base.values()):
        return videos
    eps = {e.index: e for e in ds.episodes}
    out: dict[int, list[VideoFeatures]] = {}
    for ei, vfs in videos.items():
        b = base.get(ei)
        ep = eps.get(ei)
        if b is None or ep is None or not np.any(b):
            out[ei] = vfs
            continue
        k = max(1, int(round(pad_s * (ep.fps or 30))))
        wide = np.convolve(b.astype(float), np.ones(2 * k + 1))[k:k + len(b)] > 0
        new = []
        for vf in vfs:
            if len(vf.t) < 2:
                new.append(vf)
                continue
            bad = np.interp(vf.t, ep.t[: len(wide)], wide[: len(ep.t)].astype(float)) > 0
            fl = vf.flow.astype(np.float64).copy()
            fl[bad] = np.nan
            fc = vf.flow_cells
            if fc is not None and len(fc) == len(vf.t):
                fc = fc.astype(np.float64).copy()
                fc[bad] = np.nan
            new.append(dataclasses.replace(vf, flow=fl, flow_cells=fc))
        out[ei] = new
    return out


def check_lag(ds: Dataset, ctx: Context, videos: dict[int, list[VideoFeatures]],
              th: Thresholds, roles: dict[str, str] | None = None) -> tuple[list[Finding], list[LagEstimate]]:
    out: list[Finding] = []
    ests: list[LagEstimate] = []
    eps = {e.index: e for e in ds.episodes}
    videos = _mask_base_motion(ds, ctx, videos)
    speeds = {ei: _joint_speeds(eps[ei], ctx) for ei in videos if ei in eps}
    # without readings the command stands in, and that may have other joints: what a camera sees of one says nothing of the other
    widths = [s.shape[1] for s in speeds.values() if s is not None]
    usual = max(sorted(set(widths), reverse=True), key=widths.count, default=0)
    speeds = {ei: s for ei, s in speeds.items() if s is not None and s.shape[1] == usual}
    weights = _camera_weights(videos, speeds, eps)
    # "where the arm is in the picture" only means something for a camera that stands still
    cells = {c: w for c, w in _cell_weights(videos, speeds, eps, weights).items()
             if (roles or {}).get(c) != "mounted"}
    if cells:
        weights = {**weights, **_camera_weights(videos, speeds, eps, cells)}
    kept: dict[tuple[int, str], tuple] = {}
    for ei, vfs in videos.items():
        ep = eps[ei]
        if speeds.get(ei) is None:
            continue
        for vf in vfs:
            w = weights.get(vf.camera)
            m = speeds[ei] @ w if w is not None else speeds[ei].mean(axis=1)
            cw = _episode_cells(ep, m, vf, cells.get(vf.camera))
            lag, c, lx, cy = estimate_lag(ep.t, m, vf, ep.fps, th.lag_window_s, cw)
            if np.isfinite(lag) and cw is not None:
                # second pass: refit the cells with the joints shifted by that lag, so the
                # refit no longer pulls the estimate towards zero
                cw2 = _episode_cells(ep, m, vf, cells.get(vf.camera), int(round(lag * ep.fps / 1000)), 3)
                lag2, c2, lx2, cy2 = estimate_lag(ep.t, m, vf, ep.fps, th.lag_window_s, cw2)
                if np.isfinite(lag2):
                    lag, c, lx, cy = lag2, c2, lx2, cy2
            ests.append(LagEstimate(ei, vf.camera, lag, c, lx, cy))
            kept[(ei, vf.camera)] = (ep, m, vf, cw)
    by_cam: dict[str, list[LagEstimate]] = {}
    typical: dict[str, tuple[float, float]] = {}   # camera -> (median lag, warn limit)
    for e in ests:
        by_cam.setdefault(e.camera, []).append(e)
    for cam, es in by_cam.items():
        good = [e for e in es if np.isfinite(e.lag_ms) and e.corr >= th.lag_min_corr]
        if len(good) < 3:
            out.append(Finding("lag", "lag.unmeasured", INFO,
                               f"{cam}: lag measurable in only {len(good)} of {len(es)} episodes (too little visible motion)",
                               camera=cam))
            continue
        lags = np.array([e.lag_ms for e in good])
        med = float(np.median(lags))
        spread = float(np.median(np.abs(lags - med))) * 1.4826
        frame_ms = 1000.0 / float(np.median([eps[e.episode].fps for e in good]))
        out.append(Finding("lag", "lag.typical", WARN if abs(med) >= th.lag_abs_warn_ms else INFO,
                           f"{cam}: the picture is {_behind(med)} the joints "
                           f"(median of {len(good)} episodes, spread +/-{spread:.0f} ms; one frame = {frame_ms:.0f} ms)",
                           camera=cam, value=med))
        if spread > th.lag_max_spread_ms:
            out.append(Finding("lag", "lag.noisy_camera", INFO,
                               f"{cam}: per-episode lag estimates scatter by +/-{spread:.0f} ms (weak image-motion match, "
                               f"typical for wrist cameras); single-episode desync is not judged for this camera",
                               camera=cam, value=spread))
            continue
        lim_w = max(th.lag_warn_ms, 1.5 * frame_ms, 3 * spread)
        lim_e = max(th.lag_error_ms, 3.0 * frame_ms, 5 * spread)
        typical[cam] = (med, lim_w)
        dur = {ep.index: ep.length / ep.fps for ep in ds.episodes if ep.fps}
        short = [e for e in good if dur.get(e.episode, 0.0) < th.lag_min_episode_s]
        if short:
            out.append(Finding("lag", "lag.short_episodes", INFO,
                               f"{cam}: {len(short)} episodes are shorter than {th.lag_min_episode_s:g} s; one cross-correlation "
                               f"over +/-{th.lag_window_s:g} s is too unreliable there, so they count toward the typical lag "
                               f"but are not judged on their own",
                               camera=cam, value=float(len(short))))
        lost = {ei for ei, vfs in videos.items() for v in vfs
                if v.camera == cam and v.expected and v.expected - len(v.t) >= 3}
        for e in good:
            if dur.get(e.episode, 0.0) < th.lag_min_episode_s or e.corr < th.lag_desync_min_corr:
                continue  # weak motion match: counts toward the typical lag, too noisy to judge alone
            dev = e.lag_ms - med
            if e.episode in lost and dev < 0:
                continue  # frames lost while recording make the video run early: video.missing_frames says so
            if abs(dev) >= lim_w:
                # an outlier needs a trustworthy "typical": with few episodes it is only a warning
                sev = ERROR if (abs(dev) >= lim_e and e.corr >= th.lag_error_min_corr and len(good) >= 8) else WARN
                note = ""
                if sev == ERROR:
                    # a real latency shift holds through the episode; a spurious peak usually does not
                    halves = _half_lags(*kept[(e.episode, cam)], th)
                    held = [h for h in halves if np.isfinite(h) and (h - med) * dev > 0 and abs(h - med) >= lim_w]
                    if len(held) < 2:
                        sev = WARN
                        note = "; not confirmed: the two halves of the episode disagree"
                    else:
                        note = f"; both halves agree ({halves[0]:.0f} and {halves[1]:.0f} ms)"
                out.append(Finding("lag", "lag.desync", sev,
                                   f"{cam}: the picture is {abs(dev):.0f} ms {'later' if dev > 0 else 'earlier'} than usual in this episode: "
                                   f"{_behind(e.lag_ms)} the joints, in the others {_behind(med)} them (match r={e.corr:.2f}). Play it: if the arm "
                                   f"in the picture doesn't move with the joints, leave the episode out{note}",
                                   episode=e.episode, camera=cam, value=e.lag_ms))
    return _cross_check(out, ests, videos, eps, typical, th), ests


def _camera_offset(a: VideoFeatures, b: VideoFeatures, window_s: float) -> tuple[float, float, float]:
    """How much later camera A shows the same image motion as camera B, in ms (whole-frame flow of B
    as the reference signal, on B's own timestamps, sub-frame peak), plus the correlation and B's
    frame rate (video fps can differ from the joints'). (nan, 0, fps) when too short or the peak
    sits at the edge of the search window."""
    t = np.asarray(b.t, dtype=float)
    if len(t) < 20 or len(b.flow) != len(t):
        return float("nan"), 0.0, 0.0
    dt = np.diff(t)
    dt = dt[dt > 0]
    if not len(dt):
        return float("nan"), 0.0, 0.0
    vfps = 1.0 / float(np.median(dt))
    off, r, _, _ = estimate_lag(t, np.asarray(b.flow, dtype=float), a, vfps, window_s)
    return off, (float(r) if np.isfinite(r) else 0.0), vfps


def _behind(ms: float) -> str:
    return f"{abs(ms):.0f} ms {'behind' if ms >= 0 else 'ahead of'}"


def _cross_check(out: list[Finding], ests: list[LagEstimate], videos, eps, typical, th) -> list[Finding]:
    """A camera that is really late shows the arm's motion later than the episode's other cameras
    too. For each lag.desync, compare the camera with another camera of the same episode whose own
    lag is normal. If the two pictures move together (no offset), the joints-vs-video estimate was a
    poor match (DROID exterior cameras that mostly see the person, Dec 19) and the finding drops to
    a note. If the other camera shows the same offset, the message says so."""
    est = {(e.episode, e.camera): e for e in ests}
    res = []
    for f in out:
        if f.code != "lag.desync" or f.episode is None:
            res.append(f)
            continue
        ep = eps.get(f.episode)
        vfs = {v.camera: v for v in videos.get(f.episode, [])}
        me, mine = vfs.get(f.camera), est.get((f.episode, f.camera))
        med, _ = typical.get(f.camera, (0.0, 0.0))
        refs = []
        for cam, v in vfs.items():
            o = est.get((f.episode, cam))
            if cam == f.camera or o is None or cam not in typical or not np.isfinite(o.lag_ms):
                continue
            omed, olim = typical[cam]
            if abs(o.lag_ms - omed) < olim and o.corr >= th.lag_min_corr and (mine is None or o.corr >= mine.corr):
                refs.append((o.corr, cam, v, o.lag_ms, omed))
        if me is None or ep is None or not ep.fps or not refs:
            res.append(f)
            continue
        _, cam, v, olag, omed = max(refs, key=lambda x: x[0])   # the reference whose own lag is surest
        off, r, vfps = _camera_offset(me, v, th.lag_window_s)
        expect = (f.value or 0.0) - olag      # offset between the two pictures if this camera really shifted
        usual = med - omed                    # their offset in a normal episode (cameras differ in latency)
        want = expect - usual
        frame_ms = 1000.0 / vfps if vfps else 0.0   # the pictures are compared frame by frame
        if not vfps or not np.isfinite(off) or r < 0.5 or abs(want) < 2 * frame_ms:
            res.append(f)       # weak match between the two cameras, or too small a shift to tell apart
        elif (off - usual) * want > 0 and abs(off - expect) <= max(frame_ms, 0.35 * abs(want)):
            msg = f.message.replace("; not confirmed: the two halves of the episode disagree",
                                    "; the two halves of the episode disagree")
            res.append(dataclasses.replace(f, message=msg + f"; {cam} confirms the shift (this camera's picture "
                                                            f"moves {abs(off):.0f} ms {'after' if off >= 0 else 'before'} it, "
                                                            f"usually {usual:.0f} ms)"))
        elif abs(off - usual) <= max(0.5 * frame_ms, 0.25 * abs(want)):
            # one level down only: the second camera argues against the shift, it does not prove the match wrong
            res.append(dataclasses.replace(
                f, severity=WARN if f.severity == ERROR else INFO,
                message=f.message + f"; not confirmed: {cam} shows the same motion at the usual offset "
                                    f"({off:.0f} ms, usually {usual:.0f} ms, r={r:.2f}), so the joint match may be poor here"))
        else:
            res.append(f)
    return res
