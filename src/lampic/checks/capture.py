"""Checks for recordings made by a person wearing a camera: video plus sensor logs plus labels, no robot.

  integrity.sensor_*          the sensor log runs backwards, has a hole, stops before the video, or a
                              sensor repeats one reading
  integrity.duplicate_episode the same video file under two names
  schema.labels_*             the activity timeline stops long before the recording does, runs past its
                              end, or has an entry that ends before it starts
  video.frozen                the picture repeats while the gyroscope says the camera is turning
  lag.*                       how much later the video shows a turn than the gyroscope measured it
"""

from __future__ import annotations

import dataclasses
import re

import numpy as np

from ..config import Thresholds
from ..schema import ERROR, INFO, WARN, Dataset, Finding, VideoFeatures
from ._util import _runs
from .sync import LagEstimate, estimate_lag
from .video import _cam_rate, _clock, _thumbs, another_changes

GAP_S = 0.25          # a hole in a sensor log worth reporting (and at least 10 sample periods)
COVER_S = 1.0         # sensor log starting or ending this far from the video's start or end
SLIP_S = 0.05         # one step back smaller than this is a logger hiccup, not a scrambled clock
STUCK_S = 1.0         # a motion sensor held to a person's head never repeats one reading this long
TURNING = 0.15        # rad/s: the camera is clearly turning
LABEL_GAP_S = 60.0    # unlabelled end of a recording worth reporting

_MOTION = re.compile(r"(gyro|acc|accel)", re.I)
_AXIS = re.compile(r"^(.*?)[_.]?[xyz]$", re.I)


def _groups(cols: dict[str, np.ndarray], clock: list[str]) -> dict[str, list[str]]:
    """Clock column -> the columns it times: raw_gyro_ts times raw_gyro_x..z, and the first clock times
    everything that has no clock of its own."""
    own: dict[str, list[str]] = {c: [] for c in clock}
    prefix = {c: re.split(r"_(?:t|ts|time|timestamp)(?:_|$)", c, flags=re.I)[0] for c in clock}
    for name in cols:
        if name in own:
            continue
        hit = [c for c in clock if prefix[c] != c and name.startswith(prefix[c] + "_")]
        own[max(hit, key=lambda c: len(prefix[c])) if hit else clock[0]].append(name)
    return {c: v for c, v in own.items() if v}


def _s(x: float) -> str:
    return f"{x:.1f} s" if x < 90 else f"{x / 60:.1f} min"


def sensor_findings(name: str, cols: dict[str, np.ndarray], clock: list[str], video_start: float | None,
                    seconds: float, episode: int) -> tuple[list[Finding], tuple[np.ndarray, np.ndarray] | None]:
    """Findings for one sensor table, and (seconds on the video clock, turn rate) when it has a
    gyroscope. VIDEO_START is the time of the first video frame on the sensor's clock."""
    out: list[Finding] = []
    turn = None

    def add(code: str, sev: str, msg: str, value: float) -> None:
        # several streams of one phone usually fail together: one line per kind of fault is enough
        if not any(f.code == code for f in out):
            out.append(Finding("integrity", code, sev, f"{name}: {msg}", episode=episode, value=float(value)))

    main = cols[clock[0]]
    for c, members in _groups(cols, clock).items():
        t = cols[c]
        ok = np.isfinite(t)
        # the first rows can hold the last reading a phone had before the recording began
        begin = np.nanmin(main) if np.isfinite(main).any() else -np.inf
        old = ok & (t < begin - COVER_S) if c != clock[0] else np.zeros(len(t), bool)
        if old.any() and not old[int(old.sum()):].any():
            add("integrity.sensor_old_rows", INFO, "old first row", begin - t[old].min())
            ok &= ~old
        if ok.sum() < 3:
            continue
        core = any(_MOTION.search(m) for m in members)   # accelerometer or gyroscope, not a side sensor
        what = ", ".join(sorted({(m.group(1) if (m := _AXIS.match(x)) else x) for x in members})[:3])
        t = t[ok]
        dt = np.diff(t)
        back = int((dt < 0).sum())
        if back:
            k = int(np.argmax(dt < 0))
            small = -dt.min() < SLIP_S and back <= max(3, 0.0001 * len(t))
            add("integrity.sensor_time_order", WARN if small else ERROR,
                f"time in {c} jumps backwards {back} time{'s' if back > 1 else ''} (first by {-dt[k] * 1000:.0f} ms at "
                f"row {k + 1})" + ("" if small else ": readings land on the wrong frames"), back)
            if not small:
                continue
        steps = dt[dt > 0]
        if not len(steps):
            add("integrity.sensor_time_order", ERROR, f"{c} is the same in every row", len(t))
            continue
        period = float(np.median(steps))
        start = video_start if video_start is not None else (0.0 if 0 <= t[0] < COVER_S else None)
        holes = np.nonzero(dt > max(GAP_S, 10 * period))[0]
        if len(holes):
            miss = float(dt[holes].sum())
            k = int(holes[0])
            at = f"first at {_clock(t[k] - start)}" if start is not None else f"first at row {k + 1}"
            add("integrity.sensor_gap", ERROR if core and (miss >= 1.0 or miss > 0.02 * (t[-1] - t[0])) else WARN,
                f"no {what} readings for {_s(miss)} in {len(holes)} hole{'s' if len(holes) > 1 else ''} ({at}, longest "
                f"{_s(float(dt.max()))})", miss)
        if start is not None and seconds > 0:
            late, early = max(0.0, t[0] - start), max(0.0, start + seconds - t[-1])
            if late >= seconds or early >= seconds:
                add("integrity.sensor_coverage", ERROR,
                    f"{what} readings and the video do not overlap in time at all: wrong file, or two different clocks",
                    seconds)
            elif max(late, early) > COVER_S:
                lost = late + early
                part = (f"start {_s(late)} after the video" if late >= early else
                        f"stop {_s(early)} before the video ends")
                add("integrity.sensor_coverage", ERROR if core and (lost > 0.02 * seconds or lost > 10) else WARN,
                    f"{what} readings {part}: that part of the video has no sensor data", lost)
        blank = {m: int((~np.isfinite(cols[m])).sum()) for m in members}
        blank = {m: k for m, k in blank.items() if 0 < k < len(cols[m])}     # wholly blank = not recorded
        if blank:
            m, k = max(blank.items(), key=lambda kv: kv[1])
            share = k / len(cols[m])
            add("integrity.sensor_blank", INFO if share < 0.001 or k < 3 else ERROR if core and share > 0.01 else WARN,
                f"{len(blank)} column{'s have' if len(blank) > 1 else ' has'} blank or NaN cells (most in {m}: {k} of "
                f"{len(cols[m])} rows)", k)
        axes: dict[str, list[str]] = {}
        for m in members:
            a = _AXIS.match(m)
            if a and _MOTION.search(m):
                axes.setdefault(a.group(1), []).append(m)
        for sensor, ax in axes.items():
            if len(ax) != 3:
                continue
            X = np.stack([cols[a][ok] for a in ax], axis=1)
            same = np.r_[False, np.all(np.diff(X, axis=0) == 0, axis=1)]
            for a, b in _runs(same):
                held = float(t[b] - t[max(a - 1, 0)])
                if held >= STUCK_S:
                    at = f" from {_clock(t[a] - start)}" if start is not None else ""
                    add("integrity.sensor_stuck", ERROR,
                        f"{sensor} repeats one reading for {_s(held)}{at}: the sensor or the logger froze", held)
                    break
            if "gyro" in sensor.lower() and start is not None and (turn is None or not sensor.lower().startswith("raw")):
                good = np.isfinite(X).all(axis=1)
                turn = ((t[good] - start).astype(np.float64), np.linalg.norm(X[good], axis=1).astype(np.float32))
    return out, turn


# ------------------------------------------------------------------ whole recordings


def check_small_sensor_flaws(ds: Dataset) -> list[Finding]:
    """Flaws too small to judge a recording by, counted once for the whole dataset."""
    out = []
    rec = [(ep, f) for ep in ds.episodes for f in ep.load_findings if f.severity == INFO]
    n = len(ds.episodes)
    old = [(ep, f) for ep, f in rec if f.code == "integrity.sensor_old_rows"]
    if old:
        names = ", ".join(str(ep.index) for ep, _ in old[:5]) + (", ..." if len(old) > 5 else "")
        out.append(Finding("integrity", "integrity.sensor_old_rows", WARN,
                           f"{len(old)} of {n} recordings (episodes {names}) begin with a sensor reading left over from "
                           f"before the recording, up to {_s(max(f.value for _, f in old))} old. The rest is fine: skip "
                           f"rows whose own timestamp is older than the recording", value=float(len(old))))
    blank = [ep for ep, f in rec if f.code == "integrity.sensor_blank"]
    if blank:
        out.append(Finding("integrity", "integrity.sensor_blank", WARN,
                           f"{len(blank)} of {n} recordings have a few blank sensor cells (under 0.1% of rows): fill or "
                           f"skip them, or a mean over the column becomes NaN", value=float(len(blank))))
    return out


def check_duplicates(ds: Dataset) -> list[Finding]:
    out, first = [], {}
    for ep in ds.episodes:
        if ep.fingerprint is None:
            continue
        if ep.fingerprint in first:
            e = first[ep.fingerprint]
            out.append(Finding("integrity", "integrity.duplicate_episode", ERROR,
                               f"same video file as episode {e} ({ds.episode_labels.get(e, e)}): it counts double in "
                               f"training and can land in both train and test", episode=ep.index, value=float(e)))
        else:
            first[ep.fingerprint] = ep.index
    return out


_START = ("start_s", "start", "start_time", "start_sec", "t_start", "begin")
_END = ("end_s", "end", "end_time", "end_sec", "t_end", "stop")
_PARENT = ("video_id", "recording_id", "source_id", "source_video", "parent_id", "session_id")


def timelines(side: dict) -> dict[str, list[tuple[float, float]]]:
    """Lists of {start, end, ...} entries in a JSON description, in seconds."""
    out = {}
    for name, v in side.items():
        if not (isinstance(v, list) and v and all(isinstance(x, dict) for x in v)):
            continue
        a = next((k for k in _START if isinstance(v[0].get(k), (int, float))), None)
        b = next((k for k in _END if isinstance(v[0].get(k), (int, float))), None)
        if a and b and all(isinstance(x.get(a), (int, float)) and isinstance(x.get(b), (int, float)) for x in v):
            out[name] = [(float(x[a]), float(x[b])) for x in v]
    return out


def _parent(ds: Dataset, ep) -> str | None:
    """The recording a clip was cut from, when its description names one other than itself."""
    own = ds.episode_labels.get(ep.index, "").rpartition("/")[2]
    for k in _PARENT:
        v = ep.sidecar.get(k)
        if isinstance(v, str) and v and v != own and own.startswith(v):
            return v
    return None


def check_labels(ds: Dataset) -> list[Finding]:
    """Do the activity labels cover the recording? Clips cut from a longer recording repeat that
    recording's timeline; the clips of one recording together are then the least it can have lasted."""
    out: list[Finding] = []
    clips: dict[tuple[str, str], list] = {}
    for ep in ds.episodes:
        parent = _parent(ds, ep)
        for name, spans in timelines(ep.sidecar).items():
            bad = [i for i, (a, b) in enumerate(spans) if b < a]
            if bad:
                out.append(Finding("schema", "schema.labels_order", WARN,
                                   f"{name}: {len(bad)} entr{'ies end' if len(bad) > 1 else 'y ends'} before "
                                   f"{'they start' if len(bad) > 1 else 'it starts'} (first is entry {bad[0] + 1})",
                                   episode=ep.index, value=float(len(bad))))
            end = max(b for _, b in spans)
            if parent is not None:
                clips.setdefault((name, parent), []).append((ep, end))
                continue
            gap = ep.seconds - end
            if gap > LABEL_GAP_S:
                out.append(Finding("schema", "schema.labels_stop_early", WARN,
                                   f"{name} stops at {_clock(end)} but the recording lasts {_clock(ep.seconds)}: the "
                                   f"last {_s(gap)} have no label", episode=ep.index, value=gap))
            elif -gap > max(1.0, 0.01 * ep.seconds):
                out.append(Finding("schema", "schema.labels_past_end", WARN,
                                   f"{name} runs to {_clock(end)} but the recording ends at {_clock(ep.seconds)}: the "
                                   f"labels belong to a longer version of this video", episode=ep.index, value=-gap))
    for (name, parent), group in clips.items():
        end = max(e for _, e in group)
        least = sum(ep.seconds for ep, _ in group)
        if least - end > LABEL_GAP_S:
            out.append(Finding("schema", "schema.labels_stop_early", WARN,
                               f"{name} of recording {parent} stops at {_clock(end)}, but its {len(group)} clips here "
                               f"already add up to {_clock(least)}: at least {_s(least - end)} have no label",
                               episode=group[0][0].index, value=least - end))
    return out


# ------------------------------------------------------------------ video


def _bridge(still: np.ndarray, diff: np.ndarray, most: int = 3, blip: float = 2.0) -> np.ndarray:
    """Join repeated-picture runs split by a tiny change of a few frames: video encoders redraw the
    whole picture every second or so, and the redrawn copy differs slightly."""
    out = still.copy()
    runs = _runs(still)
    for (_, b), (c, _) in zip(runs, runs[1:], strict=False):
        if c - b - 1 <= most and np.all(diff[b + 1:c] < blip):
            out[b + 1:c] = True
    return out


def check_frozen_view(ds: Dataset, videos: dict[int, list[VideoFeatures]], th: Thresholds) -> list[Finding]:
    """The same picture again and again. With a gyroscope it is a fault only while the camera turns;
    without one, a long stretch is worth a look (a camera on a person's head never holds that still), and a shorter
    one while another camera goes on."""
    out: list[Finding] = []
    eps = {e.index: e for e in ds.episodes}
    for ei, vfs in videos.items():
        turn = eps[ei].turn
        for vf in vfs:
            if len(vf.t) < 3:
                continue
            fps, _ = _cam_rate(vf, eps[ei].fps)
            still = (vf.diff <= th.frozen_diff) & (vf.luma_std >= th.uniform_std)
            still[0] = False
            if turn is not None:
                still = _bridge(still, vf.diff)
            hits = []
            for a, b in _runs(still):
                a0 = max(a - 1, 0)
                held = float(vf.t[b] - vf.t[a0]) + 1 / fps
                if turn is not None:
                    sel = (turn[0] >= vf.t[a0]) & (turn[0] <= vf.t[b])
                    if held >= 0.5 and sel.any() and float(np.mean(turn[1][sel])) > TURNING:
                        hits.append((a0, b, held))
                elif held >= 2 * th.frozen_still_s or (held >= th.frozen_still_s
                                                       and another_changes(vfs, vf, vf.t[a0: b + 1], th)):
                    hits.append((a0, b, held))
            if not hits:
                continue
            a0, b, _ = hits[0]
            total = sum(h for _, _, h in hits)
            n = f" in {len(hits)} stretches" if len(hits) > 1 else ""
            if turn is not None:
                sev, why = ERROR, "while the gyroscope shows the camera turning"
            else:
                sev, why = WARN, "with no sensor to tell a frozen recorder from a camera lying still"
            out.append(Finding("video", "video.frozen" if turn is not None else "video.static_view", sev,
                               f"{vf.camera}: the same picture for {_s(total)}{n}, first at {_clock(vf.t[a0])}, {why}",
                               episode=ei, camera=vf.camera, frames=(int(a0), int(b)), value=total,
                               thumbs=_thumbs(vf, [a0, (a0 + b) // 2, b])))
    return out


def check_gyro_lag(ds: Dataset, videos: dict[int, list[VideoFeatures]], th: Thresholds
                   ) -> tuple[list[Finding], list[LagEstimate]]:
    """Whole-picture motion against the gyroscope's turn rate. A camera and a gyroscope in one phone
    turn together, so any delay between them comes from the recording's timestamps."""
    out: list[Finding] = []
    ests: list[LagEstimate] = []
    ends: dict[tuple[int, str], tuple[float, float]] = {}
    eps = {e.index: e for e in ds.episodes}
    seen = 0
    for ei, vfs in videos.items():
        if eps[ei].turn is None:
            continue
        t, w = eps[ei].turn
        if len(t) < 100:
            continue
        rate = 1.0 / float(np.median(np.diff(t)))
        for vf in vfs:
            if len(vf.t) < 60:
                continue
            seen += 1
            # flow at frame i is the motion between frames i-1 and i: it belongs half a frame earlier
            mid = dataclasses.replace(vf, t=vf.t - 0.5 * _cam_rate(vf, eps[ei].fps)[1])
            lag, r, lx, cy = estimate_lag(t, w.astype(np.float64), mid, rate, th.lag_window_s)
            ests.append(LagEstimate(ei, vf.camera, lag, r, lx, cy))
            span = float(vf.t[-1])
            if span >= 120:
                part = []
                for lo, hi in ((0, span / 4), (span * 3 / 4, span)):
                    s = (t >= lo) & (t <= hi)
                    lg, rr, *_ = estimate_lag(t[s], w[s].astype(np.float64), mid, rate, th.lag_window_s)
                    part.append(lg if rr >= th.lag_error_min_corr else float("nan"))
                ends[(ei, vf.camera)] = (part[0], part[1])
    good = [e for e in ests if np.isfinite(e.lag_ms) and e.corr >= th.lag_min_corr]
    if seen and len(good) < 3:
        out.append(Finding("lag", "lag.unmeasured", INFO,
                           f"video against gyroscope: measurable in only {len(good)} of {seen} recordings"))
    if len(good) >= 3:
        lags = np.array([e.lag_ms for e in good])
        med = float(np.median(lags))
        spread = float(np.median(np.abs(lags - med))) * 1.4826
        out.append(Finding("lag", "lag.typical", WARN if abs(med) >= th.lag_abs_warn_ms else INFO,
                           f"the video {'lags' if med >= 0 else 'leads'} the gyroscope by {abs(med):.0f} ms (median of "
                           f"{len(good)} recordings, spread +/-{spread:.0f} ms; one frame = {1000 / ds.fps:.0f} ms)",
                           value=med))
        limit = max(th.lag_warn_ms, 1.5 * 1000 / ds.fps, 3 * spread)
        for e in good:
            dev = e.lag_ms - med
            if abs(dev) >= limit and e.corr >= th.lag_desync_min_corr:
                sure = abs(dev) >= max(th.lag_error_ms, 5 * spread) and len(good) >= 8
                out.append(Finding("lag", "lag.desync", ERROR if sure else WARN,
                                   f"{e.camera}: the video {'lags' if e.lag_ms >= 0 else 'leads'} the gyroscope by "
                                   f"{abs(e.lag_ms):.0f} ms in this recording, against a typical {med:.0f} ms "
                                   f"(match r={e.corr:.2f})", episode=e.episode, camera=e.camera, value=e.lag_ms))
    for (ei, cam), (a, b) in ends.items():
        if np.isfinite(a) and np.isfinite(b) and abs(b - a) >= th.lag_error_ms:
            out.append(Finding("lag", "lag.drift", ERROR,
                               f"{cam}: the video and the gyroscope drift apart, from {a:.0f} ms at the start to "
                               f"{b:.0f} ms at the end", episode=ei, camera=cam, value=b - a))
    return out, ests
