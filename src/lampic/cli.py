"""lampic command line.

    lampic audit <path-or-hf-id> [--out DIR] [--fail-on error|warn] [--episodes 0-49,60]
                 [--max-episodes N] [--no-video] [--workers N] [--set name=value ...]

    lampic export <path-or-hf-id> --out DIR [--quarantine quarantine.json] [--exclude-warn]
                  [--episodes 0-49,60] [--max-episodes N] [--no-video] [--workers N]

    lampic watch <folder> [--out DIR] [--beep] [--no-prompt] [--no-video] [--target ...]
    lampic watch --record [--out DIR] [--beep] -- <lerobot-record args...>

    lampic setup-check <path-or-hf-id> --stack openvla --repo PATH --key DATASET_KEY [--env libero]

    lampic diff-runs GOOD.json BAD.json [--out diff-report/]

    lampic report AUDIT_OUT_DIR --out report.html [--gpu-cost-per-hour RATE] [--run-hours HOURS]

    lampic safe-copy AUDIT_OUT_DIR [--out safe-to-send.json]

Exit codes: 0 = gate passed / export succeeded, 1 = gate failed (quarantined episodes or
dataset errors), 2 = could not read or write the input.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import re
import sys
import time
import traceback
from functools import partial

from . import __version__, _json


def _target(name: str) -> str:
    from .checks.gripper import resolve_target

    try:
        return resolve_target(name)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def _parse_episodes(s: str | None) -> list[int] | None:
    if not s:
        return None
    out: list[int] = []
    for part in filter(None, (p.strip() for p in s.split(","))):
        m = re.fullmatch(r"(\d+)(?:\s*-\s*(\d+))?", part)
        first, last = (int(m[1]), int(m[2] or m[1])) if m else (1, 0)
        if first > last:
            raise ValueError(f"--episodes: {part!r} is not an episode or a range like 0-49")
        out.extend(range(first, last + 1))
    return out


def _above_zero(kind: type):
    """The type of an option that counts or measures something."""
    def parse(text: str):
        try:
            v = kind(text)
        except ValueError:
            v = 0
        if not 0 < v < float("inf"):
            raise argparse.ArgumentTypeError(f"{text!r} is not a {'whole ' if kind is int else ''}number above 0")
        return v
    return parse


VIDEO_SAMPLE = 10


def _add_source_args(sp: argparse.ArgumentParser, multi: bool = False) -> None:
    if multi:
        sp.add_argument("sources", nargs="+", metavar="source")
    else:
        sp.add_argument("source")
    sp.add_argument("--episodes", help="e.g. 0-49,60")
    sp.add_argument("--max-episodes", type=_above_zero(int))
    sp.add_argument("--no-video", action="store_true", help="skip video decoding (checks 6 and 7)")
    sp.add_argument("--full-video", action="store_true",
                    help="decode video for every episode (default for audit: an evenly spread sample, see --video-episodes)")
    sp.add_argument("--video-episodes", type=_above_zero(int), default=VIDEO_SAMPLE, metavar="N",
                    help=f"audit: decode video for N evenly spread episodes (default {VIDEO_SAMPLE})")
    sp.add_argument("--workers", type=_above_zero(int), help="video decode processes (default: CPU count, max 8)")
    sp.add_argument("--revision", help="Hugging Face dataset revision")
    sp.add_argument("--cache-dir", help="where Hugging Face downloads go (default ~/.cache/lampic)")
    sp.add_argument("--state-topic", help="MCAP: joint state topic")
    sp.add_argument("--action-topic", help="MCAP: command/leader topic")
    sp.add_argument("--mcap-time", choices=["log", "header"], default="log",
                    help="MCAP: use log time or header.stamp as the sample time")
    sp.add_argument("--fps", type=_above_zero(float), help="HDF5: override sampling rate (Hz) when not stored in file")
    sp.add_argument("--target", type=_target, metavar="MODEL",
                    help="model you will train: openvla, libero, droid, openpi-aloha (also openpi-droid, "
                         "openpi-libero). Checks the gripper direction and range against that model's convention")
    sp.add_argument("--gripper", action="append", default=None, metavar="NAME",
                    help="state joint name (or index) that is a gripper, if not named so")
    sp.add_argument("--norm-stats", metavar="FILE", help="stats a model will normalise with: OpenPI norm_stats.json, LeRobot stats.json, a LeRobot normaliser .safetensors, or a checkpoint folder")
    sp.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="override a threshold")
    sp.add_argument("--quiet", action="store_true")


def _load_source(args, log):
    from .loaders import load, resolve

    t0 = time.time()
    eps = _parse_episodes(args.episodes)
    try:
        path = resolve(args.source, cache_dir=args.cache_dir, revision=args.revision,
                       episodes=eps, max_episodes=args.max_episodes, video=not args.no_video,
                       hint=getattr(args, "key", None))
    except Exception as e:
        raise _plain_hf_error(e, args.source) from e
    ds = load(
        path,
        episodes=eps,
        max_episodes=args.max_episodes,
        state_topic=args.state_topic,
        action_topic=args.action_topic,
        time_source=args.mcap_time,
        fps=args.fps,
        video=not args.no_video,
    )
    _note_absent_episodes(ds, eps, args)
    secs = time.time() - t0
    kind = ds.fmt if ds.version in ("", ds.fmt) else f"{ds.fmt} {ds.version}"
    log(f"loaded {len(ds.episodes)} episodes ({kind}, {ds.fps:g} fps) in {secs:.1f} s")
    if secs > 20 and _is_hub_id(args.source) and not _hf_token():
        log("tip: Hugging Face slows down anonymous downloads; `hf auth login` (free account) makes them faster")
    return ds, eps


def _note_absent_episodes(ds, asked: list[int] | None, args) -> None:
    """--episodes 0-99 on a dataset with 60: a gate for those 100 must not pass on the 60 that are there."""
    from .schema import ERROR, Finding

    seen = {ep.index for ep in ds.episodes}
    absent = sorted(set(asked or []) - seen - {f.episode for f in ds.load_findings})
    if absent and seen and (args.max_episodes is None or len(seen) < args.max_episodes):
        has = f" (it has {ds.total_episodes})" if getattr(ds, "total_episodes", None) else ""
        ds.load_findings.append(Finding(
            "schema", "schema.no_such_episode", ERROR,
            f"asked for episode{'s' if len(absent) > 1 else ''} {_ep_list(absent)}, which this dataset doesn't "
            f"have{has}. The other episodes asked for were checked"))


def _plain_hf_error(e: Exception, source: str) -> Exception:
    """Hugging Face errors in plain words (an unknown id comes back as 'Invalid username or password')."""
    from .net import unreachable

    try:
        from huggingface_hub.errors import GatedRepoError, LocalEntryNotFoundError, RepositoryNotFoundError
    except Exception:
        return e
    if isinstance(e, GatedRepoError):
        return FileNotFoundError(f"{source} is gated on Hugging Face: accept its terms on the dataset page, "
                                 f"then run `hf auth login` and try again")
    if isinstance(e, RepositoryNotFoundError):
        return FileNotFoundError(f"no Hugging Face dataset named {source}, and no folder with that path here (check "
                                 f"the spelling; if the dataset is private, run `hf auth login` first)")
    code = getattr(getattr(e, "response", None), "status_code", None)
    if code == 429 or "HTTP 429" in str(e) or "429 Client Error" in str(e):
        return FileNotFoundError("Hugging Face is limiting downloads from this network. Sign in for a higher "
                                 "limit (free): run `hf auth login`, then try again")
    if not os.path.exists(source) and (unreachable(e) or isinstance(e, LocalEntryNotFoundError)):
        if "://" in source and not source.startswith("hf://"):
            return FileNotFoundError(f"{source} could not be reached: {e}")
        if os.environ.get("HF_HUB_OFFLINE", "").upper() in ("1", "ON", "YES", "TRUE"):
            return FileNotFoundError(f"no folder {source} here (HF_HUB_OFFLINE is set, so it was not looked up on "
                                     f"Hugging Face)")
        return FileNotFoundError(f"no folder {source} here, and Hugging Face could not be reached to look for a "
                                 f"dataset with that name (is this machine online?)")
    return e


def _is_hub_id(source: str) -> bool:
    return ("/" in source and not os.path.exists(source) and "://" not in source
            and not source.startswith((".", "/", "~")))


def _hf_token() -> str | None:
    try:
        from huggingface_hub import get_token

        return get_token()
    except Exception:
        return None


def _err(msg: str) -> None:
    sys.stdout.flush()
    print(msg, file=sys.stderr, flush=True)


def _check_hf_exists(source: str, revision: str | None = None) -> None:
    """Verify a Hugging Face dataset exists before printing detected setup lines."""
    if not _is_hub_id(source):
        return
    parts = source.split("/")
    if len(parts) < 2:
        return
    repo_id = "/".join(parts[:2])
    from ._paths import repo_revision

    revision = repo_revision(revision)
    try:
        from huggingface_hub import HfApi
        from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError
    except Exception:
        return
    try:
        HfApi().dataset_info(repo_id, revision=revision)
    except (RepositoryNotFoundError, GatedRepoError) as e:
        raise _plain_hf_error(e, source) from e
    except Exception:
        # Offline or transient network issues are handled during the actual load.
        return



def _norm_stats_option(args) -> dict | None:
    from .checks.norm import load_norm_stats

    try:
        return load_norm_stats(args.norm_stats) if args.norm_stats else None
    except Exception as e:  # noqa: BLE001  any file can be named here
        raise ValueError(f"--norm-stats {args.norm_stats}: {getattr(e, 'strerror', None) or e}") from e


def _read_options(args) -> tuple:
    """(thresholds, options for the headline checks). Read before the dataset, and --out tried, so that a typo costs
    a second and not the download or the audit."""
    from ._paths import check_writable
    from .config import Thresholds, apply_overrides

    _parse_episodes(getattr(args, "episodes", None))
    th = apply_overrides(Thresholds(), args.set)
    stats = _norm_stats_option(args)
    check_writable(args.out)
    return th, {"target": args.target, "grippers": args.gripper, "norm_stats": stats}


class _Stop(Exception):
    """Nothing can be checked. Holds the one line that says why; the exit code is 2."""


def _open_dataset(args, log) -> tuple:
    """(dataset, episodes asked for, thresholds, options for the headline checks) of `audit` and `export`."""
    if not args.no_video and not _have_video():
        # plain `pip install lampic`: run every non-camera check rather than stopping, and say so
        # again in the report, the JSON and at the end of the summary (video.not_checked)
        args.no_video = True
        args.video_missing_extra = True
        print('lampic: WARNING camera checks will not run (they need: pip install "lampic[video]")', file=sys.stderr)
    try:
        th, options = _read_options(args)
    except (OSError, ValueError) as e:
        raise _Stop(str(e)) from e
    try:
        ds, eps = _load_source(args, log)
    except ModuleNotFoundError:
        raise
    except Exception as e:
        if os.environ.get("LAMPIC_DEBUG"):
            traceback.print_exc()
        raise _Stop(str(e) if isinstance(e, FileNotFoundError) else f"cannot read {args.source}: {e}") from e
    if not ds.episodes:
        errs = [f.message for f in ds.load_findings if f.severity == "error"]
        if errs:
            more = f" (and {len(errs) - 1} more like it)" if len(errs) > 1 else ""
            raise _Stop(f"none of the episodes in {args.source} could be read, so nothing was checked. "
                        f"First problem: {errs[0]}{more}")
        asked = f" (asked for episodes {args.episodes})" if args.episodes else ""
        raise _Stop(f"no episodes loaded from {args.source}{asked}: nothing was checked")
    return ds, eps, th, options


def _interactive(args) -> bool:
    return not args.json and sys.stdin.isatty() and sys.stderr.isatty()


def _detect_setup(args, detected: list[str]) -> tuple[str, str, str | None]:
    """--repo, --key and --env when not given: from the current folder, the dataset name and the
    eval scripts present. Each one found goes into DETECTED, printed before the result."""
    from .setupcheck.detect import detect_env, find_repo, match_keys
    from .setupcheck.openvla import OpenVLA

    repo = args.repo
    if repo is None:
        repo = find_repo(os.getcwd())
        if repo is None:
            raise FileNotFoundError("run this inside your OpenVLA checkout (the folder with prismatic/), "
                                    "or pass --repo PATH")
        detected.append(f"detected   training code: {repo}")
    key = args.key
    if key is None:
        if not os.path.isdir(repo):
            raise FileNotFoundError(f"--repo path does not exist: {repo}")
        keys = list(OpenVLA(repo).registry())
        key, choices = match_keys(args.source, keys)
        if key is None and choices and _interactive(args):
            sys.stderr.write("Which dataset key does your training config use for this recording?\n")
            for i, k in enumerate(choices, 1):
                sys.stderr.write(f"  {i}. {k}\n")
            sys.stderr.write("Number: ")
            sys.stderr.flush()
            ans = sys.stdin.readline().strip()
            if ans.isdigit() and 1 <= int(ans) <= len(choices):
                key = choices[int(ans) - 1]
                detected.append(f"detected   dataset key: {key} (you picked it)")
        if key is None:
            hint = f": one of {', '.join(choices[:8])}" if choices else ""
            key_arg = "<one of the keys above>" if choices else "DATASET_KEY"
            raise ValueError(
                f"can't tell which dataset key {args.source} trains under; pass --key{hint}\n"
                f"  run: lampic setup-check {args.source} --key {key_arg}"
            )
        if not detected or not detected[-1].endswith("(you picked it)"):
            detected.append(f"detected   dataset key: {key} (from the dataset name)")
    env = args.env
    if env is None and os.path.isdir(repo):
        env = detect_env(repo, key)
        detected.append(f"detected   eval env: {env} (its eval script is in the checkout)" if env else
                        "detected   eval env: none found, so only the training side is checked")
    return repo, key, env


def _ask_closes(name: str, lo: float, hi: float) -> float | None:
    def fmt(v):
        return f"{v:g}"
    sys.stderr.write(f"Lampic can't see which way this gripper closes from the grasps in the data.\n"
                     f"In this recording, does gripper command '{name}' = {fmt(hi)} mean CLOSED? [y/n] ")
    sys.stderr.flush()
    ans = sys.stdin.readline().strip().lower()
    if ans in ("y", "yes"):
        return hi
    if ans in ("n", "no"):
        return lo
    return None


def _emit_setup_result(r, args, detected: list[str]) -> int:
    from .setupcheck.result import fmt as _fmt

    if r.status == "unknown" and not (r.lines and r.lines[-1].startswith("verdict")):
        r.lines.append("verdict    CANNOT TELL: lampic stopped before it could judge (please report this)")
    if args.json:
        r.data["detected"] = detected
        print(_json.dumps({"status": r.status, "lines": r.lines, "fixes": r.fixes,
                           "warnings": r.warnings, "data": r.data}))
    else:  # the answer first, then warnings / what to change, then how lampic got there
        verdict = next((ln for ln in reversed(r.lines) if ln.startswith("verdict")), None)
        if verdict:
            print("\n" + verdict[len("verdict"):].strip())
        if r.status == "ok":
            d = r.data or {}
            if "taught_close" in d and "taught_open" in d:
                print(f"  taught     close={_fmt(d['taught_close'])}, open={_fmt(d['taught_open'])}")
            if isinstance(d.get("frame_agreement"), dict) and d["frame_agreement"] and "robot_close" in d and "robot_open" in d:
                pcts = ", ".join(
                    f"{100 * a:.0f}%" + (f" ({n})" if n != "model" else "")
                    for n, a in d["frame_agreement"].items()
                )
                print(
                    f"  robot      gets demonstrator's open/close on {pcts} of frames "
                    f"(close={_fmt(d['robot_close'])}, open={_fmt(d['robot_open'])})"
                )
            elif "deploy_close" in d and "deploy_open" in d:
                print(f"  robot      close={_fmt(d['deploy_close'])}, open={_fmt(d['deploy_open'])}")
            if "taught_close" in d and "taught_open" in d:
                lo_t, hi_t = sorted([float(d["taught_close"]), float(d["taught_open"])])
                print(f"  range      {_fmt(lo_t)}..{_fmt(hi_t)}")
        if r.warnings:
            for w in r.warnings:
                print(f"  {w}")
        if r.fixes:
            print("\nfix:")
            for f in r.fixes:
                print(f"  {f}")
        print("\nhow lampic got there:")
        for ln in r.lines:
            if ln is not verdict:
                print(f"  {ln}")
    if getattr(args, "strict", False) and r.status == "ok" and r.warnings:
        return 1
    return {"ok": 0, "mismatch": 1}.get(r.status, 2)


def _run_setup_check_cmd(args, log) -> int:
    """0 = this setup handles the recording, 1 = mismatch, 2 = could not tell."""
    # a clean first screen: no Hugging Face download bars or sign-in nags
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    try:
        from huggingface_hub.utils import logging as hf_logging

        hf_logging.set_verbosity_error()
    except Exception:
        pass

    if getattr(args, "stock", None):
        from .setupcheck.stock import ensure_stock_repo

        try:
            stock_path, stock_slug, stock_short, stock_stack = ensure_stock_repo(
                args.stock, cache_dir=args.cache_dir
            )
        except (ValueError, RuntimeError, OSError) as ex:
            _err(f"lampic setup-check: {ex}")
            return 2
        if not args.json:
            print(f"using stock {stock_slug}@{stock_short} (unmodified)", flush=True)
        args.repo = stock_path
        if args.stack is None:
            args.stack = stock_stack

    from .setupcheck.pyreplay import Unsupported

    args.stack = args.stack or _detect_stack(args)
    unusable = (FileNotFoundError, OSError, ValueError, KeyError, Unsupported)
    detected: list[str] = []
    try:
        if args.closes_at is not None and not math.isfinite(args.closes_at):
            raise ValueError("--closes-at needs a number")
        if args.stack == "lerobot":
            return _emit_setup_result(_lerobot_setup(args), args, detected)
        # the checkout first: no download for a typo
        check = {"openvla": _openvla_setup, "openpi": _openpi_setup, "groot": _groot_setup}[args.stack](args, detected)
        _check_hf_exists(args.source, args.revision)
    except unusable as ex:
        _err(f"lampic setup-check: {ex.args[0] if isinstance(ex, KeyError) and ex.args else ex}")
        return 2
    if detected and not args.json:
        print("\n".join(detected), flush=True)
    args.no_video, args.full_video = True, False
    if args.max_episodes is None and not args.episodes:
        args.max_episodes = 20
    try:
        ds, _ = _load_source(args, log)
        r = check(ds, explicit_gripper=args.gripper, closes_at=args.closes_at,
                  ask=_ask_closes if _interactive(args) else None)
    except (OSError, ValueError) as ex:
        _err(f"lampic setup-check: {ex}")
        return 2
    return _emit_setup_result(r, args, detected)


def _detect_stack(args) -> str:
    """Which training code --repo, or the current folder, is a checkout of."""
    from .setupcheck.detect import find_repo
    from .setupcheck.groot import find_groot_repo
    from .setupcheck.openpi import find_openpi_repo

    if getattr(args, "policy", None):
        return "lerobot"
    start = args.repo or os.getcwd()
    found = (stack for stack, find in (("openvla", find_repo), ("openpi", find_openpi_repo), ("groot", find_groot_repo))
             if find(start))
    return next(found, "openvla")


def _openvla_setup(args, detected: list[str]):
    from .setupcheck.check import check_openvla, open_openvla

    args.repo, args.key, args.env = _detect_setup(args, detected)
    open_openvla(args.repo, args.key, args.env)
    return partial(check_openvla, repo=args.repo, key=args.key, env=args.env)


def _openpi_setup(args, detected: list[str]):
    from .setupcheck.openpi import OpenPI, check_openpi, find_openpi_repo

    repo = args.repo or find_openpi_repo(os.getcwd())
    if repo is None:
        raise FileNotFoundError("run this inside your OpenPI checkout (the folder with src/openpi/training/config.py), "
                                "or pass --repo PATH")
    if args.repo is None:
        detected.append(f"detected   training code: {repo} (OpenPI)")
    opi, config = OpenPI(repo), args.config
    if not config:
        config, choices = opi.match_config(args.source)
        if config is None:
            hint = f": one of {', '.join(choices[:8])}" if choices else ""
            raise ValueError(f"can't tell which OpenPI config {args.source} uses; pass --config{hint}")
        detected.append(f"detected   OpenPI config: {config}")
    opi.resolve_pipeline(config)
    _norm_stats_option(args)
    return partial(check_openpi, repo=repo, config_name=config, norm_stats_path=args.norm_stats)


def _groot_setup(args, detected: list[str]):
    from .setupcheck.groot import GR00T, check_groot, find_groot_repo

    repo = args.repo or find_groot_repo(os.getcwd())
    if repo is None:
        raise FileNotFoundError("run this inside your Isaac-GR00T checkout (the folder with gr00t/), or pass --repo PATH")
    if args.repo is None:
        detected.append(f"detected   training code: {repo} (GR00T)")
    GR00T(repo)
    return partial(check_groot, repo=repo)


def _lerobot_setup(args):
    from .setupcheck.lerobot import check_lerobot, parse_rename_map

    if not args.policy:
        raise ValueError("--policy is required with --stack lerobot")
    if args.eval_prompt is not None and args.eval_dataset is not None:
        raise ValueError("pass either --eval-prompt or --eval-dataset, not both")
    return check_lerobot(args.source, args.policy, rename_map=parse_rename_map(args.rename_map),
                         eval_prompt=args.eval_prompt, eval_dataset=args.eval_dataset, revision=args.revision,
                         train_dataset=args.train_dataset,
                         n_episodes=args.max_episodes or 6, skip_video=bool(args.no_video) or not _have_video())


def _have_video() -> bool:
    import importlib.util

    return all(importlib.util.find_spec(m) is not None for m in ("cv2", "av"))


def _run_audit_cmd(args, log) -> int:
    def fail(msg: str) -> int:
        _err(f"lampic: {msg}")
        before = os.path.join(args.out, "quarantine.json")
        if os.path.isfile(before):          # not the result of this audit, so `lampic report` must not find it
            kept = os.path.join(args.out, "quarantine.previous.json")
            try:
                os.replace(before, kept)
                _err(f"lampic: the verdicts of an earlier audit are now in {kept}")
            except OSError as e:
                _err(f"lampic: warning: {before} is from an earlier audit ({e.strerror})")
        if args.json:  # a CI script always gets JSON back
            print(_json.dumps({"tool": "lampic", "tool_version": __version__, "source": args.source,
                               "error": msg, "summary": {"passed": False}}, indent=None))
        return 2

    if args.source in args.discovery_errors:
        return fail(args.discovery_errors[args.source])
    try:
        return _audit_and_report(args, *_open_dataset(args, log))
    except _Stop as e:
        return fail(str(e))
    except ModuleNotFoundError:
        raise
    except Exception as e:
        traceback.print_exc(file=sys.stderr)
        return fail(f"audit crashed: {type(e).__name__}: {e}")


def _audit_and_report(args, ds, eps, th, options) -> int:
    from .engine import run_audit
    from .report import html_report, quarantine

    def progress(done, total):
        if not args.quiet and (done == total or done % 20 == 0):
            print(f"\r  video {done}/{total}", end="" if done < total else "\n", file=sys.stderr, flush=True)

    def on_joints_done(partial_findings):
        if args.quiet or args.json:
            return
        q_eps = sorted({f.episode for f in partial_findings if f.episode is not None and f.severity == "error"})
        if q_eps:
            head = ", ".join(str(i) for i in q_eps[:20])
            more = f" (+{len(q_eps) - 20} more)" if len(q_eps) > 20 else ""
            print(f"joints     {len(q_eps)} to keep out so far: {head}{more}", file=sys.stderr, flush=True)
        else:
            print("joints     0 to keep out so far", file=sys.stderr, flush=True)
        print("checking cameras...", file=sys.stderr, flush=True)

    res = run_audit(ds, th, workers=args.workers, video=not args.no_video,
                    all_loaded=(eps is None and args.max_episodes is None), progress=progress,
                    video_episodes=None if args.full_video else args.video_episodes,
                    on_joints_done=on_joints_done,
                    video_missing_extra=getattr(args, "video_missing_extra", False),
                    **options)
    os.makedirs(args.out, exist_ok=True)
    dpath = None
    det_doc = None
    if args.detect:
        if args.no_video:
            print("lampic: --detect needs video; ignored with --no-video", file=sys.stderr)
        else:
            from .vision import name_what_moved

            try:
                det_doc = name_what_moved(res)
                dpath = os.path.join(args.out, "detections.json")
                _json.write(det_doc, dpath)
            except Exception as e:  # model download or decode failure must not lose the audit
                print(f"lampic: --detect failed: {type(e).__name__}: {e}", file=sys.stderr)
    qpath = os.path.join(args.out, "quarantine.json")
    hpath = os.path.join(args.out, "autopsy.html")
    doc = quarantine.write(res, qpath, args.source, args.fail_on, getattr(args, "target", None))
    html_report.write(res, doc, hpath, detections=det_doc)

    s = doc["summary"]
    if args.json:
        print(_json.dumps(doc, indent=None))
    elif not args.quiet:
        print(_summary_text(doc, hpath, qpath, dpath))
    return 0 if s["passed"] else 1


def _batch_row(src: str, slug: str, out: str, rc: int) -> dict:
    """What the batch summary says about one dataset, from the verdicts its audit wrote."""
    from .report.quarantine import without_camera_check

    path = os.path.join(out, slug, "quarantine.json")
    if rc not in (0, 1) or not os.path.isfile(path):
        return {"source": src, "slug": slug, "exit_code": max(rc, 2), "verdict": "ERROR", "episodes_checked": 0,
                "kept": 0, "held": 0, "warned": 0, "not_checked_episodes": 0,
                "not_checked_checks": ["all (could not read)"], "report": None, "quarantine": None}
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    s = doc["summary"]
    held = set(doc["quarantine_episodes"]) | (set(doc["warn_episodes"]) if s["fail_on"] == "warn" else set())
    return {
        "source": src,
        "slug": slug,
        "exit_code": rc,
        "verdict": "PASS" if rc == 0 else "FAIL",
        "episodes_checked": s["episodes_checked"],
        "kept": max(0, s["episodes_checked"] - len(held)),
        "held": len(held),
        "warned": s["warned"],
        "not_checked_episodes": len(without_camera_check(doc)),
        "not_checked_checks": [c["label"] for c in s["checks"].values() if not c["ran"]],
        "report": f"{slug}/autopsy.html",
        "quarantine": f"{slug}/quarantine.json",
    }


def _run_batch_audit_cmd(args, log) -> int:
    from ._paths import check_writable
    from .report import batch as batch_report

    try:
        check_writable(args.out)
    except OSError as e:
        _err(f"lampic: {e}")
        return 2
    used_slugs: set[str] = set()
    rows: list[dict] = []
    for src in args.sources:
        slug = batch_report.slug_for_source(src, used_slugs)
        one = argparse.Namespace(**{**vars(args), "source": src, "out": os.path.join(args.out, slug),
                                    "json": False, "quiet": True})
        rows.append(_batch_row(src, slug, args.out, _run_audit_cmd(one, lambda *x: None)))

    summary = batch_report.write(rows, args.out)
    if args.json:
        print(_json.dumps(summary))
    elif not args.quiet:
        t = summary["totals"]
        print(f"\nBATCH  {t['datasets']} datasets: {t['passed']} passed, {t['failed']} failed, {t['errors']} error(s) | {t['kept']} kept, {t['held']} held")
        for r in rows:
            skipped = r["not_checked_checks"] + (
                [f"cameras of {r['not_checked_episodes']} episodes"] if r["not_checked_episodes"] else [])
            print(f"  {r['verdict']:<5} {r['source']}  (kept={r['kept']}, held={r['held']}, "
                  f"not checked={', '.join(skipped) or '0'})")
        print(f"\nBatch summary: {os.path.join(args.out, 'summary.html')}")
        print(f"Batch JSON:    {os.path.join(args.out, 'summary.json')}")
    return int(summary["exit_code"])


def _wrap(text: str, width: int, indent: str = "") -> str:
    """Wrap TEXT to WIDTH without cutting sentences; continuation lines get INDENT."""
    import textwrap

    text = " ".join(str(text).split())
    width = max(20, width)
    wrapped = textwrap.wrap(text, width) or [""]
    return ("\n" + indent).join(wrapped)


def _ep_list(ids: list[int], n: int = 12) -> str:
    ids = sorted(ids)
    more = f", and {len(ids) - n} more, listed in the report" if len(ids) > n else ""
    return ", ".join(str(i) for i in ids[:n]) + more


def _hours(h: float) -> str:
    """Recorded time in plain words: minutes under an hour, hours (one decimal) above."""
    if h * 60 < 1:
        return f"{round(h * 3600)} s"
    if h < 1:
        return f"{round(h * 60)} min"
    return f"{h:.1f} h"


def _cost_tag(f: dict) -> str:
    """Short note after a hold reason: whether the signal means the wrong thing, and what a lab test
    measured the fault to cost in training (nothing when it was not measured)."""
    from .cost import COSTS_SUCCESS, NO_COST_SEEN, POSSIBLE_COST

    parts = []
    if f.get("meaning"):
        parts.append("wrong meaning")
    c = f.get("training_cost")
    if c == COSTS_SUCCESS:
        parts.append("cost training success in a lab test")
    elif c == POSSIBLE_COST:
        parts.append("possible training cost in a lab test")
    elif c == NO_COST_SEEN:
        parts.append("no training cost seen in a lab test")
    return f" [{', '.join(parts)}]" if parts else ""


def _summary_text(doc: dict, hpath: str, qpath: str, dpath: str | None = None) -> str:
    """The terminal answer to an audit: the verdict, then why each episode is out, in plain words."""
    import shutil

    width = max(80, min(120, shutil.get_terminal_size((100, 24)).columns))
    s = doc["summary"]
    labels = {k: c["label"] for k, c in s["checks"].items()}
    eps = doc["episodes"]
    q, w = doc["quarantine_episodes"], [i for i in doc["warn_episodes"] if i not in doc["quarantine_episodes"]]
    out = []
    # a short aligned block, not one long line: "FAIL 522 episodes checked" read as "all 522 failed"
    n_eps = s["episodes_checked"]
    hrs = s.get("hours") or {}
    no_cams = any(f["code"] == "video.not_checked" for f in doc["dataset_findings"])
    if q:
        verdict = f"FAIL: {len(q)} episode{'s' if len(q) != 1 else ''} should come out before training"
    elif w:
        verdict = "PASS: nothing to keep out of training, but some episodes are worth a look"
    else:
        verdict = "PASS: nothing to keep out of training"
    if not s["passed"] and not q:
        stops = ("error", "warn") if s.get("fail_on") == "warn" else ("error",)
        if any(f["severity"] in stops for f in doc["dataset_findings"]):
            verdict = "FAIL: see the dataset problems below"
        else:
            verdict = f"FAIL: {len(w)} episode{'s have' if len(w) != 1 else ' has'} a warning, and --fail-on warn stops there"
    total = s.get("episodes_in_source")
    if total and total > n_eps:
        checked = f"{n_eps} of {total} episodes checked (a subset)"
    else:
        checked = f"{n_eps} episode{'s' if n_eps != 1 else ''} checked"
        if doc.get("partial_source"):
            checked += " (only these were fetched, a part of the source)"
    checked += f" in {s['seconds']} s"
    # three buckets that add up to the episodes checked
    rows = [(n_eps - len(q) - len(w), "fine"), (len(w), "worth a look (can still train on)"),
            (len(q), "keep out of training")]
    rows = [r for r in rows if r[0] or r[1] != "worth a look (can still train on)"]
    nw = max(len(str(n)) for n, _ in rows)
    out.append(f"\n{verdict}")
    out.append(f"\n  {checked}" + ("   CAMERAS NOT CHECKED" if no_cams else ""))
    for n, label in rows:
        out.append(f"  {n:>{nw}}  {label}")
    worn = doc.get("format") == "webdataset"
    if worn:
        out.append("  Video recordings with no robot joint data: the joint, gripper and command checks don't apply")
    if hrs.get("total"):
        out.append(f"  {'':>{nw}}  {_hours(hrs['total'])} recorded, {_hours(hrs['usable'])} of it in episodes you can "
                   f"train on")

    # the one problem that matters most, and where to look
    top = None
    if q:
        from .report.html_report import group_holds

        g = group_holds(q, {i: eps.get(str(i), {}).get("findings", []) for i in q}, worn)
        if g:
            top = g[0]
    elif w:
        from .report.html_report import hold_heading

        wg: dict[str, list] = {}
        code_of: dict[str, str] = {}
        for i in w:
            for f in eps.get(str(i), {}).get("findings", []):
                if f["severity"] == "warn" and i not in wg.setdefault(f["check"], []):
                    wg[f["check"]].append(i)
                    code_of.setdefault(f["check"], f["code"])
        if wg:
            # "robot not moving" is the least specific reason (a frozen sensor also looks still)
            k, ids = max(wg.items(), key=lambda kv: len(kv[1]) * (0.5 if kv[0] == "idle" else 1.0))
            top = (hold_heading(code_of[k], k, worn), ids)
    out.append("")
    if top:
        n = len(top[1])
        ids = sorted(top[1])
        eg = ", ".join(str(i) for i in ids[:5]) + (", ..." if n > 5 else "")
        out.append(f"  Biggest problem:  {top[0]}")
        out.append(f"                    {n} episode{'s' if n != 1 else ''}: {eg}")
    if q or w:
        out.append(f"  Next:             open {hpath}")
        from .report.html_report import export_hint

        command, know = export_hint(doc.get("format", ""), len(q), n_eps)
        if command:
            out.append(f"                    {command}   writes only the good episodes")
            out.append(f"                    {know}")

    if q:
        from .report.html_report import group_holds

        by_ep = {i: eps.get(str(i), {}).get("findings", []) for i in q}
        out.append("\nKeep out of training")
        for heading, ids in group_holds(q, by_ep, worn):
            ids_sorted = sorted(ids)
            ex_i = ids_sorted[0]
            fs = by_ep.get(ex_i, [])
            errs = [f for f in fs if f["severity"] == "error"] or fs
            tag = _cost_tag(errs[0]) if errs else ""
            out.append(f"  {heading}{tag}: {_ep_list(ids_sorted)}")
            more = f" (+{len(fs) - 1} more)" if len(fs) > 1 else ""
            msg = errs[0]["message"] if errs else "could not be read"
            prefix = f"    e.g. ep {ex_i}: " if len(ids_sorted) > 1 else f"    ep {ex_i}: "
            out.append(prefix + _wrap(msg + more, width - len(prefix), indent=" " * len(prefix)))

    if w:
        groups: dict[str, list] = {}
        example: dict[str, tuple] = {}
        for i in w:
            for f in eps.get(str(i), {}).get("findings", []):
                if f["severity"] != "warn":
                    continue
                key = f["check"]
                if i not in groups.setdefault(key, []):
                    groups[key].append(i)
                example.setdefault(key, (i, f["message"]))
        from .report.html_report import hold_heading

        out.append("\nWorth a look")
        for key, ids in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            n = len(ids)
            name = hold_heading("", key, worn) if worn else labels.get(key, key)
            out.append(f"  {name}: {n} episode{'s' if n != 1 else ''} ({_ep_list(ids)})")
            ex_i, ex_msg = example[key]
            prefix = f"    e.g. ep {ex_i}: "
            out.append(prefix + _wrap(ex_msg, width - len(prefix), indent=" " * len(prefix)))

    ds_warn = [f for f in doc["dataset_findings"] if f["severity"] in ("error", "warn")]
    if ds_warn:
        out.append("\nWhole dataset")
        for f in ds_warn:
            tag = "ERROR" if f["severity"] == "error" else "WARN "
            out.append(f"  {tag} " + _wrap(f["message"] + _cost_tag(f), width - 8, indent=" " * 8))
    if hrs.get("with_measured_cost"):
        out.append(f"\n{_hours(hrs['with_measured_cost'])} carry a fault that cost training success in a lab test")

    measured = [f for f in doc["dataset_findings"]
                if f["severity"] == "info" and f["code"] in ("gripper.convention", "lag.typical")]
    if measured:
        out.append("\nMeasured")
        for f in measured:
            out.append("  " + _wrap(f["message"], width - 4, indent="    "))
    sampled = [f for f in doc["dataset_findings"] if f["code"] == "video.sampled"]
    if sampled and sampled[0].get("value") is not None:
        out.append(f"  video checked on {int(sampled[0]['value'])} of the episodes; --full-video checks them all")

    out.append(f"\nWhy, with plots and frames: {hpath}")
    out.append(f"Verdicts for scripts:      {qpath}" + (f"\nDetected objects:          {dpath}" if dpath else ""))
    if no_cams:
        out.append('\nCameras were NOT checked. Install the video decoder and run again: pip install "lampic[video]"')
    return "\n".join(out)


def _run_export_cmd(args, log) -> int:
    from ._paths import check_writable, same_or_nested
    from .engine import _camera_names, run_audit
    from .export import check_out_dir, export_lerobot_v3
    from .report import quarantine

    try:
        ds, eps, th, options = _open_dataset(args, log)
    except _Stop as e:
        _err(f"lampic: {e}")
        return 2
    for f in ds.load_findings:
        if f.code == "schema.no_such_episode":
            _err(f"lampic: warning: {f.message}")
    if ds.fmt == "webdataset":
        print("lampic: export writes robot episodes as LeRobot v3.0, and these recordings have no joint data to "
              "write. Run `lampic audit` instead and filter on clean_episodes in quarantine.json", file=sys.stderr)
        return 2
    if getattr(args, "video_missing_extra", False) and _camera_names(ds):
        # without the decoder the copy would leave out every camera and its camera checks: stop
        print('lampic: this dataset has video, and exporting it needs the video decoder: '
              'pip install "lampic[video]" (or pass --no-video to export the joints only)', file=sys.stderr)
        return 2
    try:
        check_writable(args.out)
        if check_out_dir(args.out, ds, args.source, args.overwrite) and args.quarantine \
                and same_or_nested(args.quarantine, args.out):
            raise ValueError(f"--overwrite would delete {args.quarantine}, which this export reads. Move it out of "
                             f"{args.out} first.")
    except (OSError, ValueError) as e:
        print(f"lampic: {e}", file=sys.stderr)
        return 2

    try:
        if args.quarantine:
            qd = quarantine.check_same_dataset(args.quarantine, ds, args.source)
            if not qd.get("episode_fingerprints"):
                print("lampic: warning: that audit is from an older Lampic, so it can't be told whether the data changed "
                      "since. Audit again to be sure.", file=sys.stderr)
            keep, _ = quarantine.load_clean_episodes(args.quarantine, exclude_warn=args.exclude_warn)
            if not args.no_video and _camera_names(ds) and not (qd.get("summary", {}).get("checks", {}).get("video") or {}).get("ran"):
                print("lampic: warning: that audit did not check the cameras. For a clean export, audit without "
                      "--no-video first (or run export without --quarantine).", file=sys.stderr)
            elif any(d.get("code") == "video.sampled" for d in qd.get("dataset_findings", [])):
                print("lampic: warning: that audit decoded video for a sample of episodes only, so camera "
                      "problems in the rest were not checked. For a clean export, audit with --full-video "
                      "first (or run export without --quarantine).", file=sys.stderr)
        else:
            def progress(done, total):
                if not args.quiet and (done == total or done % 20 == 0):
                    print(f"\r  video {done}/{total}", end="" if done < total else "\n", file=sys.stderr, flush=True)

            res = run_audit(ds, th, workers=args.workers, video=not args.no_video,
                            all_loaded=(eps is None and args.max_episodes is None), progress=progress,
                            **options)
            drop_set = set(res.quarantined) | (set(res.warned) if args.exclude_warn else set())
            keep = [ep.index for ep in ds.episodes if ep.index not in drop_set]

        t0 = time.time()
        summary = export_lerobot_v3(
            ds,
            args.out,
            keep_episodes=keep,
            source=args.source,
            chunk_size=args.chunk_size,
            include_video=not args.no_video,
            overwrite=args.overwrite,
        )
    except Exception as e:
        print(f"lampic: export failed: {e}", file=sys.stderr)
        return 2

    if not args.quiet:
        print(f"\nEXPORTED LeRobot v3.0  {summary['total_episodes']} episodes · "
              f"{summary['total_frames']} frames · {len(summary['dropped_episodes'])} dropped · "
              f"{time.time() - t0:.1f} s")
        if summary["dropped_episodes"]:
            ids = summary["dropped_episodes"]
            print(f"  dropped: {ids[:30]}{' ...' if len(ids) > 30 else ''}")
        if args.no_video:
            print("  without camera pictures, because of --no-video")
        for fx in summary.get("video_length_fixes", [])[:10]:
            print(f"  episode {fx['episode']} {fx['camera']}: {fx['frames']} pictures for {fx['rows']} rows, "
                  "so each row got the picture nearest in time")
        if summary["retimed_episodes"]:
            print(f"  episodes {summary['retimed_episodes'][:30]}: the recorded clock had holes or jumps. LeRobot needs "
                  "even steps, so their rows were numbered at the dataset's rate")
        print(f"  wrote {summary['out_dir']}")
    return 0


def _run_watch(args: argparse.Namespace) -> int:
    from .live import LiveSupervisor, OperatorUI, run_lerobot_record_wrapped, watch_folder, write_shift_report

    try:
        th, options = _read_options(args)
    except (OSError, ValueError) as e:
        _err(f"lampic watch: {e}")
        return 2

    record_args = list(args.record_args or [])
    if record_args and record_args[0] == "--":
        record_args = record_args[1:]

    if not args.record and not args.folder:
        print("lampic watch: provide a folder to watch or pass --record -- <lerobot-record args>", file=sys.stderr)
        return 2

    source_label = "lerobot-record" if args.record else args.folder
    sup = LiveSupervisor(
        source=source_label,
        th=th,
        video=not args.no_video,
        fail_on=args.fail_on,
        **options,
    )
    ui = None if args.quiet else OperatorUI(
        beep=args.beep,
        prompt=not args.no_prompt,
        prompt_all=args.prompt_all,
    )

    rc = 0
    try:
        if args.record:
            rc = run_lerobot_record_wrapped(
                record_args=record_args,
                supervisor=sup,
                ui=ui,
                poll_s=args.poll,
            )
        else:
            watch_folder(
                root=args.folder,
                supervisor=sup,
                ui=ui,
                poll_s=args.poll,
                max_episodes=args.max_episodes,
                idle_timeout_s=args.idle_timeout,
                state_topic=args.state_topic,
                action_topic=args.action_topic,
                time_source=args.mcap_time,
            )
    except Exception as e:
        print(f"lampic watch: {e}", file=sys.stderr)
        return 2
    finally:
        os.makedirs(args.out, exist_ok=True)
        html_path = os.path.join(args.out, "shift_report.html")
        json_path = os.path.join(args.out, "shift_report.json")
        stats = write_shift_report(sup, html_path, json_path)
        if not args.quiet:
            print(
                f"\nshift complete · {stats['episodes_recorded']} recorded · "
                f"{stats['episodes_kept']} kept · {stats['episodes_rerecorded']} re-recorded · "
                f"{stats['episodes_discarded']} discarded · "
                f"usable {stats['usable_minutes']:.1f}/{stats['total_minutes']:.1f} min ({stats['yield_pct']}%)"
            )
            print(f"  wrote {html_path}\n  wrote {json_path}")
            if stats.get("delete_discarded_command"):
                where = f"open a terminal in {folder} and run" if (folder := stats["delete_discarded_in"]) else "run"
                print(f"  discarded episodes are still in the dataset. For a copy without them in "
                      f"{stats['delete_discarded_to']}, {where}:\n    {stats['delete_discarded_command']}")

    return rc



def _quiet_hf() -> None:
    """No Hugging Face download bars or sign-in nags on the first screen."""
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    try:
        from huggingface_hub.utils import logging as hf_logging

        hf_logging.set_verbosity_error()
    except Exception:
        pass


def _run_diff_runs_cmd(args, log) -> int:
    from ._paths import check_writable
    from .diff_runs import diff_runs

    _quiet_hf()
    try:
        check_writable(args.out)
        doc, rc = diff_runs(args.good, args.bad, args.out)
    except Exception as e:
        if os.environ.get("LAMPIC_DEBUG"):
            traceback.print_exc()
        _err(f"lampic diff-runs: {e}")
        return 2
    if args.json:
        print(_json.dumps(doc))
        return rc
    print(f"{doc['headline']}: {doc['good_name']} vs {doc['bad_name']}")
    for note in doc["notes"]:
        print(f"  note: {note}")
    for row in doc["rows"]:
        if row["status"] == "differs":
            line = f"  - {row['setting']}"
            if row.get("to_test"):
                line += f"  |  to test: {row['to_test']}"
            print(line)
    if not args.quiet:
        out_dir = os.path.normpath(args.out)
        print(f"  wrote {os.path.join(out_dir, 'report.html')}")
        print(f"  wrote {os.path.join(out_dir, 'diff.json')}")
    return rc


def _run_report_cmd(args, log) -> int:
    from .report.acceptance import generate_report

    try:
        meta = generate_report(
            args.audit_out_dir,
            args.out,
            gpu_cost_per_hour=args.gpu_cost_per_hour,
            run_hours=args.run_hours,
        )
    except Exception as e:
        if os.environ.get("LAMPIC_DEBUG"):
            traceback.print_exc()
        _err(f"lampic report: {e}")
        return 2
    if not args.quiet:
        if meta["mode"] == "batch":
            print(f"REPORT  {meta['datasets']} datasets: {meta['kept']} accept, {meta['held']} hold back")
        else:
            print(f"REPORT  {meta['source']}: {meta['kept']} accept, {meta['held']} hold back")
        print(f"  wrote {os.path.normpath(args.out)}")
    return 0


def _run_safe_copy_cmd(args, log) -> int:
    from .report import safe_copy

    try:
        keys = safe_copy.write(args.audit_out_dir, args.out)
    except Exception as e:
        if os.environ.get("LAMPIC_DEBUG"):
            traceback.print_exc()
        _err(f"lampic safe-copy: {e}")
        return 2
    if not args.quiet:
        print(f"SAFE COPY  wrote {os.path.normpath(args.out)}")
        print("  In it: the verdict per episode, the kind of fault, frame numbers, measured numbers, totals and the "
              "time of the run.")
        print("  Not in it: pictures, plots, recordings, paths, file names, and what your dataset, robot, joints and "
              "cameras are called.")
        print("  Nothing was sent. It is plain text, so read it before you send it.")
        for name, key in keys.items():
            if key:
                print(f"\n  What the numbers stand for{'' if len(keys) == 1 else f' in {name}'} (in no file. The same "
                      f"command shows it again):")
                for number, real in key.items():
                    print(f"    {number} = {real if real.isprintable() else repr(real)}")
    return 0


EXTRA_FOR = {"cv2": "video", "av": "video", "h5py": "hdf5", "mcap": "mcap", "mcap_ros2": "mcap",
             "rich": "live", "numcodecs": "zarr"}


def _missing_extra(e: ModuleNotFoundError) -> str:
    mod = (e.name or "").split(".")[0]
    extra = EXTRA_FOR.get(mod)
    if extra is None:
        return f"lampic: missing Python package {mod!r}: pip install {mod}"
    why = {"video": "reading camera video", "hdf5": "reading HDF5 files", "mcap": "reading MCAP files",
           "live": "the live recording view", "zarr": "reading Zarr files"}[extra]
    tip = " (or add --no-video to skip the camera checks)" if extra == "video" else ""
    return f'lampic: {why} needs an optional part: pip install "lampic[{extra}]"{tip}'


START_HERE = f"""lampic {__version__}: check robot training data before you train on it.

Check your recordings (LeRobot, MCAP, HDF5, RLDS, Zarr or WebDataset; a folder or a Hugging Face id):
  lampic audit ./my_dataset                        which episodes to keep out of training, and why
  lampic export ./my_dataset --out clean           write only the good episodes
  lampic audit lerobot/svla_so100_stacking         no recordings at hand? Try it on a public dataset

Training OpenVLA? Inside your openvla (or openvla-oft) checkout:
  lampic setup-check lerobot/LIBERO_10-Cosmos3     is the gripper learned the right way round?

More: lampic audit --help, lampic setup-check --help"""


def main(argv: list[str] | None = None) -> int:
    from .update_check import Check

    for stream in (sys.stdout, sys.stderr):
        # a console or a pipe that lacks a letter (Windows, cp1252) shows \\u673a instead of ending the run: a
        # crash while printing would hide the verdict and change the exit code
        with contextlib.suppress(AttributeError, ValueError):
            stream.reconfigure(errors="backslashreplace")
    upd = Check(sys.argv[1:] if argv is None else argv)
    try:
        return _main(argv)
    except ModuleNotFoundError as e:
        if os.environ.get("LAMPIC_DEBUG"):
            traceback.print_exc()
        _err(_missing_extra(e))
        return 2
    finally:
        upd.finish()


def _main(argv: list[str] | None = None) -> int:
    import warnings

    from ._quiet import load_video_libs

    load_video_libs()
    # numpy's "Mean of empty slice" etc. on tiny runs (one episode): the checks already treat NaN as
    # "not enough data", the raw warning only reads like a crash
    warnings.filterwarnings("ignore", category=RuntimeWarning, module=r"numpy(\..*)?")
    p = argparse.ArgumentParser(prog="lampic", description="Pre-training data-quality gate for robot datasets.")
    p.add_argument("--version", action="version", version=f"lampic {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("audit", help="check one or more LeRobot, MCAP, or HDF5 datasets")
    _add_source_args(a, multi=True)
    a.add_argument("--out", default="lampic-report", help="output folder (quarantine.json, autopsy.html)")
    a.add_argument("--json", action="store_true",
                   help="print quarantine.json to stdout instead of the summary (files are still written)")
    a.add_argument("--detect", action="store_true",
                   help="where something moves while the arm is still, run an object detector (YOLOX-Tiny, COCO "
                        "classes: person, car, cup, ...; 20 MB, downloaded once) to name it; writes detections.json")
    a.add_argument("--fail-on", choices=["error", "warn"], default="error")

    ex = sub.add_parser("export", help="drop quarantined episodes and write a clean LeRobot v3.0 dataset")
    _add_source_args(ex)
    ex.add_argument("--out", required=True, help="output directory for the clean LeRobot v3.0 dataset")
    ex.add_argument("--quarantine", help="existing quarantine.json (if omitted, runs audit first)")
    ex.add_argument("--exclude-warn", action="store_true", help="also drop warned episodes")
    ex.add_argument("--chunk-size", type=_above_zero(int), default=1000, help="max files per chunk (default 1000)")
    ex.add_argument("--overwrite", action="store_true",
                    help="replace the output folder if it already has files (never allowed on the source)")

    w = sub.add_parser("watch", help="audit teleop episodes live as they are recorded")
    w.add_argument("folder", nargs="?", help="folder to watch for new LeRobot episodes or .mcap files")
    w.add_argument("--record", action="store_true", help="wrap lerobot-record and audit each episode on save")
    w.add_argument("--out", default="lampic-shift", help="output folder (shift_report.html, shift_report.json)")
    w.add_argument("--fail-on", choices=["error", "warn"], default="error")
    w.add_argument("--beep", action="store_true", help="ring terminal bell when an episode fails")
    w.add_argument("--no-prompt", action="store_true", help="auto-decide keep/discard without prompting")
    w.add_argument("--prompt-all", action="store_true", help="prompt keep/re-record/discard even on PASS episodes")
    w.add_argument("--no-video", action="store_true", help="skip video decoding during live audits")
    w.add_argument("--poll", type=_above_zero(float), default=0.4, help="folder poll interval in seconds (default 0.4)")
    w.add_argument("--max-episodes", type=_above_zero(int), help="stop after auditing N episodes")
    w.add_argument("--idle-timeout", type=_above_zero(float), help="stop after N seconds with no new episodes")
    w.add_argument("--state-topic", help="MCAP: joint state topic")
    w.add_argument("--action-topic", help="MCAP: command/leader topic")
    w.add_argument("--mcap-time", choices=["log", "header"], default="log",
                   help="MCAP: use log time or header.stamp as the sample time")
    w.add_argument("--target", type=_target, metavar="MODEL",
                   help="model you will train: openvla, libero, droid, openpi-aloha (also openpi-droid, "
                        "openpi-libero). Checks the gripper direction and range against that model's convention")
    w.add_argument("--gripper", action="append", default=None, metavar="NAME",
                   help="state joint name (or index) that is a gripper, if not named so")
    w.add_argument("--norm-stats", metavar="FILE", help="stats a model will normalise with: OpenPI norm_stats.json, LeRobot stats.json, a LeRobot normaliser .safetensors, or a checkpoint folder")
    w.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="override a threshold")
    w.add_argument("--quiet", action="store_true")

    sc = sub.add_parser("setup-check", help="will this recording train correctly with this exact training setup? "
                                            "Replays your training and eval code's gripper handling on the recording")
    sc.add_argument("source")
    sc.add_argument("--stack", choices=["openvla", "openpi", "lerobot", "groot"], default=None,
                    help="training stack (auto-detected from checkout if omitted)")
    sc.add_argument("--config", metavar="NAME",
                    help="OpenPI TrainConfig name (e.g. pi0_libero, pi0_aloha_sim)")
    sc.add_argument("--norm-stats", metavar="FILE",
                    help="OpenPI norm_stats.json to compare after replaying input transforms")
    sc.add_argument("--policy", help="LeRobot policy checkpoint (Hugging Face model id or local folder)")
    sc.add_argument("--rename-map", "--rename_map", dest="rename_map", metavar="JSON",
                    help="LeRobot observation rename map as JSON string or path to JSON file")
    sc.add_argument("--eval-prompt", metavar="TEXT",
                    help="LeRobot eval task prompt to check against training tasks")
    sc.add_argument("--train-dataset", metavar="ID",
                    help="LeRobot: what the policy was trained on, when its checkpoint doesn't say")
    sc.add_argument("--eval-dataset", metavar="ID",
                    help="LeRobot eval dataset (HF id or local folder) whose tasks to check against training tasks")
    sc.add_argument("--repo", help="your checkout of the training code (default: the one you are in)")
    sc.add_argument("--stock", choices=["openvla", "openvla-oft", "openvla-mini", "openpi", "isaac-groot"],
                    help="shallow-clone the pinned upstream commit into the cache and check against it (unmodified)")
    sc.add_argument("--key", help="the dataset key your training config uses, e.g. libero_10_no_noops "
                                  "(default: read from the dataset name)")
    sc.add_argument("--env", choices=["libero"], help="also check the eval script for this env (what the robot gets)")
    sc.add_argument("--episodes", help="e.g. 0-49,60")
    sc.add_argument("--max-episodes", type=_above_zero(int), help="episodes to read (default 20)")
    sc.add_argument("--gripper", action="append", default=None, metavar="NAME",
                    help="state joint name (or index) that is a gripper, if not named so")
    sc.add_argument("--closes-at", type=float, metavar="VALUE",
                    help="the gripper command value that closes it, when the grasps in the data can't show it "
                         "(e.g. big objects the fingers never close far on)")
    sc.add_argument("--revision", help="Hugging Face dataset revision")
    sc.add_argument("--cache-dir", help="where Hugging Face downloads go (default ~/.cache/lampic)")
    sc.add_argument("--strict", action="store_true", help="exit 1 on setup-check warnings")
    sc.add_argument("--no-video", action="store_true",
                    help="--stack lerobot: skip the camera check (it needs the [video] extra)")
    sc.add_argument("--json", action="store_true", help="print the result as JSON")
    sc.add_argument("--quiet", action="store_true")

    dr = sub.add_parser("diff-runs", help="compare two run configs side by side and write a self-contained HTML diff report")
    dr.add_argument("good", help="JSON file describing the working (good) run")
    dr.add_argument("bad", help="JSON file describing the failing (bad) run")
    dr.add_argument("--out", default="diff-report", help="output folder (report.html, diff.json)")
    dr.add_argument("--json", action="store_true", help="print diff.json to stdout instead of the summary")
    dr.add_argument("--quiet", action="store_true")

    rp = sub.add_parser("report", help="write a buyer-facing acceptance report HTML from an audit output folder")
    rp.add_argument("audit_out_dir", help="folder produced by `lampic audit` (single dataset or batch)")
    rp.add_argument("--out", default="report.html", help="output HTML file path (default: report.html)")
    rp.add_argument("--gpu-cost-per-hour", type=float, default=None, metavar="USD",
                    help="GPU cost per hour (used with --run-hours to estimate rerun cost)")
    rp.add_argument("--run-hours", type=float, default=None, metavar="HOURS",
                    help="training run duration in hours (used with --gpu-cost-per-hour to estimate rerun cost)")
    rp.add_argument("--quiet", action="store_true")

    sf = sub.add_parser("safe-copy", help="write the verdicts of an audit without pictures, paths or names, to send to "
                                          "someone who may not see the data")
    sf.add_argument("audit_out_dir", help="folder produced by `lampic audit` (single dataset or batch)")
    sf.add_argument("--out", default="safe-to-send.json", help="output file (default: safe-to-send.json)")
    sf.add_argument("--quiet", action="store_true")

    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if not raw_argv:
        print(START_HERE)
        return 0
    record_args: list[str] = []
    if raw_argv[:1] == ["watch"] and "--" in raw_argv:
        sep = raw_argv.index("--")
        record_args = raw_argv[sep + 1:]
        raw_argv = raw_argv[:sep]
    args = p.parse_args(raw_argv)
    args.record_args = record_args
    if args.cmd == "watch":
        return _run_watch(args)
    log = (lambda *x: None) if args.quiet else (lambda *x: (sys.stdout.flush(), print(*x, file=sys.stderr, flush=True)))
    if args.cmd == "audit":
        from .loaders.partial import audit_sources

        expanded = []
        args.discovery_errors = {}
        for src in args.sources:
            try:
                expanded.extend(audit_sources(src, args.revision))
            except Exception as exc:
                args.discovery_errors[src] = str(_plain_hf_error(exc, src))
                expanded.append(src)  # keep this error in the batch and continue with its peers
        args.sources = expanded
        if len(args.sources) == 1:
            args.source = args.sources[0]
            return _run_audit_cmd(args, log)
        return _run_batch_audit_cmd(args, log)
    if args.cmd == "diff-runs":
        return _run_diff_runs_cmd(args, log)
    if args.cmd == "report":
        return _run_report_cmd(args, log)
    if args.cmd == "safe-copy":
        return _run_safe_copy_cmd(args, log)
    if args.cmd == "setup-check":
        for k in ("state_topic", "action_topic", "fps"):
            setattr(args, k, None)
        args.mcap_time = "log"
        return _run_setup_check_cmd(args, log)
    return _run_export_cmd(args, log)


if __name__ == "__main__":
    raise SystemExit(main())
