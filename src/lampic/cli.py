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

Exit codes: 0 = gate passed / export succeeded, 1 = gate failed (quarantined episodes or
dataset errors), 2 = could not read or write the input.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

from . import __version__


def _target(name: str) -> str:
    from .checks.gripper import resolve_target

    try:
        return resolve_target(name)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def _parse_episodes(s: str | None):
    if not s:
        return None
    out = []
    for part in s.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


VIDEO_SAMPLE = 10


def _add_source_args(sp: argparse.ArgumentParser, multi: bool = False) -> None:
    if multi:
        sp.add_argument("sources", nargs="+", metavar="source")
    else:
        sp.add_argument("source")
    sp.add_argument("--episodes", help="e.g. 0-49,60")
    sp.add_argument("--max-episodes", type=int)
    sp.add_argument("--no-video", action="store_true", help="skip video decoding (checks 6 and 7)")
    sp.add_argument("--full-video", action="store_true",
                    help="decode video for every episode (default for audit: an evenly spread sample, see --video-episodes)")
    sp.add_argument("--video-episodes", type=int, default=VIDEO_SAMPLE, metavar="N",
                    help=f"audit: decode video for N evenly spread episodes (default {VIDEO_SAMPLE})")
    sp.add_argument("--workers", type=int, help="video decode processes (default: CPU count, max 8)")
    sp.add_argument("--revision", help="Hugging Face dataset revision")
    sp.add_argument("--cache-dir", help="where Hugging Face downloads go (default ~/.cache/lampic)")
    sp.add_argument("--state-topic", help="MCAP: joint state topic")
    sp.add_argument("--action-topic", help="MCAP: command/leader topic")
    sp.add_argument("--mcap-time", choices=["log", "header"], default="log",
                    help="MCAP: use log time or header.stamp as the sample time")
    sp.add_argument("--fps", type=float, help="HDF5: override sampling rate (Hz) when not stored in file")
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
    secs = time.time() - t0
    log(f"loaded {len(ds.episodes)} episodes ({ds.fmt} {ds.version}, {ds.fps:g} fps) in {secs:.1f} s")
    if secs > 20 and _is_hub_id(args.source) and not _hf_token():
        log("tip: Hugging Face slows down anonymous downloads; `hf auth login` (free account) makes them faster")
    return ds, eps


def _plain_hf_error(e: Exception, source: str) -> Exception:
    """Hugging Face errors in plain words (an unknown id comes back as 'Invalid username or password')."""
    try:
        from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError
    except Exception:
        return e
    if isinstance(e, GatedRepoError):
        return FileNotFoundError(f"{source} is gated on Hugging Face: accept its terms on the dataset page, "
                                 f"then run `hf auth login` and try again")
    if isinstance(e, RepositoryNotFoundError):
        return FileNotFoundError(f"no Hugging Face dataset named {source} (check the spelling; if it is private, "
                                 f"run `hf auth login` first)")
    code = getattr(getattr(e, "response", None), "status_code", None)
    if isinstance(e, HfHubHTTPError) and code == 429 or "429" in str(e)[:200]:
        return FileNotFoundError("Hugging Face is limiting downloads from this network. Sign in for a higher "
                                 "limit (free): run `hf auth login`, then try again")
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



def _check_args(args) -> dict:
    """Options for the headline checks, passed to run_audit()."""
    from .checks.norm import load_norm_stats

    return {"target": args.target, "grippers": args.gripper,
            "norm_stats": load_norm_stats(args.norm_stats) if args.norm_stats else None}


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
    if r.status == "unknown" and not (r.lines and r.lines[-1].startswith("verdict")):
        r.lines.append("verdict    CANNOT TELL: lampic stopped before it could judge (please report this)")
    if args.json:
        r.data["detected"] = detected
        print(json.dumps({"status": r.status, "lines": r.lines, "fixes": r.fixes,
                          "warnings": r.warnings, "data": r.data}, indent=2, default=float))
    else:  # the answer first, then warnings / what to change, then how lampic got there
        verdict = next((ln for ln in reversed(r.lines) if ln.startswith("verdict")), None)
        if verdict:
            print("\n" + verdict[len("verdict"):].strip())
        if r.status == "ok":
            d = r.data or {}
            if "taught_close" in d and "taught_open" in d:
                from .setupcheck.check import _fmt

                print(f"  taught     close={_fmt(d['taught_close'])}, open={_fmt(d['taught_open'])}")
            if isinstance(d.get("frame_agreement"), dict) and d["frame_agreement"] and "robot_close" in d and "robot_open" in d:
                from .setupcheck.check import _fmt

                pcts = ", ".join(
                    f"{100 * a:.0f}%" + (f" ({n})" if n != "model" else "")
                    for n, a in d["frame_agreement"].items()
                )
                print(
                    f"  robot      gets demonstrator's open/close on {pcts} of frames "
                    f"(close={_fmt(d['robot_close'])}, open={_fmt(d['robot_open'])})"
                )
            elif "deploy_close" in d and "deploy_open" in d:
                from .setupcheck.check import _fmt

                print(f"  robot      close={_fmt(d['deploy_close'])}, open={_fmt(d['deploy_open'])}")
            if "taught_close" in d and "taught_open" in d:
                from .setupcheck.check import _fmt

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
    from .setupcheck.check import check_openvla, open_openvla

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

    if args.stack is None:
        if getattr(args, "policy", None):
            args.stack = "lerobot"
        else:
            from .setupcheck.detect import find_repo
            from .setupcheck.groot import find_groot_repo
            from .setupcheck.openpi import find_openpi_repo

            probe = args.repo or os.getcwd()
            if find_repo(probe):
                args.stack = "openvla"
            elif find_openpi_repo(probe):
                args.stack = "openpi"
            elif find_groot_repo(probe):
                args.stack = "groot"
            else:
                args.stack = "openvla"

    if args.stack == "openpi":
        from .setupcheck.openpi import OpenPI, check_openpi, find_openpi_repo

        args.no_video = True
        args.full_video = False
        if args.max_episodes is None and not args.episodes:
            args.max_episodes = 20
        detected: list[str] = []
        try:
            repo = args.repo or find_openpi_repo(os.getcwd())
            if repo is None:
                raise FileNotFoundError(
                    "run this inside your OpenPI checkout (the folder with src/openpi/training/config.py), "
                    "or pass --repo PATH"
                )
            if args.repo is None:
                detected.append(f"detected   training code: {repo} (OpenPI)")
            opi = OpenPI(repo)
            cfg_name = args.config
            if not cfg_name:
                cfg_name, choices = opi.match_config(args.source)
                if cfg_name is None:
                    hint = f": one of {', '.join(choices[:8])}" if choices else ""
                    raise ValueError(f"can't tell which OpenPI config {args.source} uses; pass --config{hint}")
                detected.append(f"detected   OpenPI config: {cfg_name}")
            opi.resolve_pipeline(cfg_name)
            _check_hf_exists(args.source, args.revision)
        except Exception as ex:
            msg = ex.args[0] if isinstance(ex, KeyError) and ex.args else str(ex)
            _err(f"lampic setup-check: {msg}")
            return 2
        if detected and not args.json:
            print("\n".join(detected), flush=True)
        try:
            ds, _ = _load_source(args, log)
            r = check_openpi(
                ds,
                repo,
                cfg_name,
                explicit_gripper=args.gripper,
                closes_at=args.closes_at,
                norm_stats_path=getattr(args, "norm_stats", None),
                ask=_ask_closes if _interactive(args) else None,
            )
        except (FileNotFoundError, OSError, ValueError) as ex:
            _err(f"lampic setup-check: {ex}")
            return 2
        return _emit_setup_result(r, args, detected)

    if args.stack == "groot":
        from .setupcheck.groot import GR00T, check_groot, find_groot_repo

        args.no_video = True
        args.full_video = False
        if args.max_episodes is None and not args.episodes:
            args.max_episodes = 20
        detected = []
        try:
            repo = args.repo or find_groot_repo(os.getcwd())
            if repo is None:
                raise FileNotFoundError(
                    "run this inside your Isaac-GR00T checkout (the folder with gr00t/), or pass --repo PATH"
                )
            if args.repo is None:
                detected.append(f"detected   training code: {repo} (GR00T)")
            GR00T(repo)
            _check_hf_exists(args.source, args.revision)
        except (FileNotFoundError, OSError, ValueError) as ex:
            _err(f"lampic setup-check: {ex}")
            return 2
        if detected and not args.json:
            print("\n".join(detected), flush=True)
        try:
            ds, _ = _load_source(args, log)
            r = check_groot(
                ds,
                repo,
                explicit_gripper=args.gripper,
                closes_at=args.closes_at,
                ask=_ask_closes if _interactive(args) else None,
            )
        except (FileNotFoundError, OSError, ValueError) as ex:
            _err(f"lampic setup-check: {ex}")
            return 2
        return _emit_setup_result(r, args, detected)

    if args.stack == "lerobot":
        from .setupcheck.lerobot import check_lerobot, parse_rename_map

        if not args.policy:
            _err("lampic setup-check: --policy is required with --stack lerobot")
            return 2
        if args.eval_prompt is not None and args.eval_dataset is not None:
            _err("lampic setup-check: pass either --eval-prompt or --eval-dataset, not both")
            return 2
        try:
            rmap = parse_rename_map(args.rename_map)
            r = check_lerobot(
                args.source,
                args.policy,
                rename_map=rmap,
                eval_prompt=args.eval_prompt,
                eval_dataset=args.eval_dataset,
                revision=args.revision,
                n_episodes=args.max_episodes or 6,
                skip_video=bool(args.no_video) or not _have_video(),
            )
        except ModuleNotFoundError:
            raise
        except (FileNotFoundError, OSError, ValueError, KeyError) as ex:
            _err(f"lampic setup-check: {ex}")
            return 2
        return _emit_setup_result(r, args, [])

    args.no_video = True
    args.full_video = False
    if args.max_episodes is None and not args.episodes:
        args.max_episodes = 20
    detected: list[str] = []
    try:  # the checkout and the key first: no download for a typo
        args.repo, args.key, args.env = _detect_setup(args, detected)
        open_openvla(args.repo, args.key, args.env)
        _check_hf_exists(args.source, args.revision)
    except KeyError as ex:
        _err(f"lampic setup-check: {ex.args[0]}")
        return 2
    except (FileNotFoundError, OSError, ValueError, SyntaxError) as ex:
        _err(f"lampic setup-check: {ex}")
        return 2
    if detected and not args.json:
        print("\n".join(detected), flush=True)
    try:
        ds, _ = _load_source(args, log)
        r = check_openvla(ds, args.repo, args.key, env=args.env, explicit_gripper=args.gripper,
                          closes_at=args.closes_at, ask=_ask_closes if _interactive(args) else None)
    except (FileNotFoundError, OSError, ValueError) as ex:
        _err(f"lampic setup-check: {ex}")
        return 2
    return _emit_setup_result(r, args, detected)


def _have_video() -> bool:
    import importlib.util

    return all(importlib.util.find_spec(m) is not None for m in ("cv2", "av"))


def _run_audit_cmd(args, log) -> int:
    from .config import Thresholds, apply_overrides

    def fail(msg: str) -> int:
        _err(f"lampic: {msg}")
        if getattr(args, "json", False):  # a CI script always gets JSON back
            from . import __version__

            print(json.dumps({"tool": "lampic", "tool_version": __version__, "source": args.source,
                              "error": msg, "summary": {"passed": False}}))
        return 2

    if args.source in getattr(args, "discovery_errors", {}):
        return fail(args.discovery_errors[args.source])
    if not args.no_video and not _have_video():
        # plain `pip install lampic`: run every non-camera check rather than stopping, and say so
        # again in the report, the JSON and at the end of the summary (video.not_checked)
        args.no_video = True
        args.video_missing_extra = True
        print('lampic: WARNING camera checks will not run (they need: pip install "lampic[video]")',
              file=sys.stderr)
    try:
        th = apply_overrides(Thresholds(), args.set)
        ds, eps = _load_source(args, log)
    except ModuleNotFoundError:
        raise
    except Exception as e:
        if os.environ.get("LAMPIC_DEBUG"):
            traceback.print_exc()
        return fail(str(e) if isinstance(e, FileNotFoundError) else f"cannot read {args.source}: {e}")
    if not ds.episodes and not any(f.severity == "error" for f in ds.load_findings):
        asked = (f" (asked for episodes {args.episodes})" if args.episodes else
                 f" (asked for {args.max_episodes})" if args.max_episodes is not None else "")
        return fail(f"no episodes loaded from {args.source}{asked}: nothing was checked")
    if not ds.episodes:
        errs = [f.message for f in ds.load_findings if f.severity == "error"]
        more = f" (and {len(errs) - 1} more like it)" if len(errs) > 1 else ""
        return fail(f"none of the episodes in {args.source} could be read, so nothing was checked. "
                    f"First problem: {errs[0]}{more}")
    try:
        return _audit_and_report(args, log, ds, eps, th)
    except ModuleNotFoundError:
        raise
    except Exception as e:
        traceback.print_exc(file=sys.stderr)
        return fail(f"audit crashed: {type(e).__name__}: {e}")


def _audit_and_report(args, log, ds, eps, th) -> int:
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
                    **_check_args(args))
    os.makedirs(args.out, exist_ok=True)
    dpath = None
    det_doc = None
    if getattr(args, "detect", False):
        if args.no_video:
            print("lampic: --detect needs video; ignored with --no-video", file=sys.stderr)
        else:
            from .vision import name_what_moved

            try:
                det_doc = name_what_moved(res)
                dpath = os.path.join(args.out, "detections.json")
                with open(dpath, "w") as f:
                    json.dump(det_doc, f)
            except Exception as e:  # model download or decode failure must not lose the audit
                print(f"lampic: --detect failed: {type(e).__name__}: {e}", file=sys.stderr)
    qpath = os.path.join(args.out, "quarantine.json")
    hpath = os.path.join(args.out, "autopsy.html")
    doc = quarantine.write(res, qpath, args.source, args.fail_on, getattr(args, "target", None))
    html_report.write(res, doc, hpath, detections=det_doc)

    s = doc["summary"]
    if getattr(args, "json", False):
        print(json.dumps(doc, default=str))
    elif not args.quiet:
        print(_summary_text(doc, hpath, qpath, dpath))
    return 0 if s["passed"] else 1


def _run_batch_audit_cmd(args, log) -> int:
    import argparse as _ap

    from .report import batch as batch_report

    os.makedirs(args.out, exist_ok=True)
    used_slugs: set[str] = set()
    rows: list[dict] = []
    for src in args.sources:
        slug = batch_report.slug_for_source(src, used_slugs)
        sub_out = os.path.join(args.out, slug)
        sub_args = _ap.Namespace(**vars(args))
        sub_args.source = src
        sub_args.out = sub_out
        sub_args.json = False
        sub_args.quiet = True
        rc = _run_audit_cmd(sub_args, lambda *x: None)
        qpath = os.path.join(sub_out, "quarantine.json")
        if rc in (0, 1) and os.path.isfile(qpath):
            with open(qpath, encoding="utf-8") as f:
                qdoc = json.load(f)
            s = qdoc["summary"]
            checked = int(s.get("episodes_checked") or 0)
            held = int(s.get("quarantined") or 0)
            if args.fail_on == "warn":
                held = len(set(qdoc.get("quarantine_episodes") or []) | set(qdoc.get("warn_episodes") or []))
            kept = max(0, checked - held)
            not_checked_checks = [
                c["label"] for c in (s.get("checks") or {}).values()
                if isinstance(c, dict) and not c.get("ran", True)
            ]
            rows.append({
                "source": src,
                "slug": slug,
                "exit_code": rc,
                "verdict": "PASS" if rc == 0 else "FAIL",
                "episodes_checked": checked,
                "kept": kept,
                "held": held,
                "warned": int(s.get("warned") or 0),
                "not_checked_episodes": 0,
                "not_checked_checks": not_checked_checks,
                "report": f"{slug}/autopsy.html",
                "quarantine": f"{slug}/quarantine.json",
            })
        else:
            rows.append({
                "source": src,
                "slug": slug,
                "exit_code": rc if rc >= 2 else 2,
                "verdict": "ERROR",
                "episodes_checked": 0,
                "kept": 0,
                "held": 0,
                "warned": 0,
                "not_checked_episodes": 0,
                "not_checked_checks": ["all (could not read)"],
                "report": None,
                "quarantine": None,
            })

    summary = batch_report.write(rows, args.out)
    worst_rc = int(summary["exit_code"])
    if getattr(args, "json", False):
        print(json.dumps(summary, indent=2))
    elif not args.quiet:
        t = summary["totals"]
        print(f"\nBATCH  {t['datasets']} datasets: {t['passed']} passed, {t['failed']} failed, {t['errors']} error(s) | {t['kept']} kept, {t['held']} held")
        for r in rows:
            nc = ", ".join(r["not_checked_checks"]) if r["not_checked_checks"] else "0"
            print(f"  {r['verdict']:<5} {r['source']}  (kept={r['kept']}, held={r['held']}, not checked={nc})")
        print(f"\nBatch summary: {os.path.join(args.out, 'summary.html')}")
        print(f"Batch JSON:    {os.path.join(args.out, 'summary.json')}")
    return worst_rc


_SHOW_EPISODES = 15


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
        verdict = "FAIL: see the dataset problems below"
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
    from .config import Thresholds, apply_overrides
    from .engine import run_audit
    from .export import export_lerobot_v3
    from .report import quarantine

    if not args.no_video and not _have_video():
        # plain `pip install lampic`: run every non-camera check rather than stopping, and say so
        # again in the report, the JSON and at the end of the summary (video.not_checked)
        args.no_video = True
        args.video_missing_extra = True
        print('lampic: WARNING camera checks will not run (they need: pip install "lampic[video]")',
              file=sys.stderr)
    try:
        th = apply_overrides(Thresholds(), args.set)
        ds, eps = _load_source(args, log)
    except ModuleNotFoundError:
        raise
    except Exception as e:
        print(f"lampic: cannot read {args.source}: {e}", file=sys.stderr)
        return 2
    if not ds.episodes:
        print(f"lampic: no episodes loaded from {args.source}: nothing to export", file=sys.stderr)
        return 2
    if ds.fmt == "webdataset":
        print("lampic: export writes robot episodes as LeRobot v3.0, and these recordings have no joint data to "
              "write. Run `lampic audit` instead and filter on clean_episodes in quarantine.json", file=sys.stderr)
        return 2
    from .engine import _camera_names

    if getattr(args, "video_missing_extra", False) and _camera_names(ds):
        # without the decoder the copy would leave out every camera and its camera checks: stop
        print('lampic: this dataset has video, and exporting it needs the video decoder: '
              'pip install "lampic[video]" (or pass --no-video to export the joints only)', file=sys.stderr)
        return 2
    try:
        from .export import _check_out_dir
        _check_out_dir(args.out, [ds.root, args.source], args.overwrite, clear=False)
    except ValueError as e:
        print(f"lampic: {e}", file=sys.stderr)
        return 2

    try:
        if args.quarantine:
            keep, _ = quarantine.load_clean_episodes(args.quarantine, exclude_warn=args.exclude_warn)
            with open(args.quarantine) as f:
                qd = json.load(f)
            if any(d.get("code") == "video.sampled" for d in qd.get("dataset_findings", [])):
                print("lampic: warning: that audit decoded video for a sample of episodes only, so camera "
                      "problems in the rest were not checked. For a clean export, audit with --full-video "
                      "first (or run export without --quarantine).", file=sys.stderr)
        else:
            def progress(done, total):
                if not args.quiet and (done == total or done % 20 == 0):
                    print(f"\r  video {done}/{total}", end="" if done < total else "\n", file=sys.stderr, flush=True)

            res = run_audit(ds, th, workers=args.workers, video=not args.no_video,
                            all_loaded=(eps is None and args.max_episodes is None), progress=progress,
                    **_check_args(args))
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
        for fx in summary.get("video_length_fixes", [])[:10]:
            how = "padded with its last picture" if fx["frames"] < fx["rows"] else "trimmed"
            print(f"  episode {fx['episode']} {fx['camera']}: {fx['frames']} pictures for {fx['rows']} rows, {how}")
        print(f"  wrote {summary['out_dir']}")
    return 0


def _run_watch(args: argparse.Namespace) -> int:
    from .checks.norm import load_norm_stats
    from .config import Thresholds, apply_overrides
    from .live import LiveSupervisor, OperatorUI, run_lerobot_record_wrapped, watch_folder, write_shift_report

    try:
        th = apply_overrides(Thresholds(), args.set)
    except Exception as e:
        print(f"lampic watch: invalid threshold override: {e}", file=sys.stderr)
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
        target=args.target,
        grippers=args.gripper,
        norm_stats=load_norm_stats(args.norm_stats) if args.norm_stats else None,
        fail_on=args.fail_on,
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
                print(f"  discarded episodes are still in the dataset; to delete them:\n    {stats['delete_discarded_command']}")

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
    from .diff_runs import diff_runs

    _quiet_hf()
    try:
        doc, rc = diff_runs(args.good, args.bad, args.out)
    except Exception as e:
        if os.environ.get("LAMPIC_DEBUG"):
            traceback.print_exc()
        _err(f"lampic diff-runs: {e}")
        return 2
    if args.json:
        print(json.dumps(doc, indent=2))
        return rc
    n = int(doc["differences_count"])
    headline = "1 setting differs" if n == 1 else f"{n} settings differ"
    skipped = [row["setting"] for row in doc["rows"] if row["status"] in ("not available", "not compared")]
    if skipped:
        headline += f" (not compared: {', '.join(skipped)})"
    print(f"{headline}: {doc['good_name']} vs {doc['bad_name']}")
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

Training OpenVLA? Inside your openvla (or openvla-oft) checkout:
  lampic setup-check lerobot/LIBERO_10-Cosmos3     is the gripper learned the right way round?

Check every episode of a dataset (LeRobot, MCAP, HDF5, RLDS, Zarr, WebDataset video; local folder or Hugging Face id):
  lampic audit lerobot/svla_so100_stacking         which episodes to keep out of training, and why
  lampic export ./my_dataset --out clean           write only the clean episodes

More: lampic audit --help, lampic setup-check --help"""


def main(argv: list[str] | None = None) -> int:
    from .update_check import Check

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
    ex.add_argument("--chunk-size", type=int, default=1000, help="max files per chunk (default 1000)")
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
    w.add_argument("--poll", type=float, default=0.4, help="folder poll interval in seconds (default 0.4)")
    w.add_argument("--max-episodes", type=int, help="stop after auditing N episodes")
    w.add_argument("--idle-timeout", type=float, help="stop after N seconds with no new episodes")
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
    sc.add_argument("--eval-dataset", metavar="ID",
                    help="LeRobot eval dataset (HF id or local folder) whose tasks to check against training tasks")
    sc.add_argument("--repo", help="your checkout of the training code (default: the one you are in)")
    sc.add_argument("--stock", choices=["openvla", "openvla-oft", "openvla-mini", "openpi", "isaac-groot"],
                    help="shallow-clone the pinned upstream commit into the cache and check against it (unmodified)")
    sc.add_argument("--key", help="the dataset key your training config uses, e.g. libero_10_no_noops "
                                  "(default: read from the dataset name)")
    sc.add_argument("--env", choices=["libero"], help="also check the eval script for this env (what the robot gets)")
    sc.add_argument("--episodes", help="e.g. 0-49,60")
    sc.add_argument("--max-episodes", type=int, help="episodes to read (default 20)")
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
    if args.cmd == "setup-check":
        for k in ("state_topic", "action_topic", "fps"):
            setattr(args, k, None)
        args.mcap_time = "log"
        return _run_setup_check_cmd(args, log)
    return _run_export_cmd(args, log)


if __name__ == "__main__":
    raise SystemExit(main())
