"""lampic command line.

    lampic audit <path-or-hf-id> [--out DIR] [--fail-on error|warn] [--episodes 0-49,60]
                 [--max-episodes N] [--no-video] [--workers N] [--set name=value ...]

    lampic export <path-or-hf-id> --out DIR [--quarantine quarantine.json] [--exclude-warn]
                  [--episodes 0-49,60] [--max-episodes N] [--no-video] [--workers N]

    lampic watch <folder> [--out DIR] [--beep] [--no-prompt] [--no-video] [--target ...]
    lampic watch --record [--out DIR] [--beep] -- <lerobot-record args...>

    lampic setup-check <path-or-hf-id> --stack openvla --repo PATH --key DATASET_KEY [--env libero]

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


def _add_source_args(sp: argparse.ArgumentParser) -> None:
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
    path = resolve(args.source, cache_dir=args.cache_dir, revision=args.revision,
                   episodes=eps, max_episodes=args.max_episodes, video=not args.no_video,
                   hint=getattr(args, "key", None))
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
    log(f"loaded {len(ds.episodes)} episodes ({ds.fmt} {ds.version}, {ds.fps:g} fps) in {time.time() - t0:.1f} s")
    return ds, eps


def _check_args(args) -> dict:
    """Options for the headline checks, passed to run_audit()."""
    from .checks.norm import load_norm_stats

    return {"target": args.target, "grippers": args.gripper,
            "norm_stats": load_norm_stats(args.norm_stats) if args.norm_stats else None}


def _run_setup_check_cmd(args, log) -> int:
    """0 = this setup handles the recording, 1 = mismatch, 2 = could not tell."""
    from .setupcheck.check import check_openvla, open_openvla

    args.no_video = True
    args.full_video = False
    if args.max_episodes is None and not args.episodes:
        args.max_episodes = 20
    try:  # the checkout and the key first: no download for a typo
        open_openvla(args.repo, args.key, args.env)
    except KeyError as ex:
        print(f"lampic setup-check: {ex.args[0]}", file=sys.stderr)
        return 2
    except (FileNotFoundError, OSError, ValueError, SyntaxError) as ex:
        print(f"lampic setup-check: {ex}", file=sys.stderr)
        return 2
    try:
        ds, _ = _load_source(args, log)
        r = check_openvla(ds, args.repo, args.key, env=args.env, explicit_gripper=args.gripper,
                          closes_at=args.closes_at)
    except (FileNotFoundError, OSError, ValueError) as ex:
        print(f"lampic setup-check: {ex}", file=sys.stderr)
        return 2
    if r.status == "unknown" and not (r.lines and r.lines[-1].startswith("verdict")):
        r.lines.append("verdict    CANNOT TELL: see the line above")
    if args.json:
        print(json.dumps({"status": r.status, "lines": r.lines, "fixes": r.fixes, "data": r.data}, indent=2,
                         default=float))
    else:
        print("\n".join(r.lines))
        if r.fixes:
            print("\nfix:")
            for f in r.fixes:
                print(f"  {f}")
    return {"ok": 0, "mismatch": 1}.get(r.status, 2)


def _run_audit_cmd(args, log) -> int:
    from .config import Thresholds, apply_overrides

    def fail(msg: str) -> int:
        print(f"lampic: {msg}", file=sys.stderr)
        if getattr(args, "json", False):  # a CI script always gets JSON back
            from . import __version__

            print(json.dumps({"tool": "lampic", "tool_version": __version__, "source": args.source,
                              "error": msg, "summary": {"passed": False}}))
        return 2

    try:
        th = apply_overrides(Thresholds(), args.set)
        ds, eps = _load_source(args, log)
    except Exception as e:
        if os.environ.get("LAMPIC_DEBUG"):
            traceback.print_exc()
        return fail(f"cannot read {args.source}: {e}")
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
    except Exception as e:
        traceback.print_exc(file=sys.stderr)
        return fail(f"audit crashed: {type(e).__name__}: {e}")


def _audit_and_report(args, log, ds, eps, th) -> int:
    from .engine import run_audit
    from .report import html_report, quarantine

    def progress(done, total):
        if not args.quiet and (done == total or done % 20 == 0):
            print(f"\r  video {done}/{total}", end="" if done < total else "\n", file=sys.stderr, flush=True)

    res = run_audit(ds, th, workers=args.workers, video=not args.no_video,
                    all_loaded=(eps is None and args.max_episodes is None), progress=progress,
                    video_episodes=None if args.full_video else args.video_episodes,
                    **_check_args(args))
    os.makedirs(args.out, exist_ok=True)
    dpath = None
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
    doc = quarantine.write(res, qpath, args.source, args.fail_on)
    html_report.write(res, doc, hpath)

    s = doc["summary"]
    if getattr(args, "json", False):
        print(json.dumps(doc, default=str))
    elif not args.quiet:
        print(f"\n{'PASS' if s['passed'] else 'FAIL'}  {s['episodes_checked']} episodes · "
              f"{s['quarantined']} quarantined ({s['quarantined_pct']}%) · {s['warned']} warned · {s['seconds']} s")
        for key, c in s["checks"].items():
            if c["ran"] and (c["episodes_error"] or c["episodes_warn"] or c["dataset_findings"]):
                print(
                    f"  {c['label']:<34} error eps {c['episodes_error']:>4}   "
                    f"warn eps {c['episodes_warn']:>4}   dataset {c['dataset_findings']}"
                )
        if doc["quarantine_episodes"]:
            ids = doc["quarantine_episodes"]
            print(f"  quarantine: {ids[:30]}{' ...' if len(ids) > 30 else ''}")
        print(f"  wrote {qpath}\n  wrote {hpath}" + (f"\n  wrote {dpath}" if dpath else ""))
    return 0 if s["passed"] else 1


def _run_export_cmd(args, log) -> int:
    from .config import Thresholds, apply_overrides
    from .engine import run_audit
    from .export import export_lerobot_v3
    from .report import quarantine

    try:
        th = apply_overrides(Thresholds(), args.set)
        ds, eps = _load_source(args, log)
    except Exception as e:
        print(f"lampic: cannot read {args.source}: {e}", file=sys.stderr)
        return 2
    if not ds.episodes:
        print(f"lampic: no episodes loaded from {args.source}: nothing to export", file=sys.stderr)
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


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="lampic", description="Pre-training data-quality gate for robot datasets.")
    p.add_argument("--version", action="version", version=f"lampic {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("audit", help="check a LeRobot, MCAP, or HDF5 dataset")
    _add_source_args(a)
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
    sc.add_argument("--stack", choices=["openvla"], default="openvla", help="training stack (only openvla for now)")
    sc.add_argument("--repo", required=True, help="your checkout of the training code (e.g. a clone of openvla)")
    sc.add_argument("--key", required=True, help="the dataset key your training config uses, e.g. libero_10_no_noops")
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
    sc.add_argument("--json", action="store_true", help="print the result as JSON")
    sc.add_argument("--quiet", action="store_true")

    raw_argv = list(sys.argv[1:] if argv is None else argv)
    record_args: list[str] = []
    if raw_argv[:1] == ["watch"] and "--" in raw_argv:
        sep = raw_argv.index("--")
        record_args = raw_argv[sep + 1:]
        raw_argv = raw_argv[:sep]
    args = p.parse_args(raw_argv)
    args.record_args = record_args
    if args.cmd == "watch":
        return _run_watch(args)
    log = (lambda *x: None) if args.quiet else (lambda *x: print(*x, file=sys.stderr, flush=True))
    if args.cmd == "audit":
        return _run_audit_cmd(args, log)
    if args.cmd == "setup-check":
        for k in ("state_topic", "action_topic", "fps"):
            setattr(args, k, None)
        args.mcap_time = "log"
        return _run_setup_check_cmd(args, log)
    return _run_export_cmd(args, log)


if __name__ == "__main__":
    raise SystemExit(main())
