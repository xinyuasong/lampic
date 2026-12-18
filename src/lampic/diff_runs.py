"""Compare two training/eval runs side by side ("What changed between these two runs?").

Produces a self-contained HTML report (report.html) and structured JSON (diff.json)
with no server, no network requests in the HTML, and no torch import.
"""
from __future__ import annotations

import base64
import hashlib
import html as html_lib
import json
import os
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np

from .setupcheck.lerobot import (
    _load_info_json,
    _norm_task,
    _read_model_json,
    _short_slot,
    closest_task,
    load_tasks,
    open_lerobot_policy,
)

FOOTER_TEXT = (
    "A difference is a lead, not a cause. "
    "Rerun the bad setup with one setting changed back to confirm."
)

BANNED_WORDS = (
    "root cause",
    "because of",
    "why it failed",
    "responsible",
    "explains",
    "caused",
    "cause",
)

_STAT_KEYS = ("mean", "std", "min", "max", "q01", "q10", "q50", "q90", "q99")
_META_PREFIXES = ("index", "episode_index", "frame_index", "task_index", "timestamp")


def _resolve_path(val: str | None, base_dir: Path) -> str | None:
    if not val:
        return val
    if os.path.exists(val):
        return val
    cand = base_dir / val
    if cand.exists():
        return str(cand)
    return val


def load_run_file(path: str) -> tuple[dict[str, Any], Path]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"run file not found: {path}")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as ex:
        raise ValueError(f"invalid JSON in {path}: {ex}") from None
    if not isinstance(data, dict):
        raise TypeError(f"run file {path} must contain a JSON object")
    stack = data.get("stack")
    if stack not in ("lerobot", "openvla"):
        raise ValueError(f"run file {path}: 'stack' must be 'lerobot' or 'openvla' (got {stack!r})")
    return data, p.resolve().parent


def _read_safetensors_np(path: Path) -> dict[str, np.ndarray]:
    """Read tensors from a .safetensors file into numpy float64 arrays without torch."""
    dtype_map = {
        "F32": np.float32,
        "F64": np.float64,
        "F16": np.float16,
        "I64": np.int64,
        "I32": np.int32,
        "I16": np.int16,
        "U8": np.uint8,
    }
    out: dict[str, np.ndarray] = {}
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        data_start = 8 + header_len
        for name, info in header.items():
            if name == "__metadata__" or not isinstance(info, dict):
                continue
            dt_str = info.get("dtype", "")
            start, end = info["data_offsets"]
            f.seek(data_start + start)
            raw = f.read(end - start)
            if dt_str == "BF16":
                u16 = np.frombuffer(raw, dtype=np.uint16)
                u32 = u16.astype(np.uint32) << 16
                arr = u32.view(np.float32).astype(np.float64)
            elif dt_str in dtype_map:
                arr = np.frombuffer(raw, dtype=dtype_map[dt_str]).astype(np.float64)
            else:
                continue
            out[name] = arr.reshape(info["shape"])
    return out


def _read_model_file(policy: str, filename: str, revision: str | None = None) -> Path | None:
    if os.path.exists(policy):
        p = Path(policy) / filename
        return p if p.is_file() else None
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError, HfHubHTTPError, RepositoryNotFoundError

    try:
        return Path(hf_hub_download(repo_id=policy, filename=filename, repo_type="model", revision=revision))
    except (EntryNotFoundError, RepositoryNotFoundError, HfHubHTTPError):
        return None


def _extract_norm_stats(policy: str, revision: str | None = None) -> tuple[dict[str, dict[str, np.ndarray]], str]:
    """Read normalization stats from policy preprocessor/postprocessor safetensors without torch."""
    # Discover normalizer safetensors files listed in policy_preprocessor.json or local/HF repo
    st_files: list[str] = []
    pre = _read_model_json(policy, "policy_preprocessor.json", revision=revision, required=False)
    if isinstance(pre, dict):
        for step in pre.get("steps") or []:
            sf = (step or {}).get("state_file")
            if isinstance(sf, str) and sf.endswith(".safetensors") and "normalizer" in sf:
                st_files.append(sf)
    if not st_files:
        if os.path.isdir(policy):
            st_files = sorted(
                f for f in os.listdir(policy)
                if f.endswith(".safetensors") and "normalizer" in f
            )
        else:
            try:
                from huggingface_hub import HfApi

                files = HfApi().list_repo_files(policy, repo_type="model", revision=revision)
                st_files = sorted(f for f in files if f.endswith(".safetensors") and "normalizer" in f)
            except (OSError, ValueError, RuntimeError):
                st_files = []

    tensors: dict[str, np.ndarray] = {}
    used_files: list[str] = []
    for fn in st_files:
        p = _read_model_file(policy, fn, revision=revision)
        if p is not None:
            tensors.update(_read_safetensors_np(p))
            used_files.append(fn)

    per_feat: dict[str, dict[str, np.ndarray]] = {}
    for k, arr in sorted(tensors.items()):
        if "." not in k:
            continue
        feat, stat = k.rsplit(".", 1)
        if stat not in _STAT_KEYS or feat in _META_PREFIXES:
            continue
        per_feat.setdefault(feat, {})[stat] = arr
    src = ", ".join(used_files) if used_files else "not available (no normalizer safetensors found)"
    return per_feat, src


def _hash_feature_stats(stats: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for stat in sorted(stats):
        h.update(stat.encode("utf-8"))
        arr = np.round(stats[stat].astype(np.float64), 6)
        h.update(arr.tobytes())
    return h.hexdigest()[:12]


def _summarize_processors(policy: str, revision: str | None = None) -> tuple[list[dict[str, Any]], str]:
    steps_out: list[dict[str, Any]] = []
    sources: list[str] = []
    for label, fn in (("pre", "policy_preprocessor.json"), ("post", "policy_postprocessor.json")):
        doc = _read_model_json(policy, fn, revision=revision, required=False)
        if not isinstance(doc, dict):
            continue
        sources.append(fn)
        for st in doc.get("steps") or []:
            if not isinstance(st, dict):
                continue
            rname = str(st.get("registry_name") or st.get("name") or "step")
            cfg = dict(st.get("config") or {})
            # Camera rename_map is compared in its own setting; avoid double-counting it here
            if rname == "rename_observations_processor":
                cfg.pop("rename_map", None)
            steps_out.append({"stage": label, "name": rname, "config": cfg})
    src = ", ".join(sources) if sources else "not available (no processor JSON)"
    return steps_out, src


def _format_processors(steps: list[dict[str, Any]]) -> str:
    if not steps:
        return "none"
    parts = []
    for st in steps:
        cfg_items = [
            f"{k}={json.dumps(v, sort_keys=True)}"
            for k, v in sorted((st.get("config") or {}).items())
            if v not in (None, {}, [])
        ]
        cfg_str = f"({', '.join(cfg_items[:3])})" if cfg_items else ""
        parts.append(f"{st['stage']}:{st['name']}{cfg_str}")
    return " -> ".join(parts)


def _extract_strip(mp4_path: str, from_ts: float = 0.0, to_ts: float | None = None,
                   fps: float = 20.0, n_frames: int = 6) -> dict[str, Any]:
    """Decode 6 evenly spaced JPEG data-URI frames and compute Lampic's `changing` share."""
    import av
    import cv2

    from .video_decode import decode_mp4

    dec = decode_mp4(mp4_path, from_ts, to_ts, fps)
    changing = None
    if len(dec.gray) >= 4:
        G = np.stack(dec.gray).astype(np.float32)
        changing = round(float((G.std(axis=0) > 8.0).mean()), 3)

    frames_rgb: list[np.ndarray] = []
    with av.open(mp4_path) as container:
        stream = container.streams.video[0]
        tb = float(stream.time_base) if stream.time_base else 1.0 / max(fps, 1.0)
        if from_ts > 0:
            container.seek(int(from_ts / tb), stream=stream, backward=True, any_frame=False)
        for frame in container.decode(stream):
            ts = float(frame.pts * tb) if frame.pts is not None else 0.0
            if ts < from_ts - 1e-3:
                continue
            if to_ts is not None and ts > to_ts + 1e-3:
                break
            frames_rgb.append(frame.to_ndarray(format="rgb24"))

    if not frames_rgb:
        return {"frames": [], "changing": changing, "error": "no frames decoded"}

    idxs = np.linspace(0, len(frames_rgb) - 1, min(n_frames, len(frames_rgb))).round().astype(int)
    uris: list[str] = []
    for idx in idxs:
        rgb = frames_rgb[int(idx)]
        h, w = rgb.shape[:2]
        tw = 160
        th = max(1, round(h * tw / max(w, 1)))
        small = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA)
        bgr = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        if ok:
            b64 = base64.b64encode(buf.tobytes()).decode("ascii")
            uris.append(f"data:image/jpeg;base64,{b64}")
    return {"frames": uris, "changing": changing}


def _resolve_lerobot_run(run: dict[str, Any], base_dir: Path) -> dict[str, Any]:
    policy_id = run.get("policy")
    if not policy_id:
        raise ValueError("LeRobot run file must specify 'policy'")
    policy_id = _resolve_path(str(policy_id), base_dir) or str(policy_id)
    pol_rev = run.get("policy_revision")

    try:
        policy = open_lerobot_policy(policy_id, revision=pol_rev)
    except Exception as ex:
        msg = str(ex)
        low = msg.lower()
        if "repository not found" in low or "404" in low or "401" in low or "invalid username" in low:
            raise FileNotFoundError(
                f"policy not found: {policy_id} (check the spelling; if it is private, run `hf auth login` first)"
            ) from None
        if "gated" in low or "403" in low:
            raise FileNotFoundError(
                f"policy is gated on Hugging Face: {policy_id} (accept its terms and run `hf auth login`)"
            ) from None
        raise FileNotFoundError(f"cannot read policy {policy_id}: {msg.splitlines()[0]}") from None
    if os.path.isdir(policy_id):
        sha = "local"
        ckpt_src = f"{policy_id}/config.json"
    else:
        sha, ckpt_src = "not available (not tried)", f"{policy_id}/config.json"
        for attempt in range(3):  # model_info can fail on a busy or rate-limited Hub: retry before giving up
            try:
                from huggingface_hub import HfApi

                info = HfApi().model_info(policy_id, revision=pol_rev)
                sha = str(info.sha or "unknown")
                ckpt_src = f"HF model_info + {policy_id}/config.json"
                break
            except Exception as ex:
                sha = f"not available ({type(ex).__name__})"
                if attempt < 2:
                    time.sleep(1.0 + attempt)

    dataset_id = run.get("dataset") or policy.train_dataset_id
    if dataset_id:
        dataset_id = _resolve_path(str(dataset_id), base_dir) or str(dataset_id)
    ds_rev = run.get("revision")

    if run.get("rename_map") is not None:
        active_map = {str(k): str(v) for k, v in run["rename_map"].items()}
        map_src = "stated in run file (rename_map)"
    else:
        active_map = dict(policy.embedded_rename_map)
        map_src = f"{policy_id}/policy_preprocessor.json"

    camera_slots = sorted(
        k for k, v in policy.input_features.items()
        if (isinstance(v, dict) and v.get("type") == "VISUAL") or k.startswith("observation.images.")
    )
    inv_active = {v: k for k, v in active_map.items()}
    slot_to_source = {s: inv_active.get(s, s) for s in camera_slots}

    # Check inputs against dataset if available
    ds_obs_keys: list[str] = []
    if dataset_id:
        ds_info = _load_info_json(dataset_id, revision=ds_rev)
        ds_obs_keys = sorted(k for k in (ds_info.get("features") or {}) if k.startswith("observation."))

    # Task text
    train_ds_for_tasks = policy.train_dataset_id or dataset_id
    train_tasks: list[str] = []
    if train_ds_for_tasks:
        try:
            train_tasks = load_tasks(
                train_ds_for_tasks,
                revision=policy.train_dataset_revision if policy.train_dataset_id else ds_rev,
            )
        except (FileNotFoundError, OSError, ValueError, KeyError, RuntimeError):
            train_tasks = []

    eval_prompt = run.get("eval_prompt")
    eval_dataset = run.get("eval_dataset")
    task_info: dict[str, Any] = {"available": False, "source": "not provided"}
    if eval_prompt is not None:
        prompts = [str(eval_prompt)]
        t_src = "stated in run file (eval_prompt)"
    elif eval_dataset is not None:
        prompts = load_tasks(str(_resolve_path(str(eval_dataset), base_dir) or eval_dataset))
        t_src = f"eval_dataset ({eval_dataset})"
    else:
        prompts = []
        t_src = "not provided"

    if prompts:
        norm_train = {_norm_task(t): t for t in train_tasks}
        entries = []
        for pr in prompts:
            matched = _norm_task(pr) in norm_train
            near = norm_train[_norm_task(pr)] if matched else (closest_task(pr, train_tasks)[0] if train_tasks else None)
            entries.append({"prompt": pr, "in_training_tasks": matched, "closest_train_task": near})
        task_info = {
            "available": True,
            "source": t_src,
            "entries": entries,
            "train_dataset": train_ds_for_tasks,
            "train_task_count": len(train_tasks),
        }

    # Processors & norm stats
    procs, proc_src = _summarize_processors(policy_id, revision=pol_rev)
    norm_stats, norm_src = _extract_norm_stats(policy_id, revision=pol_rev)
    norm_hashes = {feat: _hash_feature_stats(st) for feat, st in sorted(norm_stats.items())}

    # Camera strips
    user_videos = run.get("videos") or {}
    camera_strips: dict[str, dict[str, Any]] = {}
    ep0_vrefs: dict[str, Any] = {}
    ep0_fps = 20.0
    need_ds_video = any(
        (s not in user_videos and _short_slot(s) not in user_videos)
        for s in camera_slots
    )
    if need_ds_video and dataset_id:
        try:
            from .loaders import load, resolve

            local_ds = resolve(dataset_id, episodes=[0], video=True, revision=ds_rev)
            ds_obj = load(local_ds, episodes=[0], video=True)
            if ds_obj.episodes:
                ep0 = ds_obj.episodes[0]
                ep0_fps = float(ds_obj.fps or ep0.fps or 20.0)
                ep0_vrefs = {v.key: v for v in ep0.videos}
        except (FileNotFoundError, OSError, ValueError, RuntimeError, ModuleNotFoundError):
            ep0_vrefs = {}

    for slot in camera_slots:
        src_cam = slot_to_source[slot]
        explicit_vid = user_videos.get(slot) or user_videos.get(_short_slot(slot))
        if explicit_vid:
            vp = _resolve_path(str(explicit_vid), base_dir) or str(explicit_vid)
            try:
                strip = _extract_strip(vp, 0.0, None, ep0_fps)
                strip["source_key"] = os.path.basename(vp)
                strip["source_origin"] = "stated in run file (videos)"
            except (FileNotFoundError, OSError, ValueError, RuntimeError, ModuleNotFoundError) as ex:
                strip = {"frames": [], "changing": None, "source_key": os.path.basename(vp),
                         "error": f"not available ({ex})"}
            camera_strips[slot] = strip
        elif src_cam in ep0_vrefs:
            vref = ep0_vrefs[src_cam]
            try:
                strip = _extract_strip(vref.path, vref.from_ts, vref.to_ts, ep0_fps)
                strip["source_key"] = src_cam
                strip["source_origin"] = f"{dataset_id} ep 0 -> {src_cam}"
            except (FileNotFoundError, OSError, ValueError, RuntimeError, ModuleNotFoundError) as ex:
                strip = {"frames": [], "changing": None, "source_key": src_cam,
                         "error": f"not available ({ex})"}
            camera_strips[slot] = strip
        else:
            camera_strips[slot] = {
                "frames": [],
                "changing": None,
                "source_key": src_cam,
                "error": "not available (no video file)",
            }

    return {
        "name": str(run.get("name") or policy_id),
        "stack": "lerobot",
        "checkpoint": {
            "policy": policy_id,
            "sha": sha,
            "policy_type": policy.policy_type,
            "source": ckpt_src,
        },
        "camera_mapping": {
            "slots": slot_to_source,
            "rename_map": active_map,
            "source": map_src,
            "dataset_obs_keys": ds_obs_keys,
        },
        "task_text": task_info,
        "processors": {"steps": procs, "text": _format_processors(procs), "source": proc_src},
        "norm_stats": {"hashes": norm_hashes, "raw": norm_stats, "source": norm_src},
        "train_dataset": {
            "repo_id": policy.train_dataset_id,
            "revision": policy.train_dataset_revision,
            "source": f"{policy_id}/train_config.json" if policy.train_dataset_id else "not available (no train_config.json)",
        },
        "camera_strips": camera_strips,
    }


def _resolve_openvla_run(run: dict[str, Any], base_dir: Path) -> dict[str, Any]:
    from .loaders import load, resolve
    from .setupcheck.check import check_openvla, open_openvla

    repo = _resolve_path(run.get("repo"), base_dir)
    key = run.get("key")
    env = run.get("env")
    dataset = _resolve_path(run.get("dataset"), base_dir)
    if not repo or not key or not dataset:
        raise ValueError("OpenVLA run file must specify 'repo', 'key', and 'dataset'")

    ov = open_openvla(repo, key, env)
    reg = ov.registry()[key]

    local_ds = resolve(dataset, max_episodes=20, video=False, revision=run.get("revision"), hint=key)
    ds = load(local_ds, max_episodes=20, video=False)
    res = check_openvla(
        ds,
        repo,
        key,
        env=env,
        explicit_gripper=run.get("gripper"),
        closes_at=run.get("closes_at"),
    )

    train_line = next((ln[len("train"):].strip() for ln in res.lines if ln.startswith("train")), "")
    taught_line = next((ln.strip() for ln in res.lines if "the model is taught" in ln), "")
    deploy_line = next((ln[len("deploy"):].strip() for ln in res.lines if ln.startswith("deploy")), "")

    return {
        "name": str(run.get("name") or os.path.basename(repo)),
        "stack": "openvla",
        "dataset_key": {
            "dataset": str(run.get("dataset")),
            "key": key,
            "env": env,
            "source": "stated in run file",
        },
        "action_transform": {
            "func": reg.func,
            "file_line": f"{reg.file}:{reg.def_line}",
            "steps": train_line,
            "taught": taught_line,
            "taught_close": res.data.get("taught_close"),
            "taught_open": res.data.get("taught_open"),
            "source": f"{reg.file}:{reg.def_line}",
        },
        "gripper_norm_head": {
            "normalized": res.data.get("gripper_normalized"),
            "has_regression_head": ov.has_regression_head(),
            "token_range": list(ov.token_range()[:2]) if ov.token_range() else None,
            "source": "configs.py / action_tokenizer.py",
        },
        "deploy_code": {
            "steps": deploy_line or "not checked (no env)",
            "deploy_file": res.data.get("deploy_file"),
            "deploy_lines": res.data.get("deploy_lines"),
            "source": res.data.get("deploy_file") or "not available (no eval script)",
        },
        "camera_strips": {},
    }


def _compare_lerobot(good: dict[str, Any], bad: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    # 1. Checkpoint
    g_ck, b_ck = good["checkpoint"], bad["checkpoint"]
    def _ck_txt(ck: dict[str, Any]) -> str:
        sha = ck["sha"] if str(ck["sha"]).startswith("not available") else ck["sha"][:10]
        return f"{ck['policy']} @ {sha} ({ck['policy_type']})"

    g_ck_txt, b_ck_txt = _ck_txt(g_ck), _ck_txt(b_ck)
    same_id = (g_ck["policy"], g_ck["policy_type"]) == (b_ck["policy"], b_ck["policy_type"])
    sha_unread = any(str(ck["sha"]).startswith("not available") for ck in (g_ck, b_ck))
    if not same_id:
        ck_status = "differs"
    elif sha_unread:  # same checkpoint id, but its revision could not be read on one side: never guess
        ck_status = "not available"
    else:
        ck_status = "same" if g_ck["sha"] == b_ck["sha"] else "differs"
    rows.append({
        "setting": "Checkpoint",
        "good": g_ck_txt,
        "bad": b_ck_txt,
        "status": ck_status,
        "source": g_ck["source"] if g_ck["source"] == b_ck["source"] else f"Good: {g_ck['source']}; Bad: {b_ck['source']}",
        "to_test": (f"Point the bad run at {g_ck['policy']} (revision {g_ck['sha'][:10]})."
                    if ck_status == "differs" else None),
    })

    # 2. Camera mapping
    g_cm, b_cm = good["camera_mapping"], bad["camera_mapping"]
    all_slots = sorted(set(g_cm["slots"]) | set(b_cm["slots"]))
    g_cm_txt = ", ".join(f"{_short_slot(s)} <- {_short_slot(g_cm['slots'].get(s, '(missing)'))}" for s in all_slots)
    b_cm_txt = ", ".join(f"{_short_slot(s)} <- {_short_slot(b_cm['slots'].get(s, '(missing)'))}" for s in all_slots)
    cm_same = g_cm["slots"] == b_cm["slots"]
    rows.append({
        "setting": "Camera mapping",
        "good": g_cm_txt or "none",
        "bad": b_cm_txt or "none",
        "status": "same" if cm_same else "differs",
        "source": g_cm["source"] if g_cm["source"] == b_cm["source"] else f"Good: {g_cm['source']}; Bad: {b_cm['source']}",
        "to_test": None if cm_same else f"Use --rename_map '{json.dumps(g_cm['rename_map'])}'",
    })

    # 3. Task text
    g_tt, b_tt = good["task_text"], bad["task_text"]
    if not g_tt["available"] and not b_tt["available"]:
        rows.append({
            "setting": "Task text",
            "good": "not available (no eval_prompt or eval_dataset)",
            "bad": "not available (no eval_prompt or eval_dataset)",
            "status": "not available",
            "source": "not provided",
            "to_test": None,
        })
    else:
        def _fmt_task(ti: dict[str, Any]) -> str:
            if not ti["available"]:
                return "not available (not provided)"
            parts = []
            for e in ti["entries"][:3]:
                if e["in_training_tasks"]:
                    parts.append(f"{e['prompt']!r} (matches training task {e['closest_train_task']!r})")
                else:
                    near = f", closest training task: {e['closest_train_task']!r}" if e["closest_train_task"] else ""
                    parts.append(f"{e['prompt']!r} (not in training tasks{near})")
            return "; ".join(parts)

        g_prompts = [_norm_task(e["prompt"]) for e in g_tt.get("entries", [])]
        b_prompts = [_norm_task(e["prompt"]) for e in b_tt.get("entries", [])]
        tt_same = g_tt["available"] == b_tt["available"] and g_prompts == b_prompts
        good_first = g_tt["entries"][0]["prompt"] if g_tt.get("entries") else None
        bad_first = b_tt["entries"][0]["prompt"] if b_tt.get("entries") else None
        to_test = None
        if not tt_same and good_first:
            to_test = (f"Send {good_first!r} instead of {bad_first!r}" if bad_first else f"Send {good_first!r}")
        rows.append({
            "setting": "Task text",
            "good": _fmt_task(g_tt),
            "bad": _fmt_task(b_tt),
            "status": "same" if tt_same else "differs",
            "source": g_tt["source"] if g_tt["source"] == b_tt["source"] else f"Good: {g_tt['source']}; Bad: {b_tt['source']}",
            "to_test": to_test,
        })

    # 4. Processors
    g_pr, b_pr = good["processors"], bad["processors"]
    pr_same = g_pr["steps"] == b_pr["steps"]
    rows.append({
        "setting": "Processors",
        "good": g_pr["text"],
        "bad": b_pr["text"],
        "status": "same" if pr_same else "differs",
        "source": g_pr["source"] if g_pr["source"] == b_pr["source"] else f"Good: {g_pr['source']}; Bad: {b_pr['source']}",
        "to_test": None if pr_same else "Match the preprocessor and postprocessor steps to the good run's checkpoint.",
    })

    # 5. Normalization stats
    g_ns, b_ns = good["norm_stats"], bad["norm_stats"]
    g_h, b_h = g_ns["hashes"], b_ns["hashes"]
    if not g_h and not b_h:
        rows.append({
            "setting": "Normalization stats",
            "good": g_ns["source"],
            "bad": b_ns["source"],
            "status": "not available",
            "source": g_ns["source"],
            "to_test": None,
        })
    else:
        diff_feats = []
        for feat in sorted(set(g_h) | set(b_h)):
            if g_h.get(feat) != b_h.get(feat):
                max_diff = None
                if feat in g_ns["raw"] and feat in b_ns["raw"]:
                    diffs = []
                    for st_k in set(g_ns["raw"][feat]) & set(b_ns["raw"][feat]):
                        a, b = g_ns["raw"][feat][st_k], b_ns["raw"][feat][st_k]
                        if a.shape == b.shape:
                            diffs.append(float(np.max(np.abs(a - b))))
                    if diffs:
                        max_diff = max(diffs)
                diff_feats.append(
                    f"{feat} (max abs diff {max_diff:.4g})" if max_diff is not None else f"{feat} (shape/presence differs)"
                )
        ns_same = not diff_feats
        g_ns_txt = ", ".join(f"{k}:{v}" for k, v in sorted(g_h.items()))
        b_ns_txt = (", ".join(f"{k}:{v}" for k, v in sorted(b_h.items()))
                    + (f" — differs on: {'; '.join(diff_feats)}" if diff_feats else ""))
        rows.append({
            "setting": "Normalization stats",
            "good": g_ns_txt,
            "bad": b_ns_txt,
            "status": "same" if ns_same else "differs",
            "source": g_ns["source"] if g_ns["source"] == b_ns["source"] else f"Good: {g_ns['source']}; Bad: {b_ns['source']}",
            "to_test": None if ns_same else "Load the good run's normalizer safetensors / stats.json.",
        })

    # 6. Training dataset
    g_td, b_td = good["train_dataset"], bad["train_dataset"]
    g_td_txt = f"{g_td['repo_id']}" + (f" @ {g_td['revision']}" if g_td.get("revision") else "") if g_td["repo_id"] else "not available (no train_config.json)"
    b_td_txt = f"{b_td['repo_id']}" + (f" @ {b_td['revision']}" if b_td.get("revision") else "") if b_td["repo_id"] else "not available (no train_config.json)"
    if not g_td["repo_id"] and not b_td["repo_id"]:
        td_status = "not available"
    else:
        td_status = "same" if (g_td["repo_id"], g_td["revision"]) == (b_td["repo_id"], b_td["revision"]) else "differs"
    rows.append({
        "setting": "Training dataset",
        "good": g_td_txt,
        "bad": b_td_txt,
        "status": td_status,
        "source": g_td["source"] if g_td["source"] == b_td["source"] else f"Good: {g_td['source']}; Bad: {b_td['source']}",
        "to_test": None if td_status != "differs" else f"Use a checkpoint trained on {g_td_txt}.",
    })

    return rows


def _compare_openvla(good: dict[str, Any], bad: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    g_dk, b_dk = good["dataset_key"], bad["dataset_key"]
    dk_same = (g_dk["dataset"], g_dk["key"], g_dk["env"]) == (b_dk["dataset"], b_dk["key"], b_dk["env"])
    rows.append({
        "setting": "Dataset and key",
        "good": f"{g_dk['dataset']} (key={g_dk['key']}, env={g_dk['env']})",
        "bad": f"{b_dk['dataset']} (key={b_dk['key']}, env={b_dk['env']})",
        "status": "same" if dk_same else "differs",
        "source": "stated in run file",
        "to_test": None if dk_same else f"Run with dataset={g_dk['dataset']}, key={g_dk['key']}, env={g_dk['env']}.",
    })

    g_at, b_at = good["action_transform"], bad["action_transform"]
    g_at_txt = f"{g_at['func']} ({g_at['file_line']}): {g_at['steps']} {g_at['taught']}".strip()
    b_at_txt = f"{b_at['func']} ({b_at['file_line']}): {b_at['steps']} {b_at['taught']}".strip()
    at_same = (
        g_at["func"] == b_at["func"]
        and g_at["steps"] == b_at["steps"]
        and g_at["taught_close"] == b_at["taught_close"]
        and g_at["taught_open"] == b_at["taught_open"]
    )
    rows.append({
        "setting": "Action transform",
        "good": g_at_txt,
        "bad": b_at_txt,
        "status": "same" if at_same else "differs",
        "source": g_at["source"] if g_at["source"] == b_at["source"] else f"Good: {g_at['source']}; Bad: {b_at['source']}",
        "to_test": None if at_same else f"In {b_at['file_line']}, match the good run's gripper transform ({g_at['steps']}).",
    })

    g_nh, b_nh = good["gripper_norm_head"], bad["gripper_norm_head"]
    nh_same = (
        g_nh["normalized"] == b_nh["normalized"]
        and g_nh["has_regression_head"] == b_nh["has_regression_head"]
        and g_nh["token_range"] == b_nh["token_range"]
    )
    rows.append({
        "setting": "Gripper normalization and head",
        "good": f"normalized={g_nh['normalized']}, regression_head={g_nh['has_regression_head']}, token_range={g_nh['token_range']}",
        "bad": f"normalized={b_nh['normalized']}, regression_head={b_nh['has_regression_head']}, token_range={b_nh['token_range']}",
        "status": "same" if nh_same else "differs",
        "source": g_nh["source"],
        "to_test": None if nh_same else "Match the gripper normalization mask and action head configuration to the good run.",
    })

    g_dp, b_dp = good["deploy_code"], bad["deploy_code"]
    dp_same = g_dp["steps"] == b_dp["steps"]
    rows.append({
        "setting": "Deploy code",
        "good": g_dp["steps"],
        "bad": b_dp["steps"],
        "status": "same" if dp_same else "differs",
        "source": g_dp["source"],
        "to_test": None if dp_same else f"Match the eval deploy calls to {g_dp['steps']}.",
    })

    return rows


def _render_html(doc: dict[str, Any]) -> str:
    esc = html_lib.escape
    diffs = [r for r in doc["rows"] if r["status"] == "differs"]
    n_diff = len(diffs)
    headline = f"{n_diff} setting{'s' if n_diff != 1 else ''} differ" if n_diff != 1 else "1 setting differs"
    skipped = [r["setting"] for r in doc["rows"] if r["status"] == "not available"]
    if skipped:
        headline += f" (not compared: {', '.join(skipped)})"

    diff_cards = []
    for r in diffs:
        to_test_html = (
            f'<div class="to-test"><strong>To test it:</strong> <code>{esc(r["to_test"])}</code></div>'
            if r.get("to_test") else ""
        )
        diff_cards.append(
            f'<div class="diff-card">'
            f'<div class="diff-title">{esc(r["setting"])}</div>'
            f'<div class="diff-pair"><span><strong>Good ({esc(doc["good_name"])}):</strong> {esc(r["good"])}</span>'
            f'<span><strong>Bad ({esc(doc["bad_name"])}):</strong> {esc(r["bad"])}</span></div>'
            f'{to_test_html}'
            f'</div>'
        )
    diffs_section = (
        "\n".join(diff_cards)
        if diff_cards
        else '<p class="none">No settings differ between the two runs.</p>'
    )

    # Order table with differences first, then same / not available
    ordered_rows = sorted(doc["rows"], key=lambda r: (0 if r["status"] == "differs" else 1))
    table_rows = []
    for r in ordered_rows:
        cls = "status-diff" if r["status"] == "differs" else ("status-na" if r["status"] == "not available" else "status-same")
        table_rows.append(
            f'<tr class="{cls}">'
            f'<td><strong>{esc(r["setting"])}</strong></td>'
            f'<td>{esc(r["good"])}</td>'
            f'<td>{esc(r["bad"])}</td>'
            f'<td><span class="badge {cls}">{esc(r["status"])}</span></td>'
            f'<td class="src">{esc(r["source"])}</td>'
            f'</tr>'
        )

    # Camera panel
    cam_sections = []
    for slot, pair in doc.get("cameras", {}).items():
        g_cam = pair["good"]
        b_cam = pair["bad"]
        g_ch = f"changing={g_cam['changing']:.2f}" if g_cam.get("changing") is not None else "changing=n/a"
        b_ch = f"changing={b_cam['changing']:.2f}" if b_cam.get("changing") is not None else "changing=n/a"
        g_imgs = "".join(f'<img src="{u}" alt="good {esc(_short_slot(slot))}">' for u in g_cam.get("frames", []))
        b_imgs = "".join(f'<img src="{u}" alt="bad {esc(_short_slot(slot))}">' for u in b_cam.get("frames", []))
        if not g_imgs:
            g_imgs = f'<span class="na">{esc(g_cam.get("error") or "not available")}</span>'
        if not b_imgs:
            b_imgs = f'<span class="na">{esc(b_cam.get("error") or "not available")}</span>'
        slot_diff = g_cam.get("source_key") != b_cam.get("source_key")
        slot_cls = "cam-slot cam-diff" if slot_diff else "cam-slot"
        cam_sections.append(
            f'<div class="{slot_cls}">'
            f'<h3>{esc(_short_slot(slot))}</h3>'
            f'<div class="cam-row">'
            f'<div class="cam-side"><div class="cam-meta"><strong>Good:</strong> {esc(g_cam.get("source_key", "?"))} ({esc(g_ch)})</div>'
            f'<div class="strip">{g_imgs}</div></div>'
            f'<div class="cam-side"><div class="cam-meta"><strong>Bad:</strong> {esc(b_cam.get("source_key", "?"))} ({esc(b_ch)})</div>'
            f'<div class="strip">{b_imgs}</div></div>'
            f'</div></div>'
        )
    cam_html = (
        '<section><h2>Camera feeds by input slot</h2>' + "\n".join(cam_sections) + "</section>"
        if cam_sections else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Lampic diff-runs: {esc(doc["good_name"])} vs {esc(doc["bad_name"])}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 24px auto; max-width: 1180px; color: #1a1d21; line-height: 1.45; padding: 0 16px; }}
  h1 {{ font-size: 1.6rem; margin: 0 0 4px; }}
  .sub {{ color: #555; margin: 0 0 18px; font-size: 0.95rem; }}
  h2 {{ font-size: 1.15rem; margin: 24px 0 10px; border-bottom: 1px solid #e2e6ea; padding-bottom: 4px; }}
  h3 {{ font-size: 1rem; margin: 0 0 8px; }}
  .diff-card {{ border-left: 4px solid #c92a2a; background: #fff5f5; padding: 12px 14px; margin: 10px 0; border-radius: 4px; }}
  .diff-title {{ font-weight: 700; margin-bottom: 6px; }}
  .diff-pair {{ display: flex; flex-direction: column; gap: 4px; font-size: 0.92rem; }}
  .to-test {{ margin-top: 8px; font-size: 0.9rem; background: #fff; padding: 6px 8px; border-radius: 3px; border: 1px solid #f1c0c0; word-break: break-all; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; margin-top: 8px; }}
  th, td {{ border: 1px solid #dee2e6; padding: 8px 10px; text-align: left; vertical-align: top; word-break: break-word; }}
  th {{ background: #f8f9fa; }}
  tr.status-diff {{ background: #fff5f5; }}
  .badge {{ display: inline-block; padding: 2px 7px; border-radius: 10px; font-weight: 600; font-size: 0.8rem; }}
  .badge.status-diff {{ background: #ffe3e3; color: #a61e1e; }}
  .badge.status-same {{ background: #e6fcf5; color: #087f5b; }}
  .badge.status-na {{ background: #f1f3f5; color: #495057; }}
  .src {{ color: #555; font-size: 0.82rem; }}
  .cam-slot {{ border: 1px solid #dee2e6; border-radius: 6px; padding: 12px; margin: 12px 0; }}
  .cam-diff {{ border-color: #c92a2a; background: #fff9f9; }}
  .cam-row {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
  .cam-meta {{ font-size: 0.86rem; margin-bottom: 6px; }}
  .strip {{ display: grid; grid-template-columns: repeat(6, 1fr); gap: 4px; }}
  .strip img {{ width: 100%; height: auto; border-radius: 3px; display: block; border: 1px solid #ced4da; }}
  .na {{ color: #666; font-size: 0.85rem; }}
  footer {{ margin-top: 28px; padding-top: 12px; border-top: 1px solid #dee2e6; color: #495057; font-size: 0.9rem; font-style: italic; }}
</style>
</head>
<body>
<h1>{esc(headline)}</h1>
<p class="sub">Good: <strong>{esc(doc["good_name"])}</strong> &nbsp;vs&nbsp; Bad: <strong>{esc(doc["bad_name"])}</strong> (stack: {esc(doc["stack"])})</p>
<section>
<h2>Differences</h2>
{diffs_section}
</section>
<section>
<h2>All settings</h2>
<table>
<thead><tr><th>Setting</th><th>Good ({esc(doc["good_name"])})</th><th>Bad ({esc(doc["bad_name"])})</th><th>Status</th><th>Where read from</th></tr></thead>
<tbody>
{"".join(table_rows)}
</tbody>
</table>
</section>
{cam_html}
<footer>{esc(FOOTER_TEXT)}</footer>
</body>
</html>
"""


def diff_runs(good_path: str, bad_path: str, out_dir: str) -> tuple[dict[str, Any], int]:
    """Compare two run JSON files, write report.html and diff.json to out_dir, and return (doc, exit_code)."""
    good_raw, good_dir = load_run_file(good_path)
    bad_raw, bad_dir = load_run_file(bad_path)
    if good_raw["stack"] != bad_raw["stack"]:
        raise ValueError(f"cannot compare different stacks: {good_raw['stack']!r} vs {bad_raw['stack']!r}")
    stack = good_raw["stack"]

    if stack == "lerobot":
        good = _resolve_lerobot_run(good_raw, good_dir)
        bad = _resolve_lerobot_run(bad_raw, bad_dir)
        rows = _compare_lerobot(good, bad)
    else:
        good = _resolve_openvla_run(good_raw, good_dir)
        bad = _resolve_openvla_run(bad_raw, bad_dir)
        rows = _compare_openvla(good, bad)

    all_cam_slots = sorted(set(good["camera_strips"]) | set(bad["camera_strips"]))
    cameras_html = {
        s: {
            "good": good["camera_strips"].get(s, {"frames": [], "changing": None, "source_key": "?", "error": "not available"}),
            "bad": bad["camera_strips"].get(s, {"frames": [], "changing": None, "source_key": "?", "error": "not available"}),
        }
        for s in all_cam_slots
    }
    # Keep diff.json compact (frame counts + changing + source_key, not base64 blobs)
    cameras_json = {
        s: {
            side: {
                "source_key": pair[side].get("source_key"),
                "source_origin": pair[side].get("source_origin"),
                "changing": pair[side].get("changing"),
                "frame_count": len(pair[side].get("frames", [])),
                **({"error": pair[side]["error"]} if pair[side].get("error") else {}),
            }
            for side in ("good", "bad")
        }
        for s, pair in cameras_html.items()
    }

    n_diff = sum(1 for r in rows if r["status"] == "differs")
    doc_json: dict[str, Any] = {
        "stack": stack,
        "good_name": good["name"],
        "bad_name": bad["name"],
        "differences_count": n_diff,
        "differences": [r["setting"] for r in rows if r["status"] == "differs"],
        "rows": rows,
        "cameras": cameras_json,
    }
    doc_render = dict(doc_json)
    doc_render["cameras"] = cameras_html

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "diff.json").write_text(json.dumps(doc_json, indent=2), encoding="utf-8")
    (out / "report.html").write_text(_render_html(doc_render), encoding="utf-8")
    return doc_json, (1 if n_diff > 0 else 0)
