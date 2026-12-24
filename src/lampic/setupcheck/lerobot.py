"""LeRobot train-vs-eval check for task text, camera mapping, and post-rename inputs.

Reads policy JSON/safetensors and dataset Parquet/JSON directly (no torch import).
"""
from __future__ import annotations

import itertools
import json
import os
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

from .._paths import on_another_computer, repo_revision
from ..net import hub_file
from .check import SetupResult

_ROLE_WEIGHT = 60.0       # 0.50 wrist-vs-fixed changing-share gap ~= 30 L1 image distance
_MIN_SLOT_DELTA = 8.0     # minimum per-swapped-slot cost improvement to call CAMERAS SWAPPED
_MIN_REL_GAIN = 0.15      # minimum relative total-cost improvement to call CAMERAS SWAPPED
_MIN_MARGIN = 2.0         # how much worse, per exchanged slot, every other order must fit to call this one right
# policies that fill up a shorter state or action to a fixed size, so another size doesn't stop them
_FILLS_UP = {"smolvla", "pi0", "pi05", "pi0_fast", "groot", "xvla", "wall_x"}
_NOT_SAID = "the checkpoint has no train_config.json that names its training set, pass it with --train-dataset"


@dataclass
class LeRobotPolicy:
    source: str
    policy_type: str
    input_features: dict[str, dict]
    output_features: dict[str, dict]
    embedded_rename_map: dict[str, str] = field(default_factory=dict)
    train_dataset_id: str | None = None         # as the checkpoint says it: open it through training_set() only
    train_dataset_revision: str | None = None

    def training_set(self, typed: str | None, revision: str | None) -> tuple[str | None, str | None]:
        """What to read the training data from, and its revision: TYPED, the dataset the user gave, when the checkpoint
        names none. A checkpoint can come from anybody, so a name on another computer is only opened if the user gave
        it too. ValueError otherwise, never TYPED: that would compare the user's dataset with itself."""
        name = self.train_dataset_id
        if not name:
            return typed, revision
        if on_another_computer(name):
            if name != typed:
                raise ValueError(f"the checkpoint says it was trained on {name!r}, which is on another computer, so it was "
                                 f"not opened")
        elif not _is_local(name) and (os.path.isabs(name) or name.startswith((".", "~")) or "\\" in name or name.count("/") > 1):
            raise FileNotFoundError(f"the checkpoint says it was trained on the folder {name!r}, which isn't on this computer. "
                                    f"Pass the same data with --train-dataset")
        return name, repo_revision(self.train_dataset_revision)


def _is_local(path: str) -> bool:
    return os.path.exists(path)


def _read_model_json(policy: str, filename: str, revision: str | None = None, required: bool = False) -> dict | None:
    if _is_local(policy):
        p = Path(policy) / filename
        if not p.is_file():
            if required:
                raise FileNotFoundError(f"missing {filename} in policy folder: {policy}")
            return None
        return json.loads(p.read_text(encoding="utf-8"))
    try:
        local = hub_file(policy, filename, "model", revision)
    except FileNotFoundError as ex:
        if required:
            raise FileNotFoundError(f"cannot read policy {policy!r}: {ex}") from ex
        return None
    if local is None:
        if required:
            raise FileNotFoundError(f"policy {policy!r} has no {filename}")
        return None
    return json.loads(Path(local).read_text(encoding="utf-8"))


def _read_dataset_file(dataset: str, filename: str, revision: str | None = None) -> Path | None:
    if _is_local(dataset):
        p = Path(dataset) / filename
        return p if p.is_file() else None
    try:
        local = hub_file(dataset, filename, "dataset", revision)
    except FileNotFoundError:
        return None
    return Path(local) if local else None


def open_lerobot_policy(policy: str, revision: str | None = None) -> LeRobotPolicy:
    """Load policy config, embedded rename map, and training dataset reference without torch."""
    cfg = _read_model_json(policy, "config.json", revision=revision, required=True)
    assert cfg is not None
    input_features = cfg.get("input_features") or {}
    output_features = cfg.get("output_features") or {}
    if not isinstance(input_features, dict) or not input_features:
        raise ValueError(f"policy {policy!r} config.json has no input_features")

    embedded_rename_map: dict[str, str] = {}
    pre = _read_model_json(policy, "policy_preprocessor.json", revision=revision, required=False)
    if isinstance(pre, dict):
        for step in pre.get("steps") or []:
            if not isinstance(step, dict):
                continue
            scfg = step.get("config") or {}
            if isinstance(scfg.get("rename_map"), dict):
                embedded_rename_map.update({str(k): str(v) for k, v in scfg["rename_map"].items()})

    train_dataset_id: str | None = None
    train_dataset_revision: str | None = None
    tcfg = _read_model_json(policy, "train_config.json", revision=revision, required=False)
    if isinstance(tcfg, dict):
        ds_cfg = tcfg.get("dataset") or {}
        if isinstance(ds_cfg, dict) and ds_cfg.get("repo_id"):
            train_dataset_id = str(ds_cfg["repo_id"])
            if ds_cfg.get("revision"):
                train_dataset_revision = str(ds_cfg["revision"])

    return LeRobotPolicy(
        source=policy,
        policy_type=str(cfg.get("type") or "lerobot"),
        input_features=input_features,
        output_features=output_features,
        embedded_rename_map=embedded_rename_map,
        train_dataset_id=train_dataset_id,
        train_dataset_revision=train_dataset_revision,
    )


def parse_rename_map(raw: str | None) -> dict[str, str] | None:
    """Parse --rename-map JSON string or path to a JSON file."""
    if raw is None:
        return None
    text = raw.strip()
    if os.path.isfile(text):
        text = Path(text).read_text(encoding="utf-8")
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as ex:
        raise ValueError(f"--rename-map is not valid JSON: {ex}") from None
    if not isinstance(obj, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in obj.items()):
        raise ValueError("--rename-map must be a JSON object mapping string keys to string keys")
    return obj


def _load_info_json(dataset: str, revision: str | None = None) -> dict:
    p = _read_dataset_file(dataset, "meta/info.json", revision=revision)
    if p is None:
        raise FileNotFoundError(f"cannot read meta/info.json from dataset {dataset!r}")
    return json.loads(p.read_text(encoding="utf-8"))


def load_tasks(dataset: str, revision: str | None = None) -> list[str]:
    """Read task strings from a LeRobot dataset's meta/tasks.parquet (v3) or meta/tasks.jsonl (v2)."""
    pq_path = _read_dataset_file(dataset, "meta/tasks.parquet", revision=revision)
    if pq_path is not None:
        import pyarrow.parquet as pq

        tbl = pq.read_table(pq_path)
        col = None
        for cand in ("task", "__index_level_0__"):
            if cand in tbl.column_names:
                col = tbl[cand]
                break
        if col is None:
            # Fallback: first string column
            for name in tbl.column_names:
                if "string" in str(tbl[name].type):
                    col = tbl[name]
                    break
        if col is None:
            raise ValueError(f"meta/tasks.parquet in {dataset!r} has no task string column")
        return [str(v) for v in col.to_pylist() if v is not None and str(v).strip()]

    jsonl_path = _read_dataset_file(dataset, "meta/tasks.jsonl", revision=revision)
    if jsonl_path is not None:
        tasks: list[str] = []
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "task" in row and str(row["task"]).strip():
                tasks.append(str(row["task"]))
        return tasks

    raise FileNotFoundError(f"could not read meta/tasks.parquet or meta/tasks.jsonl from {dataset!r}")


def _norm_task(text: str) -> str:
    return " ".join(text.strip().lower().split())


def _task_tokens(text: str) -> list[str]:
    return [t.lower() for t in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\b)|\d+", text)]


def _width(feature: object) -> int | None:
    """How many numbers a state or an action has. None for a picture, or when the file doesn't say."""
    shape = feature.get("shape") if isinstance(feature, dict) else None
    if isinstance(shape, (list, tuple)) and len(shape) == 1 and isinstance(shape[0], int):
        return shape[0]
    return None


def closest_task(query: str, train_tasks: list[str]) -> tuple[str, float]:
    """Return (best_matching_train_task, score) using CamelCase-aware tokens + SequenceMatcher."""
    q_norm = _norm_task(query)
    q_toks = _task_tokens(query)
    q_set = set(q_toks)
    q_joined = " ".join(q_toks)
    best_task = train_tasks[0]
    best_score = -1.0
    for t in train_tasks:
        t_norm = _norm_task(t)
        t_toks = _task_tokens(t)
        t_set = set(t_toks)
        t_joined = " ".join(t_toks)
        recall = len(q_set & t_set) / max(len(t_set), 1)
        jaccard = len(q_set & t_set) / max(len(q_set | t_set), 1)
        seq = max(
            SequenceMatcher(None, q_norm, t_norm).ratio(),
            SequenceMatcher(None, q_joined, t_joined).ratio(),
        )
        score = 0.50 * recall + 0.25 * jaccard + 0.25 * seq
        if score > best_score:
            best_score = score
            best_task = t
    return best_task, best_score


def _extract_camera_signatures(
    dataset: str,
    episodes: list[int],
    cameras: list[str],
    revision: str | None = None,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Compute per-camera median `changing` pixel share and median 16x12 RGB mean image."""
    from ..loaders import load, resolve
    from ..video_decode import decode_mp4, mean_image_mp4

    path = resolve(dataset, episodes=episodes, video=True, revision=revision)
    ds = load(path, episodes=episodes, video=True)
    cam_set = set(cameras)
    per_ch: dict[str, list[float]] = {c: [] for c in cameras}
    per_img: dict[str, list[np.ndarray]] = {c: [] for c in cameras}
    for ep in ds.episodes:
        for vref in ep.videos:
            if vref.key not in cam_set:
                continue
            dec = decode_mp4(vref.path, vref.from_ts, vref.to_ts, ds.fps)
            if len(dec.gray) >= 4:
                G = np.stack(dec.gray).astype(np.float32)
                per_ch[vref.key].append(float((G.std(axis=0) > 8.0).mean()))
            mi = mean_image_mp4(vref.path, vref.from_ts, vref.to_ts, n=12)
            if mi is not None:
                per_img[vref.key].append(mi.astype(np.float64))

    ch_med: dict[str, float] = {}
    img_med: dict[str, np.ndarray] = {}
    for c in cameras:
        if not per_ch[c] or not per_img[c]:
            raise ValueError(f"could not decode enough video frames for {c!r} in {dataset!r}")
        ch_med[c] = float(np.median(per_ch[c]))
        img_med[c] = np.median(np.stack(per_img[c]), axis=0)
    return ch_med, img_med


def _short_slot(key: str) -> str:
    return key.removeprefix("observation.images.")


def _score_camera_assignment(
    slots: list[str],
    train_ch: dict[str, float],
    train_img: dict[str, np.ndarray],
    eval_cams: list[str],
    eval_ch: dict[str, float],
    eval_img: dict[str, np.ndarray],
    curr_assign: dict[str, str],
) -> dict:
    """Evaluate all camera->slot permutations and decide ok / swapped / ambiguous."""
    n = len(slots)
    cost_mat = np.zeros((n, n), dtype=np.float64)
    img_mat = np.zeros((n, n), dtype=np.float64)
    role_mat = np.zeros((n, n), dtype=np.float64)
    for i, s in enumerate(slots):
        for j, c in enumerate(eval_cams):
            img_d = float(np.abs(train_img[s] - eval_img[c]).mean())
            role_d = abs(train_ch[s] - eval_ch[c])
            img_mat[i, j] = img_d
            role_mat[i, j] = role_d
            cost_mat[i, j] = img_d + _ROLE_WEIGHT * role_d

    cam_to_idx = {c: j for j, c in enumerate(eval_cams)}
    curr_perm = tuple(cam_to_idx[curr_assign[s]] for s in slots)
    curr_cost = float(sum(cost_mat[i, curr_perm[i]] for i in range(n)))

    scored: list[tuple[float, tuple[int, ...]]] = []
    for perm in itertools.permutations(range(n)):
        c_val = float(sum(cost_mat[i, perm[i]] for i in range(n)))
        scored.append((c_val, perm))
    scored.sort(key=lambda x: x[0])
    best_cost, best_perm = scored[0]
    second_cost = scored[1][0] if len(scored) > 1 else best_cost

    best_assign = {slots[i]: eval_cams[best_perm[i]] for i in range(n)}
    swapped_slots = [slots[i] for i in range(n) if best_perm[i] != curr_perm[i]]
    delta = curr_cost - best_cost
    per_slot_delta = delta / len(swapped_slots) if swapped_slots else 0.0
    rel_gain = delta / max(curr_cost, 1e-6)

    # how clearly this order beats the closest other one, for each slot that the two fill differently
    margin = min(((c - best_cost) / sum(a != b for a, b in zip(perm, best_perm, strict=True))
                  for c, perm in scored[1:]), default=float("inf"))

    if not swapped_slots:
        verdict = "ok" if margin >= _MIN_MARGIN else "ambiguous"
    elif per_slot_delta >= _MIN_SLOT_DELTA and rel_gain >= _MIN_REL_GAIN:
        verdict = "swapped"
    else:
        verdict = "ambiguous"

    return {
        "verdict": verdict,
        "curr_cost": curr_cost,
        "best_cost": best_cost,
        "second_cost": second_cost,
        "margin": round(margin, 3) if np.isfinite(margin) else None,
        "delta": delta,
        "per_slot_delta": per_slot_delta,
        "rel_gain": rel_gain,
        "swapped_slots": swapped_slots,
        "curr_assign": curr_assign,
        "best_assign": best_assign,
        "img_dist": {
            slots[i]: {eval_cams[j]: round(float(img_mat[i, j]), 2) for j in range(n)}
            for i in range(n)
        },
        "role_dist": {
            slots[i]: {eval_cams[j]: round(float(role_mat[i, j]), 3) for j in range(n)}
            for i in range(n)
        },
    }


def check_lerobot(
    dataset: str,
    policy_id: str,
    rename_map: dict[str, str] | None = None,
    eval_prompt: str | None = None,
    eval_dataset: str | None = None,
    revision: str | None = None,
    n_episodes: int = 6,
    skip_video: bool = False,
    train_dataset: str | None = None,
) -> SetupResult:
    """Check LeRobot train-vs-eval compatibility: inputs after rename, task text, and camera mapping. What the policy
    was trained on is what its checkpoint names, or TRAIN_DATASET. Without either, task text and cameras can't be
    compared: DATASET would be compared with itself."""
    r = SetupResult("unknown")
    policy = open_lerobot_policy(policy_id, revision=None)
    active_map = dict(policy.embedded_rename_map) if rename_map is None else dict(rename_map)
    map_src = "checkpoint policy_preprocessor.json" if rename_map is None else "--rename-map"

    r.lines.append(f"setup      LeRobot policy {policy.source!r} (type: {policy.policy_type})")
    trained_on = train_dataset or policy.train_dataset_id
    if trained_on:
        r.lines.append(f"trained on {trained_on}" + (" (you said so)" if train_dataset else ""))

    def training_set() -> tuple[str | None, str | None]:
        return (train_dataset, None) if train_dataset else policy.training_set(dataset, revision)
    r.lines.append(f"rename_map {json.dumps(active_map)} (from {map_src})")

    r.data.update(
        policy=policy.source,
        policy_type=policy.policy_type,
        train_dataset=trained_on,
        embedded_rename_map=policy.embedded_rename_map,
        active_rename_map=active_map,
    )

    mismatches: list[str] = []
    unknowns: list[str] = []
    checked: list[str] = []
    not_checked = {"cameras": 'needs pip install "lampic[video]" and 2+ cameras'}      # what, and why

    # 1. Inputs after renaming (missing / extra / duplicate targets)
    ds_info = _load_info_json(dataset, revision=revision)
    ds_features = ds_info.get("features") or {}
    ds_obs_keys = sorted(k for k in ds_features if k.startswith("observation."))
    expected_keys = set(policy.input_features.keys())

    mapped_to_sources: dict[str, list[str]] = {}
    for k in ds_obs_keys:
        dst = active_map.get(k, k)
        mapped_to_sources.setdefault(dst, []).append(k)

    dup_targets = {dst: srcs for dst, srcs in mapped_to_sources.items() if len(srcs) > 1}
    actual_keys = set(mapped_to_sources.keys())
    missing = sorted(expected_keys - actual_keys)
    extra = sorted(actual_keys - expected_keys)
    unused_map_keys = sorted(k for k in active_map if k not in ds_obs_keys)

    r.data.update(
        expected_inputs=sorted(expected_keys),
        actual_inputs=sorted(actual_keys),
        missing_inputs=missing,
        extra_inputs=extra,
        duplicate_rename_targets=dup_targets,
    )

    if missing or extra or dup_targets:
        parts = []
        if missing:
            parts.append(f"missing: {', '.join(missing)}")
        if extra:
            parts.append(f"extra: {', '.join(extra)}")
        if dup_targets:
            dups = "; ".join(f"{dst} <- {srcs}" for dst, srcs in dup_targets.items())
            parts.append(f"duplicate targets: {dups}")
        msg = "; ".join(parts)
        r.lines.append(f"inputs     INPUT MISMATCH after renaming ({msg})")
        if unused_map_keys:
            r.lines.append(f"           rename_map keys not in dataset: {', '.join(unused_map_keys)}")
        r.fixes.append(
            f"Align --rename_map so dataset observation keys ({', '.join(ds_obs_keys)}) map 1-to-1 "
            f"onto policy input_features ({', '.join(sorted(expected_keys))})."
        )
        mismatches.append(f"INPUT MISMATCH ({msg})")
    else:
        r.lines.append(f"inputs     all {len(expected_keys)} policy inputs present after renaming")

    # how many numbers the state has that goes in, and the action that comes out
    sizes = []
    for key, said, have in [(k, v, mapped_to_sources[k][0]) for k, v in policy.input_features.items() if k in actual_keys] + [
            (k, v, k) for k, v in policy.output_features.items() if k in ds_features]:
        want, got = _width(said), _width(ds_features[have])
        if want and got and want != got:
            sizes.append(f"{key}: the policy has {want} numbers, the dataset {got}")
    r.data["other_sizes"] = sizes
    if sizes:
        r.lines += [f"inputs     {s}" for s in sizes]
        if policy.policy_type in _FILLS_UP:
            unknowns.append(f"{'; '.join(sizes)}. A {policy.policy_type} policy fills up what is missing, so it may still run, but "
                            f"it was trained on another robot or another choice of joints")
        else:
            mismatches.append(f"SIZE MISMATCH ({'; '.join(sizes)})")
            r.fixes.append("Use the policy with data of the robot and the joints it was trained on.")
    elif not mismatches:
        checked.append("inputs")

    # 2. Task text check
    train_ds_for_tasks = trained_on
    if eval_prompt is None and eval_dataset is None:
        not_checked["task text"] = "pass --eval-prompt or --eval-dataset"
    elif not trained_on:
        # it was asked for, so OK would say that the text is right
        why = _NOT_SAID if eval_prompt is None or eval_prompt.strip() else "--eval-prompt is empty"
        r.lines.append(f"tasks      not checked: {why}")
        unknowns.append(f"the task text wasn't checked: {why}")
    else:
        try:
            name, train_rev = training_set()
            assert name is not None
            train_tasks = load_tasks(name, revision=train_rev)
        except (FileNotFoundError, OSError, ValueError, KeyError, RuntimeError) as ex:
            r.lines.append(f"tasks      could not read training tasks from {train_ds_for_tasks!r}: {ex}")
            unknowns.append(f"could not read training tasks from {train_ds_for_tasks!r}")
            train_tasks = []

        eval_prompts: list[str] = []
        eval_source = ""
        eval_unreadable = False
        if eval_prompt is not None:
            eval_source = "--eval-prompt"
            if not eval_prompt.strip():
                eval_unreadable = True
                r.lines.append("tasks      --eval-prompt is empty")
                unknowns.append("--eval-prompt is empty")
            else:
                eval_prompts = [eval_prompt]
        elif eval_dataset is not None:
            eval_source = f"--eval-dataset {eval_dataset}"
            try:
                eval_prompts = load_tasks(eval_dataset)
                if not eval_prompts:
                    raise ValueError("no tasks found")
            except (FileNotFoundError, OSError, ValueError, KeyError, RuntimeError) as ex:
                eval_unreadable = True
                r.lines.append(f"tasks      could not read eval prompts from {eval_source}: {ex}")
                unknowns.append(f"could not read eval prompts from {eval_source}")

        if train_tasks and not eval_unreadable:
            norm_train = {_norm_task(t): t for t in train_tasks}
            unmatched: list[dict] = []
            for p in eval_prompts:
                if _norm_task(p) not in norm_train:
                    near, score = closest_task(p, train_tasks)
                    unmatched.append({"eval_prompt": p, "closest_train_task": near, "score": round(score, 3)})
            r.data["task_check"] = {
                "train_dataset": train_ds_for_tasks,
                "train_task_count": len(train_tasks),
                "eval_source": eval_source,
                "eval_prompt_count": len(eval_prompts),
                "unmatched": unmatched,
            }
            if unmatched:
                first = unmatched[0]
                r.lines.append(
                    f"tasks      TASK TEXT MISMATCH: {eval_source} sends {first['eval_prompt']!r}, "
                    f"which matches none of the {len(train_tasks)} training tasks in {train_ds_for_tasks!r} "
                    f"(closest training task: {first['closest_train_task']!r})"
                )
                r.fixes.append(
                    f"Send training-distribution task text (e.g. {first['closest_train_task']!r} instead of "
                    f"{first['eval_prompt']!r} from {eval_source})."
                )
                mismatches.append(
                    f"TASK TEXT MISMATCH ({first['eval_prompt']!r} from {eval_source} matches no training task; "
                    f"closest: {first['closest_train_task']!r})"
                )
            else:
                checked.append("task text")
                sample = eval_prompts[0]
                r.lines.append(
                    f"tasks      OK: {sample!r} (from {eval_source}) matches training task "
                    f"{norm_train[_norm_task(sample)]!r}"
                )

    # 3. Camera mapping check (wrist-vs-fixed changing share + mean-picture similarity)
    camera_slots = sorted(
        k for k, v in policy.input_features.items()
        if (isinstance(v, dict) and v.get("type") == "VISUAL") or k.startswith("observation.images.")
    )
    cameras_missing = [s for s in camera_slots if s in missing or s in dup_targets]
    if len(camera_slots) >= 2 and not cameras_missing:
        inv_embedded = {v: k for k, v in policy.embedded_rename_map.items()}
        inv_active = {v: k for k, v in active_map.items()}
        train_slot_to_cam = {s: inv_embedded.get(s, s) for s in camera_slots}
        eval_slot_to_cam = {s: inv_active.get(s, s) for s in camera_slots}
        same_cam_keys = (
            rename_map is not None
            and bool(policy.embedded_rename_map)
            and set(eval_slot_to_cam.values()) == set(train_slot_to_cam.values())
        )
        diff_slots = [s for s in camera_slots if eval_slot_to_cam[s] != train_slot_to_cam[s]]

        if same_cam_keys and diff_slots:
            swapped_short = ", ".join(_short_slot(s) for s in diff_slots)
            corr_json = json.dumps(policy.embedded_rename_map)
            r.data["corrected_rename_map"] = dict(policy.embedded_rename_map)
            r.data["rename_map_contradicts_checkpoint"] = True
            for s in camera_slots:
                r.lines.append(
                    f"cameras    {_short_slot(s)}: checkpoint policy_preprocessor.json uses "
                    f"{_short_slot(train_slot_to_cam[s])}, --rename-map gives {_short_slot(eval_slot_to_cam[s])}"
                )
            r.lines.append(
                f"cameras    CAMERAS SWAPPED on {swapped_short} "
                f"(--rename-map disagrees with checkpoint policy_preprocessor.json; no video needed)"
            )
            r.fixes.append(f"Use --rename_map '{corr_json}'")
            mismatches.append(
                f"CAMERAS SWAPPED on {swapped_short} (--rename-map disagrees with checkpoint policy_preprocessor.json)"
            )
        elif not trained_on:
            r.lines.append(f"cameras    not checked: {_NOT_SAID}")
            not_checked["cameras"] = _NOT_SAID
        elif skip_video:
            r.lines.append('cameras    not checked: needs the video extra (pip install "lampic[video]"), '
                           'or --no-video was passed')
        else:
            try:
                train_ds_cam, train_cam_rev = training_set()
                assert train_ds_cam is not None
                total_eps = int(ds_info.get("total_episodes") or n_episodes)
                if train_ds_cam == dataset:
                    n_use = min(max(n_episodes, 2), total_eps)
                    if n_use >= 2:
                        mid = n_use // 2
                        train_eps = list(range(mid))
                        eval_eps = list(range(mid, n_use))
                    else:
                        train_eps = [0]
                        eval_eps = [0]
                    t_ch_raw, t_img_raw = _extract_camera_signatures(
                        train_ds_cam, train_eps, list(train_slot_to_cam.values()), revision=train_cam_rev,
                    )
                    e_ch_raw, e_img_raw = _extract_camera_signatures(
                        dataset, eval_eps, list(eval_slot_to_cam.values()), revision=revision,
                    )
                else:
                    n_use = min(max(n_episodes // 2, 3), total_eps)
                    t_ch_raw, t_img_raw = _extract_camera_signatures(
                        train_ds_cam, list(range(n_use)), list(train_slot_to_cam.values()), revision=train_cam_rev,
                    )
                    e_ch_raw, e_img_raw = _extract_camera_signatures(
                        dataset, list(range(n_use)), list(eval_slot_to_cam.values()), revision=revision,
                    )

                train_ch = {s: t_ch_raw[train_slot_to_cam[s]] for s in camera_slots}
                train_img = {s: t_img_raw[train_slot_to_cam[s]] for s in camera_slots}
                eval_cams = [eval_slot_to_cam[s] for s in camera_slots]
                cam_res = _score_camera_assignment(
                    camera_slots, train_ch, train_img, eval_cams, e_ch_raw, e_img_raw, eval_slot_to_cam,
                )
                cam_res["train_changing"] = {s: round(train_ch[s], 3) for s in camera_slots}
                cam_res["eval_changing"] = {c: round(e_ch_raw[c], 3) for c in eval_cams}
                r.data["camera_check"] = cam_res

                for s in camera_slots:
                    tc = train_slot_to_cam[s]
                    ec = eval_slot_to_cam[s]
                    r.lines.append(
                        f"cameras    {_short_slot(s)}: train={_short_slot(tc)} (changing={train_ch[s]:.2f}) "
                        f"vs now={_short_slot(ec)} (changing={e_ch_raw[ec]:.2f}, "
                        f"mean-img L1={cam_res['img_dist'][s][ec]:.1f})"
                    )

                if cam_res["verdict"] == "swapped":
                    swapped_short = ", ".join(_short_slot(s) for s in cam_res["swapped_slots"])
                    corrected_map = {k: v for k, v in active_map.items() if v not in camera_slots}
                    for s in camera_slots:
                        cam_key = cam_res["best_assign"][s]
                        if cam_key != s:
                            corrected_map[cam_key] = s
                    corr_json = json.dumps(corrected_map)
                    r.data["corrected_rename_map"] = corrected_map
                    r.lines.append(
                        f"cameras    CAMERAS SWAPPED on {swapped_short} "
                        f"(cost {cam_res['curr_cost']:.1f} -> {cam_res['best_cost']:.1f}, "
                        f"per-slot gain {cam_res['per_slot_delta']:.1f})"
                    )
                    r.fixes.append(f"Use --rename_map '{corr_json}'")
                    mismatches.append(f"CAMERAS SWAPPED on {swapped_short}")
                elif cam_res["verdict"] == "ambiguous":
                    close = cam_res["swapped_slots"] or camera_slots
                    swapped_short = ", ".join(_short_slot(s) for s in close)
                    r.lines.append(
                        f"cameras    could not tell: these look alike, and another order fits about as well "
                        f"(cost {cam_res['curr_cost']:.1f}, next best {cam_res['second_cost']:.1f})"
                        if not cam_res["swapped_slots"] else
                        f"cameras    ambiguous on {swapped_short} "
                        f"(cost {cam_res['curr_cost']:.1f} vs {cam_res['best_cost']:.1f}, "
                        f"per-slot gain {cam_res['per_slot_delta']:.1f} is too small to call a swap)"
                    )
                    unknowns.append(
                        f"camera mapping margin on {swapped_short} is too small to tell "
                        f"(cost {cam_res['curr_cost']:.1f} vs "
                        f"{cam_res['best_cost' if cam_res['swapped_slots'] else 'second_cost']:.1f})"
                    )
                else:
                    checked.append("cameras")
                    r.lines.append(
                        f"cameras    OK: current mapping is best "
                        f"(cost {cam_res['curr_cost']:.1f}, next best {cam_res['second_cost']:.1f})"
                    )
            except ModuleNotFoundError:
                raise
            except (FileNotFoundError, OSError, ValueError, KeyError, RuntimeError) as ex:
                r.lines.append(f"cameras    could not compare cameras: {ex}")
                unknowns.append(f"could not compare cameras ({ex})")

    # Final verdict
    if mismatches:
        r.status = "mismatch"
        r.lines.append("verdict    " + "; ".join(mismatches))
    elif unknowns:
        r.status = "unknown"
        r.lines.append("verdict    CANNOT TELL: " + "; ".join(unknowns))
    else:
        what = ", ".join(checked[:-1]) + (" and " if len(checked) > 1 else "") + checked[-1] if checked else "nothing"
        left = [f"{n}, {why}" for n, why in not_checked.items() if n not in checked]
        if len({why for n, why in not_checked.items() if n not in checked}) == 1 < len(left):
            left = [f"{' and '.join(n for n in not_checked if n not in checked)}, {next(iter(not_checked.values()))}"]
        r.status = "ok"
        r.lines.append(f"verdict    OK: {what} match the policy's training setup" + (f" (not checked: {'; '.join(left)})" if left else ""))
    return r
