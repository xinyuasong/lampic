"""Two LeRobot runs: the checkpoint, what it is fed, and how it was trained."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import struct
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .._paths import on_another_computer, stays_below
from ..net import hub_file
from ..setupcheck.lerobot import (
    LeRobotPolicy,
    _load_info_json,
    _norm_task,
    _read_model_json,
    _short_slot,
    closest_task,
    load_tasks,
    open_lerobot_policy,
)
from .row import (
    DIFFERS,
    MISSING,
    NOT_AVAILABLE,
    NOT_COMPARED,
    SAME,
    Row,
    both_sources,
    differing,
    equal,
    fmt,
    fmt_size,
    listed,
    lookup,
)
from .runfile import RunFile

_NO_TRAIN_CONFIG = "not recorded (no train_config.json)"
_UNREAD = "not available"
Stats = dict[str, dict[str, np.ndarray]]        # feature -> mean, std, ... per dimension


# ---- one run

@dataclass
class TaskText:
    source: str = "not provided"
    prompts: list[str] | None = None            # None: the run file doesn't say
    training: list[str] | None = None           # None: could not be read
    why: str = ""


@dataclass
class LeRobotRun:
    name: str
    policy: str
    policy_type: str
    sha: str                                    # Hub commit, "local", or "not available (why)"
    checkpoint_source: str
    weights: dict[str, str] | None              # weight file -> sha256; None: unknown
    train_config: dict[str, Any] | None
    model_config: dict[str, Any]
    stated: dict[str, Any]                      # the run file
    slots: dict[str, str]                       # model input -> camera that feeds it
    others: dict[str, str]                      # the same for what is no picture, where the rename map says so
    rename_map: dict[str, str]
    rename_source: str
    dataset_at: str | None                      # the folder the run file means, or the name on the Hub
    dataset_keys: list[str]                     # empty: not known
    task: TaskText
    processors: list[dict[str, Any]] | None     # None: the checkpoint has no processor files
    processor_source: str
    stats: dict[str, Stats]                     # "" going into the model, "output " coming out of it
    stats_source: str
    train_dataset: str | None
    train_revision: str | None
    camera_strips: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def local(self) -> bool:
        return self.sha == "local"


def _open_policy(name: str, revision: str | None) -> LeRobotPolicy:
    looks_like_a_path = os.path.isabs(name) or name.startswith((".", "~")) or "\\" in name or name.count("/") > 1
    if looks_like_a_path and not os.path.exists(name):
        raise FileNotFoundError(f"policy not found: {name} (there is no such folder)")
    try:
        return open_lerobot_policy(name, revision=revision)
    except FileNotFoundError as ex:
        kinds, e = set(), ex
        while e is not None:
            kinds.add(type(e).__name__)
            e = e.__cause__
        if "GatedRepoError" in kinds:
            raise FileNotFoundError(f"policy is gated on Hugging Face: {name} (accept its terms and run `hf auth login`)"
                                    ) from None
        if "RepositoryNotFoundError" in kinds:
            raise FileNotFoundError(f"policy not found: {name} (check the spelling; if it is private, run `hf auth login` "
                                    f"first)") from None
        raise FileNotFoundError((str(ex) or f"cannot read policy {name}").splitlines()[0]) from None


def _is_weights(name: str) -> bool:
    return (name.endswith((".safetensors", ".bin", ".pt", ".pth", ".ckpt")) and "/" not in name
            and not any(x in name for x in ("normalizer", "optimizer", "scheduler", "training_args", "rng")))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 24):
            h.update(block)
    return h.hexdigest()


def _checkpoint(policy: str, revision: str | None) -> tuple[str, dict[str, str] | None]:
    """Which checkpoint this is: its commit on the Hub, and the fingerprint of its weights."""
    if os.path.isdir(policy):
        return "local", {f.name: _sha256(f) for f in sorted(Path(policy).iterdir()) if _is_weights(f.name)} or None
    from huggingface_hub import HfApi

    why = ""
    for attempt in range(3):    # the Hub can be busy: try again before giving up
        try:
            info = HfApi().model_info(policy, revision=revision, files_metadata=True)
        except Exception as ex:
            why = type(ex).__name__
            if attempt < 2:
                time.sleep(1.0 + attempt)
            continue
        files = {s.rfilename: s.lfs.sha256 for s in info.siblings or [] if s.lfs and _is_weights(s.rfilename)}
        return str(info.sha or f"{_UNREAD} (unknown)"), files or None
    return f"{_UNREAD} ({why})", None


def _processors(policy: str, revision: str | None) -> tuple[list[dict[str, Any]] | None, str, dict[str, list[str]]]:
    """The steps around the model, the files they are written in, and the stats files they name."""
    steps, sources, files = [], [], {}
    for stage, name in (("pre", "policy_preprocessor.json"), ("post", "policy_postprocessor.json")):
        doc = _read_model_json(policy, name, revision=revision)
        if not isinstance(doc, dict):
            continue
        sources.append(name)
        for st in doc.get("steps") or []:
            if not isinstance(st, dict):
                continue
            kind, config = str(st.get("registry_name") or st.get("name") or "step"), dict(st.get("config") or {})
            if kind == "rename_observations_processor":
                config.pop("rename_map", None)          # compared as the camera mapping
            if kind == "device_processor":
                config.pop("device", None)              # where it ran, not what it did
            steps.append({"stage": stage, "name": kind, "config": config})
            state = st.get("state_file")
            if isinstance(state, str) and state.endswith(".safetensors") and "normalizer" in state and stays_below(state):
                files.setdefault(stage, []).append(state)
    return steps if sources else None, ", ".join(sources) or f"{_UNREAD} (no processor JSON)", files


_DTYPES = {"F64": np.float64, "F32": np.float32, "F16": np.float16, "I64": np.int64, "I32": np.int32, "I16": np.int16,
           "I8": np.int8, "U8": np.uint8, "BOOL": np.bool_}


def _read_safetensors(path: Path) -> dict[str, np.ndarray]:
    """The tensors of a .safetensors file as float64, without torch."""
    try:
        size, out = path.stat().st_size, {}
        with open(path, "rb") as f:
            start = 8 + struct.unpack("<Q", f.read(8))[0]
            if start > size:
                raise ValueError("its header is longer than the file")
            header = json.loads(f.read(start - 8))
            for name, info in header.items():
                dtype = info.get("dtype")
                if name == "__metadata__" or dtype not in (*_DTYPES, "BF16"):
                    continue
                a, b = info["data_offsets"]
                if not 0 <= a <= b <= size - start:
                    raise ValueError(f"{name} lies outside the file")
                f.seek(start + a)
                raw = f.read(b - a)
                x = ((np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32) if dtype == "BF16" else
                     np.frombuffer(raw, _DTYPES[dtype]))
                out[name] = x.astype(np.float64).reshape(info["shape"])
        return out
    except (ValueError, KeyError, TypeError, AttributeError, struct.error) as ex:
        raise ValueError(f"cannot read {path}: {ex}") from ex


_STATS = ("mean", "std", "min", "max", "q01", "q10", "q50", "q90", "q99")
_COUNTERS = ("index", "episode_index", "frame_index", "task_index", "timestamp")


def _norm_stats(policy: str, revision: str | None, files: dict[str, list[str]]) -> tuple[dict[str, Stats], str]:
    """The numbers the checkpoint scales its inputs and outputs with. FILES: those its processors name."""
    if not files:
        if os.path.isdir(policy):
            names = os.listdir(policy)
        else:
            from huggingface_hub import HfApi

            try:
                names = HfApi().list_repo_files(policy, repo_type="model", revision=revision)
            except Exception:       # the Hub didn't answer: the row then says it isn't available
                names = []
        for n in sorted(n for n in names if n.endswith(".safetensors") and "normalizer" in n):
            files.setdefault("post" if "postprocessor" in n else "pre", []).append(n)
    out: dict[str, Stats] = {}
    used = []
    for stage, label in (("pre", ""), ("post", "output ")):
        for name in files.get(stage, []):
            path = Path(policy) / name if os.path.isdir(policy) else hub_file(policy, name, "model", revision)
            if path is None or not os.path.isfile(path):
                continue
            used.append(name)
            for key, x in _read_safetensors(Path(path)).items():
                feature, _, stat = key.rpartition(".")
                if feature and stat in _STATS and feature not in _COUNTERS:
                    out.setdefault(label, {}).setdefault(feature, {})[stat] = x
    return out, ", ".join(dict.fromkeys(used)) or f"{_UNREAD} (no normalizer safetensors found)"


def _tasks(run: RunFile, policy: LeRobotPolicy, dataset: str | None) -> TaskText:
    prompt, where = run.get("eval_prompt"), run.path_of("eval_dataset")
    if prompt is not None:
        out = TaskText("stated in run file (eval_prompt)", [prompt])
    elif where:
        out = TaskText(f"eval_dataset ({run.get('eval_dataset')})", load_tasks(where))
    else:
        return TaskText()
    try:
        trained_on, revision = policy.training_set(dataset, run.get("revision"))
        if trained_on:
            out.training = load_tasks(trained_on, revision=revision)
    except (OSError, ValueError, KeyError, RuntimeError) as ex:
        out.training, out.why = None, ": " + (str(ex).splitlines() or [type(ex).__name__])[0]
    return out


def extract_strip(ref, fps: float, n: int = 6) -> dict[str, Any]:
    """N evenly spaced small pictures of a camera, and the share of the picture that changes."""
    import cv2

    from .. import video_decode as vd

    dec = vd.decode(ref, fps)
    if not dec.gray:
        return {"frames": [], "changing": None, "error": f"{_UNREAD} ({listed(dec.errors, 1) or 'no pictures in it'})"}
    changing = None
    if len(dec.gray) >= 4:
        changing = round(float((np.stack(dec.gray).astype(np.float32).std(axis=0) > 8.0).mean()), 3)
    size = vd.picture_size(ref) or (vd.THUMB_W, vd.THUMB_H)
    shape = (vd.THUMB_W, max(1, round(vd.THUMB_W * size[1] / size[0])))
    picks = np.unique(np.linspace(0, len(dec.thumbs) - 1, n).round().astype(int))
    small = (cv2.resize(dec.thumbs[int(i)], shape, interpolation=cv2.INTER_AREA) for i in picks)
    return {"frames": ["data:image/jpeg;base64," + base64.b64encode(vd.jpeg(x, 70)).decode("ascii") for x in small],
            "changing": changing}


def _camera_strips(run: RunFile, slots: dict[str, str], dataset: str | None) -> dict[str, dict[str, Any]]:
    from ..loaders import load
    from ..loaders import resolve as find
    from ..schema import VideoRef

    videos = run.get("videos", {})
    own = {s: videos.get(s) or videos.get(_short_slot(s)) for s in slots}
    recorded, fps = {}, 20.0
    if dataset and not all(own.values()):
        try:
            ds = load(find(dataset, episodes=[0], video=True, revision=run.get("revision")), episodes=[0], video=True)
            if ds.episodes:
                fps = float(ds.fps or ds.episodes[0].fps or fps)
                recorded = {v.key: v for v in ds.episodes[0].videos}
        except Exception:       # the pictures are an extra: without them the settings are still compared
            recorded = {}
    out = {}
    for slot, camera in slots.items():
        if own[slot]:
            path = run.here(own[slot])
            ref, key, origin = VideoRef(slot, "mp4", path=path), os.path.basename(path), "stated in run file (videos)"
        else:
            ref, key, origin = recorded.get(camera), camera, f"{dataset} ep 0 -> {camera}"
        if ref is None:
            out[slot] = {"frames": [], "changing": None, "source_key": key, "error": f"{_UNREAD} (no video file)"}
            continue
        try:
            strip = extract_strip(ref, fps)
        except (OSError, ValueError, RuntimeError, ModuleNotFoundError) as ex:
            strip = {"frames": [], "changing": None, "error": f"{_UNREAD} ({ex})"}
        out[slot] = {**strip, "source_key": key, "source_origin": origin}
    return out


def _feeds(rename: dict[str, str], columns: list[str]) -> dict[str, str]:
    """Model input -> the column that feeds it. A map can name several for one input (it serves more than one dataset): the
    one that the dataset has counts, and their order says nothing."""
    named: dict[str, list[str]] = {}
    for column, slot in rename.items():
        named.setdefault(slot, []).append(column)
    return {slot: " or ".join(sorted([c for c in cs if c in columns] or cs)) for slot, cs in named.items()}


def resolve(run: RunFile) -> LeRobotRun:
    name, revision = run.path_of("policy"), run.get("policy_revision")
    policy = _open_policy(name, revision)
    sha, weights = _checkpoint(name, revision)
    dataset = run.path_of("dataset")
    if not dataset and policy.train_dataset_id and not on_another_computer(policy.train_dataset_id):
        dataset = run.here(policy.train_dataset_id)
    keys: list[str] = []
    if run.get("dataset"):
        info = _load_info_json(dataset, revision=run.get("revision"))
        keys = sorted(k for k in info.get("features") or {} if k.startswith("observation."))
    rename = run.get("rename_map", policy.embedded_rename_map)
    columns = keys
    if dataset and not keys and len(set(rename.values())) < len(rename):    # which of two columns does its training set have?
        with suppress(OSError, ValueError, KeyError, RuntimeError, AttributeError):     # it may be gone from this computer
            columns = list(_load_info_json(dataset, revision=run.get("revision")).get("features") or {})
    feeds = _feeds(rename, columns)
    slots = {s: feeds.get(s, s) for s, v in sorted(policy.input_features.items())
             if (isinstance(v, dict) and v.get("type") == "VISUAL") or s.startswith("observation.images.")}
    others = {slot: column for slot, column in sorted(feeds.items()) if slot not in slots and slot != column}
    steps, step_source, files = _processors(name, revision)
    stats, stats_source = _norm_stats(name, revision, files)
    train, model = (_read_model_json(name, f, revision=revision) for f in ("train_config.json", "config.json"))
    return LeRobotRun(
        name=run.get("name") or name, policy=name, policy_type=policy.policy_type, sha=sha,
        checkpoint_source=f"{name}/config.json" if sha == "local" else f"HF model_info + {name}/config.json", weights=weights,
        train_config=train if isinstance(train, dict) else None, model_config=model if isinstance(model, dict) else {},
        stated=run.stated, slots=slots, others=others, rename_map=rename,
        rename_source="stated in run file (rename_map)" if "rename_map" in run.stated else f"{name}/policy_preprocessor.json",
        dataset_at=run.identity("dataset"), dataset_keys=keys, task=_tasks(run, policy, dataset), processors=steps, processor_source=step_source, stats=stats,
        stats_source=stats_source, train_dataset=policy.train_dataset_id, train_revision=policy.train_dataset_revision,
        camera_strips=_camera_strips(run, slots, dataset))


# ---- what the model is and what it is fed

def _checkpoint_row(g: LeRobotRun, b: LeRobotRun) -> Row:
    def text(r: LeRobotRun) -> str:
        which = r.sha if r.sha.startswith(_UNREAD) else r.sha[:10]
        if r.local:
            which += f", weights {next(iter(r.weights.values()))[:10]}" if r.weights else ", no weights file"
        return f"{r.policy} @ {which} ({r.policy_type})"

    def started_from(r: LeRobotRun) -> Any:
        x = lookup(r.train_config, "policy.pretrained_path")
        return r.model_config.get("pretrained_path") if x is MISSING else x

    one_name = (os.path.realpath(g.policy) == os.path.realpath(b.policy)) if g.local and b.local else g.policy == b.policy
    if g.policy_type != b.policy_type:
        status = DIFFERS
    elif one_name and any(r.sha.startswith(_UNREAD) for r in (g, b)):
        status = NOT_AVAILABLE
    elif one_name and g.sha == b.sha:
        status = SAME
    elif g.weights and b.weights:
        status = SAME if g.weights == b.weights else DIFFERS
    elif g.local or b.local:
        status = DIFFERS if g.local and b.local and started_from(g) != started_from(b) else NOT_COMPARED
    else:
        status = DIFFERS
    same_weights = " (the same weights)" if status == SAME and not (one_name and g.sha == b.sha) else ""
    at = "" if g.local else f" (revision {g.sha[:10]})"
    return Row("Checkpoint", text(g), text(b) + same_weights, status, both_sources(g.checkpoint_source, b.checkpoint_source),
               f"Point the bad run at {g.policy}{at}." if status == DIFFERS else None)


def _camera_row(g: LeRobotRun, b: LeRobotRun) -> Row:
    slots = sorted({*g.slots, *b.slots})

    def text(r: LeRobotRun) -> str:
        def feed(slot: str) -> str:
            camera = r.slots.get(slot, "(missing)")
            absent = r.dataset_keys and slot in r.slots and camera not in r.dataset_keys
            return f"{_short_slot(slot)} <- {_short_slot(camera)}" + (" (not in the dataset)" if absent else "")
        return ", ".join(map(feed, slots)) or "none"

    same = g.slots == b.slots
    return Row("Camera mapping", text(g), text(b), SAME if same else DIFFERS, both_sources(g.rename_source, b.rename_source),
               None if same else f"Use --rename_map '{json.dumps(g.rename_map)}'")


def _other_input_row(g: LeRobotRun, b: LeRobotRun) -> Row | None:
    if not g.others and not b.others:
        return None
    slots = sorted({*g.others, *b.others})
    good, bad = (", ".join(f"{s} <- {r.others.get(s, s)}" for s in slots) for r in (g, b))
    same = g.others == b.others
    return Row("Other inputs", good, bad, SAME if same else DIFFERS, both_sources(g.rename_source, b.rename_source),
               None if same else f"Use --rename_map '{json.dumps(g.rename_map)}'")


def _input_dataset_row(g: LeRobotRun, b: LeRobotRun) -> Row | None:
    sides = [(r.stated.get("dataset"), r.stated.get("revision")) for r in (g, b)]
    if not any(name for name, _ in sides):
        return None
    where = [r.dataset_at if name else None for r, (name, _) in zip((g, b), sides, strict=True)]
    one_name = sides[0][0] == sides[1][0] and where[0] != where[1]      # two folders: say which
    good, bad = (f"{at if one_name else n}" + (f" @ {rev}" if rev else "") if n else "not stated"
                 for (n, rev), at in zip(sides, where, strict=True))
    status = (NOT_COMPARED if not all(where) else
              SAME if where[0] == where[1] and sides[0][1] == sides[1][1] else DIFFERS)
    return Row("Input dataset", good, bad, status, "stated in run file",
               f"Feed the bad run from {good}." if status == DIFFERS else None)


def _task_row(g: LeRobotRun, b: LeRobotRun) -> Row:
    sides = [r.task.prompts for r in (g, b)]
    if sides == [None, None]:
        none = f"{_UNREAD} (no eval_prompt or eval_dataset)"
        return Row("Task text", none, none, NOT_AVAILABLE, "not provided", counts=False)
    (good, bad) = ([p.strip() for p in s or []] for s in sides)
    only_good, only_bad = [p for p in good if p not in bad], [p for p in bad if p not in good]

    def text(r: LeRobotRun, prompts: list[str], first: list[str]) -> str:
        if r.task.prompts is None:
            return f"{_UNREAD} (not provided)"
        known = None if r.task.training is None else {_norm_task(t): t for t in r.task.training}

        def one(p: str) -> str:
            if known is None:
                return f"{p!r} (training tasks not read{r.task.why})"
            if _norm_task(p) in known:
                return f"{p!r} (matches training task {known[_norm_task(p)]!r})"
            near = f", closest training task: {closest_task(p, r.task.training)[0]!r}" if known else ""
            return f"{p!r} (not in training tasks{near})"
        order = first + [p for p in prompts if p not in first]
        return listed([one(p) for p in order[:3]] + order[3:], 3, "; ")

    status = NOT_COMPARED if None in sides else DIFFERS if only_good or only_bad else SAME
    to_test = None
    if status == DIFFERS:
        to_test = (f"Send {only_good[0]!r} instead of {only_bad[0]!r}" if only_good and only_bad else
                   f"Send {only_good[0]!r} too" if only_good else f"Leave out {only_bad[0]!r}")
    return Row("Task text", text(g, good, only_good), text(b, bad, only_bad), status, both_sources(g.task.source, b.task.source),
               to_test)


def _processor_row(g: LeRobotRun, b: LeRobotRun) -> Row:
    def text(steps: list[dict[str, Any]] | None) -> str:
        if steps is None:
            return f"{_UNREAD} (no processor JSON)"
        return " -> ".join(f"{s['stage']}:{s['name']}" for s in steps) or "none"

    def named(steps: list[dict[str, Any]]) -> dict[str, dict]:
        return {f"{i}:{s['stage']}:{s['name']}": s["config"] for i, s in enumerate(steps)}

    source = both_sources(g.processor_source, b.processor_source)
    good, bad = text(g.processors), text(b.processors)
    if g.processors is None or b.processors is None:
        both = g.processors is b.processors
        return Row("Processors", good, bad, NOT_AVAILABLE if both else NOT_COMPARED, source)
    if g.processors == b.processors:
        return Row("Processors", good, bad, SAME, source)
    if good == bad:             # the same steps, set differently: show what is set differently
        found = [(k.partition(":")[2], x, y) for k, x, y in differing(named(g.processors), named(b.processors))]
        good, bad = (listed([f"{f[0]}={fmt(f[side])}" for f in found]) for side in (1, 2))
    return Row("Processors", good, bad, DIFFERS, source,
               "Match the preprocessor and postprocessor steps to the good run's checkpoint.")


_USED_BY = {"IDENTITY": (), "MEAN_STD": ("mean", "std"), "MIN_MAX": ("min", "max"), "QUANTILES": ("q01", "q99"),
            "QUANTILE10": ("q10", "q90")}


def _scaled_with(feature: str, *runs: LeRobotRun) -> set[str]:
    """The stats that the processors of these runs scale FEATURE with. The files often hold more: other versions of
    LeRobot write more of them."""
    out: set[str] = set()
    known = False
    for config in (st["config"] for r in runs for st in r.processors or []):
        features, modes = config.get("features"), config.get("norm_map")
        if isinstance(features, dict) and isinstance(modes, dict) and isinstance(features.get(feature), dict):
            known = True
            out.update(_USED_BY.get(str(modes.get(features[feature].get("type"), "IDENTITY")), _STATS))
    return out if known else {"mean", "std", "min", "max"}


def _stats_differ(g: dict[str, np.ndarray], b: dict[str, np.ndarray], used: set[str]) -> tuple[str, str] | None:
    """Where two sets of stats of one feature are furthest apart, for the good and the bad run. None: nowhere.
    USED: those that must be there on both sides."""
    if missing := sorted((g.keys() ^ b.keys()) & used):
        return tuple(f"{'has' if missing[0] in side else 'has no'} {missing[0]}" for side in (g, b))
    worst = (0.0, "", "")
    for stat in sorted(g.keys() & b.keys()):
        x, y = np.atleast_1d(g[stat]), np.atleast_1d(b[stat])
        if x.shape != y.shape:
            return f"{stat} has shape {list(x.shape)}", f"{stat} has shape {list(y.shape)}"
        size = np.maximum(np.abs(x), np.abs(y))
        if (std := g.get("std")) is not None and np.shape(std) == x.shape:
            size = np.maximum(size, np.abs(std))        # a mean near 0 is judged against the spread
        gap = np.where((x == y) | (np.isnan(x) & np.isnan(y)), 0.0, np.abs(x - y))
        gap = np.where(np.isnan(gap), np.inf, gap)
        gap = np.where(np.isfinite(gap) & (gap <= 1e-5 * size), 0.0, gap)
        if gap.size and gap.max() > worst[0]:
            i = np.unravel_index(int(gap.argmax()), gap.shape)
            at = f"{stat}[{', '.join(map(str, i))}]"
            worst = (float(gap.max()), f"{at}={x[i]:.4g}", f"{at}={y[i]:.4g} (max abs diff {gap.max():.4g})")
    return worst[1:] if worst[0] else None


def _stats_row(g: LeRobotRun, b: LeRobotRun) -> Row:
    source = both_sources(g.stats_source, b.stats_source)

    def features(r: LeRobotRun) -> str:
        return ", ".join(sorted({f for side in r.stats.values() for f in side})) or r.stats_source

    if not g.stats or not b.stats:
        return Row("Normalization stats", features(g), features(b), NOT_COMPARED if g.stats or b.stats else NOT_AVAILABLE, source)
    good, bad = [], []
    for label in sorted(g.stats.keys() ^ b.stats.keys()):
        what = "stats for the model's output" if label else "stats for the model's input"
        for side, r in ((good, g), (bad, b)):
            side.append(what if label in r.stats else f"no {what}")
    one_sided = len(good) if g.processors is None or b.processors is None else 0      # an older checkpoint keeps them elsewhere
    for label in sorted(g.stats.keys() & b.stats.keys()):
        x, y = g.stats[label], b.stats[label]
        for f in sorted({*x, *y}):
            at = _stats_differ(x[f], y[f], _scaled_with(f, g, b)) if f in x and f in y else ("has stats" if f in x else "no stats",
                                                                     "has stats" if f in y else "no stats")
            if at and not (label and f"{f} {at[1]}" in bad):        # the output side often repeats the input side
                good.append(f"{label}{f} {at[0]}")
                bad.append(f"{label}{f} {at[1]}")
    if not good:
        return Row("Normalization stats", features(g), features(b), SAME, source)
    if len(good) == one_sided:          # and what both have is the same
        return Row("Normalization stats", listed(good), listed(bad), NOT_COMPARED, source)
    return Row("Normalization stats", listed(good, sep="; "), listed(bad, sep="; "), DIFFERS, source,
               "Load the good run's normalizer safetensors / stats.json.")


def _train_dataset_row(g: LeRobotRun, b: LeRobotRun) -> Row:
    def text(r: LeRobotRun) -> str:
        return (r.train_dataset + (f" @ {r.train_revision}" if r.train_revision else "") if r.train_dataset
                else f"{_UNREAD} (no train_config.json)")

    def source(r: LeRobotRun) -> str:
        return f"{r.policy}/train_config.json" if r.train_dataset else text(r)

    status = (NOT_COMPARED if not g.train_dataset or not b.train_dataset else
              SAME if (g.train_dataset, g.train_revision) == (b.train_dataset, b.train_revision) else DIFFERS)
    return Row("Training dataset", text(g), text(b), status, both_sources(source(g), source(b)),
               f"Use a checkpoint trained on {text(g)}." if status == DIFFERS else None)


# ---- how it was trained and evaluated

@dataclass(frozen=True)
class Part:
    """One value of a setting. FILE: "train" (train_config.json), "model" (config.json) or "run" (the run file)."""
    file: str
    key: str
    label: str = ""
    show: Callable[[Any], str] = fmt

    @property
    def name(self) -> str:
        return self.label or self.key.rpartition(".")[2]

    def of(self, r: LeRobotRun) -> Any:
        return lookup({"train": r.train_config, "model": r.model_config, "run": r.stated}[self.file], self.key)


def _train(prefix: str, *names: str) -> tuple[Part, ...]:
    return tuple(Part("train", f"{prefix}{n}") for n in names)


SETTINGS: dict[str, tuple[Part, ...]] = {
    "Image size": (Part("train", "policy.resize_imgs_with_padding", "train", fmt_size),
                   Part("run", "eval_image_size", "eval", fmt_size)),
    "Batch size": _train("", "batch_size"),
    "GPU count": (Part("run", "gpus"),),
    "Training steps": _train("", "steps"),
    "Chunk size / n_action_steps": (Part("train", "policy.chunk_size"),
                                    Part("train", "policy.n_action_steps", "train n_action_steps"),
                                    Part("model", "n_action_steps", "inference n_action_steps"),
                                    Part("run", "eval_n_action_steps")),
    "Learning rate and schedule": (_train("optimizer.", "type", "lr", "weight_decay", "grad_clip_norm", "betas", "eps")
                                   + (Part("train", "scheduler.type", "schedule"),)
                                   + _train("scheduler.", "num_warmup_steps", "num_decay_steps", "peak_lr", "decay_lr")),
    "Seed": _train("", "seed"),
    "Dataset episodes and image transforms": (_train("dataset.", "episodes")
                                              + (Part("train", "dataset.image_transforms.enable", "image_transforms"),)
                                              + _train("dataset.", "use_imagenet_stats", "video_backend")),
    "Eval harness": (Part("run", "eval_harness"),),
    "Eval episodes": _train("eval.", "n_episodes", "batch_size", "use_async_envs"),
    "Env type / task": _train("env.", "type", "task", "fps"),
}
_FILE_NAMES = {"train": "train_config.json: {}", "model": "config.json: {}", "run": "stated in run file ({})"}
_COMPARED = {p.key for parts in SETTINGS.values() for p in parts if p.file == "train"} | {"dataset.repo_id", "dataset.revision"}
# The policy keeps its own copy of what the optimizer and the schedule are built from.
_COPY_OF = {"policy.optimizer_lr": "optimizer.lr", "policy.optimizer_betas": "optimizer.betas",
            "policy.optimizer_eps": "optimizer.eps", "policy.optimizer_weight_decay": "optimizer.weight_decay",
            "policy.optimizer_grad_clip_norm": "optimizer.grad_clip_norm",
            "policy.scheduler_warmup_steps": "scheduler.num_warmup_steps",
            "policy.scheduler_decay_steps": "scheduler.num_decay_steps", "policy.scheduler_decay_lr": "scheduler.decay_lr"}
_SHOWN_AS = {"rename_map": {"Camera mapping", "Other inputs"}, "policy.normalization_mapping": {"Processors"}}
_WHOLE = ("rename_map", "policy.input_features", "policy.output_features", "policy.normalization_mapping",
          "dataset.image_transforms.tfs", "env.features", "env.features_map")
_BOOKKEEPING = {"output_dir", "job_name", "dataset.root", "checkpoint_path", "log_freq", "save_freq", "device", "wandb",
                "trackio", "job", "policy.device", "policy.repo_id", "policy.push_to_hub", "policy.private", "policy.tags",
                "policy.license"}


def _is_bookkeeping(key: str) -> bool:
    return any(key == k or key.startswith(k + ".") for k in _BOOKKEEPING)


def _setting_row(setting: str, parts: tuple[Part, ...], g: LeRobotRun, b: LeRobotRun) -> Row:
    values = [(p, p.of(g), p.of(b)) for p in parts]
    known = [(p, x, y) for p, x, y in values if x is not MISSING or y is not MISSING]
    changed = [(p, x) for p, x, y in known if x is not MISSING and y is not MISSING and not equal(x, y)]
    one_sided = any(x is MISSING or y is MISSING for _, x, y in known)
    status = DIFFERS if changed else SAME if known and not one_sided else NOT_COMPARED
    from_training = any(p.file == "train" for p in parts)

    def text(r: LeRobotRun, side: int) -> str:
        no_file = from_training and r.train_config is None
        shown = [(v[0].name, v[0].show(v[side])) for v in known if not (no_file and v[0].file == "train")]
        out = shown[0][1] if len(parts) == 1 and shown else ", ".join(f"{n}={v}" for n, v in shown)
        return ", ".join(x for x in (_NO_TRAIN_CONFIG if no_file else "", out) if x) or "not recorded"

    files = {f: [p.key for p, *_ in values if p.file == f] for f in _FILE_NAMES}
    if not any(p.file == "run" for p, *_ in known) and len(parts) > 1:
        files["run"] = []       # the run file could say it, but neither does
    source = "; ".join(how.format(", ".join(files[f])) for f, how in _FILE_NAMES.items() if files[f])

    def back(p: Part, x: Any) -> str:
        parent = p.key.rpartition(".")[0]
        if x is None and p.file == "train" and parent and lookup(g.train_config, parent) is None:
            return f"{parent} none"         # no env or no schedule at all
        return f"{p.key} {p.show(x)}" + (" in config.json" if p.file == "model" else "")

    to_test = "rerun the bad setup with " + ", ".join(dict.fromkeys(back(p, x) for p, x in changed))
    missed = from_training and (g.train_config is None or b.train_config is None)
    return Row(setting, text(g, 1), text(b, 2), status, source, to_test if changed else None, "training_eval",
               counts=bool(known) or missed)


def _effective_batch(row: Row, g: LeRobotRun, b: LeRobotRun) -> None:
    """What one training step sees is the batch size times the number of GPUs."""
    sizes = [(lookup(r.train_config, "batch_size"), r.stated.get("gpus")) for r in (g, b)]
    said = [f"{n}x{fmt(k)} = {fmt(n * k)}" if isinstance(n, int) and k else None for n, k in sizes]
    row.good, row.bad = (f"{t} (effective batch: {s})" if s else t for t, s in zip((row.good, row.bad), said, strict=True))
    if any(said):
        row.source += "; stated in run file (gpus)"
    if not all(said):
        return
    (n, k), (m, j) = sizes
    if n * k == m * j and n != m:
        note = f"same effective batch ({fmt(n * k)})"
        row.bad += f", {note}"
        row.to_test = f"{row.to_test} ({note}: {n}x{fmt(k)} vs {m}x{fmt(j)})"
    elif n * k != m * j and row.status == SAME:
        row.status, row.to_test = DIFFERS, f"rerun the bad setup with an effective batch of {fmt(n * k)}"


def _other_rows(g: LeRobotRun, b: LeRobotRun, shown: set[str]) -> tuple[list[Row], list[dict[str, str]]]:
    """Everything else in the two train_config.json and config.json files that differs. SHOWN: the settings that
    already differ in a row of their own."""
    rows, bookkeeping, one_sided = [], [], []
    pairs: dict[str, tuple[Any, Any]] = {}
    found = []
    if g.train_config is not None and b.train_config is not None:
        pairs = {k: (x, y) for k, x, y in differing(g.train_config, b.train_config, _WHOLE)}
        found = [("train_config.json", k, k, *v) for k, v in pairs.items()]
    whole = tuple(k.removeprefix("policy.") for k in _WHOLE)
    found += [("config.json", k, f"policy.{k}", x, y) for k, x, y in differing(g.model_config, b.model_config, whole)
              if k not in ("type", "n_action_steps")]

    def same_as(key: str, x: Any, y: Any) -> bool:
        return key in pairs and equal(x, pairs[key][0]) and equal(y, pairs[key][1])

    def told(full: str, x: Any, y: Any) -> bool:
        if not _SHOWN_AS.get(full, set()) & shown:
            return False
        if full != "rename_map":
            return True
        # the rows show what feeds the model in these runs. The training can have used another camera
        x, y = (_feeds(v if isinstance(v, dict) else {}, []) for v in (x, y))
        ran = [{**r.slots, **r.others} for r in (g, b)]
        return all((x.get(s, s), y.get(s, s)) == tuple(r.get(s, s) for r in ran)
                   for s in {*x, *y} if x.get(s, s) != y.get(s, s))

    for file, key, full, x, y in found:
        if _is_bookkeeping(full):
            if file == "train_config.json":
                bookkeeping.append({"setting": key, "good": fmt(x), "bad": fmt(y), "source": f"{file}: {key}"})
        elif ((file == "config.json" and same_as(full, x, y)) or same_as(_COPY_OF.get(full, ""), x, y)
              or told(full, x, y)):
            continue
        elif x is MISSING or y is MISSING:
            one_sided.append((key if file == "train_config.json" else f"config.json: {key}", x, y))
        elif file == "train_config.json" and (key in _COMPARED or any(c.startswith(key + ".") for c in _COMPARED)):
            continue
        else:
            rows.append(Row(key if file == "train_config.json" else f"{key} (config.json)", fmt(x), fmt(y), DIFFERS,
                            f"{file}: {key}", f"rerun the bad setup with {key} {fmt(x)}"
                            + ("" if file == "train_config.json" else " in config.json"), "other_train_config"))
    if one_sided:
        good, bad = (listed([f"{f[0]}={fmt(f[side])}" for f in one_sided if f[side] is not MISSING], 30) or "none"
                     for side in (1, 2))
        rows.append(Row("Settings only one run records", good, bad, NOT_COMPARED,
                        "train_config.json, config.json (another policy, or another version of LeRobot)", None,
                        "other_train_config", counts=False))
    return rows, bookkeeping


def compare(good: LeRobotRun, bad: LeRobotRun) -> tuple[list[Row], list[dict[str, str]]]:
    """The rows, and the differences that say nothing about the policy (paths, logging)."""
    core = (_checkpoint_row, _camera_row, _other_input_row, _input_dataset_row, _task_row, _processor_row, _stats_row, _train_dataset_row)
    rows = [row for make in core if (row := make(good, bad))]
    for setting, parts in SETTINGS.items():
        rows.append(_setting_row(setting, parts, good, bad))
        if setting == "Batch size":
            _effective_batch(rows[-1], good, bad)
    other, bookkeeping = _other_rows(good, bad, {r.setting for r in rows if r.status == DIFFERS})
    return rows + other, bookkeeping
