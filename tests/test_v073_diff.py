"""diff-runs: every setting that differs is shown, and a setting nobody could compare is never called the same."""
import copy
import json
import shutil

import numpy as np
import pytest
import synth
import test_setup_check as ov
import test_wpD as wp

import lampic.loaders
from lampic.cli import main
from lampic.diff_runs import diff_runs

libero_like = ov.libero_like

TRAIN = {
    "batch_size": 32, "steps": 20000, "seed": 1000, "output_dir": "/tmp/run",
    "dataset": {"repo_id": "demo/ds", "revision": "abc1234", "episodes": None, "use_imagenet_stats": False,
                "video_backend": "torchcodec",
                "image_transforms": {"enable": True, "tfs": {"brightness": {"weight": 1.0, "kwargs": {"brightness": [0.8, 1.2]}}}}},
    "policy": {"type": "smolvla", "chunk_size": 50, "n_action_steps": 50, "n_obs_steps": 1, "resize_imgs_with_padding": [512, 512],
               "normalization_mapping": {"ACTION": "MEAN_STD", "STATE": "MEAN_STD"},
               "optimizer_lr": 1e-4, "optimizer_eps": 1e-8, "crop_shape": [84, 84]},
    "optimizer": {"type": "adamw", "lr": 1e-4, "weight_decay": 1e-10, "grad_clip_norm": 10.0, "betas": [0.9, 0.95], "eps": 1e-8},
    "scheduler": {"type": "cosine_decay_with_warmup", "num_warmup_steps": 1000, "num_decay_steps": 20000, "peak_lr": 1e-4,
                  "decay_lr": 2.5e-6},
    "eval": {"n_episodes": 50, "batch_size": 50, "use_async_envs": False},
    "env": None,
}


class Pair:
    """Two runs that are the same until a test changes one of them."""

    def __init__(self, tmp_path):
        self.root = tmp_path
        self.ds = wp._make_lerobot_dataset(tmp_path / "ds")
        self.good, self.bad = (wp._make_lerobot_policy(tmp_path / n) for n in ("good", "bad"))
        self.good_run, self.bad_run = ({"name": n, "stack": "lerobot", "policy": str(tmp_path / n), "dataset": str(self.ds)}
                                       for n in ("good", "bad"))
        self.train(self.good), self.train(self.bad)
        for p in (self.good, self.bad):
            (p / "model.safetensors").write_bytes(b"w" * 100)

    def train(self, policy, **changes):
        tc = copy.deepcopy(TRAIN)
        for key, value in changes.items():
            *parents, last = key.split("__")
            at = tc
            for k in parents:
                at = at[k]
            if value is ...:
                del at[last]
            else:
                at[last] = value
        (policy / "train_config.json").write_text(json.dumps(tc), encoding="utf-8")

    def config(self, policy, **changes):
        p = policy / "config.json"
        p.write_text(json.dumps({**json.loads(p.read_text()), **changes}), encoding="utf-8")

    def diff(self):
        for name, run in (("g", self.good_run), ("b", self.bad_run)):
            (self.root / f"{name}.json").write_text(json.dumps(run), encoding="utf-8")
        self.doc, self.rc = diff_runs(str(self.root / "g.json"), str(self.root / "b.json"), str(self.root / "out"))
        self.html, _ = wp._assert_clean_report(self.root / "out")
        self.rows = {r["setting"]: r for r in self.doc["rows"]}
        return self.doc

    def cli(self, *extra):
        self.diff()
        return main(["diff-runs", str(self.root / "g.json"), str(self.root / "b.json"), "--out", str(self.root / "out"), *extra])


@pytest.fixture
def pair(tmp_path):
    return Pair(tmp_path)


def test_two_copies_of_one_run_have_no_difference(pair):
    assert pair.diff()["differences"] == [] and pair.rc == 0
    assert pair.rows["Checkpoint"]["status"] == "same"


# ---- nothing that differs is left out

@pytest.mark.parametrize("key, value, shown", [
    ("policy__n_obs_steps", 2, "policy.n_obs_steps"),
    ("optimizer__eps", 1e-6, "optimizer.eps"),
    ("policy__optimizer_eps", 1e-6, "policy.optimizer_eps"),
    ("policy__optimizer_lr", 5e-5, "policy.optimizer_lr"),
    ("policy__crop_shape", [96, 96], "policy.crop_shape"),
    ("policy__normalization_mapping", {"ACTION": "MIN_MAX", "STATE": "MEAN_STD"}, "policy.normalization_mapping"),
    ("dataset__image_transforms__tfs", {"brightness": {"weight": 1.0, "kwargs": {"brightness": [0.2, 1.8]}}},
     "dataset.image_transforms.tfs"),
])
def test_any_training_setting_that_differs_is_shown(pair, key, value, shown):
    pair.train(pair.bad, **{key: value})
    pair.diff()
    assert pair.rc == 1 and len(pair.doc["differences"]) == 1
    row = pair.rows[pair.doc["differences"][0]]
    assert shown in row["setting"] + row["source"] and row["good"] != row["bad"]


def test_a_value_the_policy_and_the_optimizer_repeat_counts_once(pair):
    pair.train(pair.bad, optimizer__lr=5e-5, policy__optimizer_lr=5e-5)
    assert pair.diff()["differences"] == ["Learning rate and schedule"]
    assert "optimizer.lr 0.0001" in pair.rows["Learning rate and schedule"]["to_test"]


def test_the_rerun_names_the_setting_that_differs(pair):
    pair.train(pair.bad, eval__n_episodes=10)
    pair.diff()
    test = pair.rows["Eval episodes"]["to_test"]
    assert "eval.n_episodes 50" in test and "use_async_envs" not in test


def test_an_edited_config_json_is_shown(pair):
    pair.config(pair.good, num_steps=10)
    pair.config(pair.bad, num_steps=4)
    pair.diff()
    assert pair.rc == 1 and any("num_steps" in d for d in pair.doc["differences"])


def test_two_input_datasets_are_shown(pair):
    other = shutil.copytree(pair.ds, pair.root / "ds2")
    pair.bad_run["dataset"] = str(other)
    assert pair.diff()["differences"] == ["Input dataset"]


def test_settings_only_one_version_of_lerobot_records_are_one_line(pair):
    pair.train(pair.bad, streaming_a=1, streaming_b=True, streaming_c="x")
    pair.diff()
    assert pair.doc["differences"] == []
    row = pair.rows["Settings only one run records"]
    assert row["status"] == "not compared" and all(k in row["bad"] for k in ("streaming_a", "streaming_b", "streaming_c"))


def test_an_env_on_one_side_is_one_difference(pair):
    pair.train(pair.bad, env={"type": "libero", "task": "libero_10", "fps": 20, "features": {"action": {"shape": [7]}}})
    assert pair.diff()["differences"] == ["Env type / task"]
    assert pair.rows["Env type / task"]["to_test"] == "rerun the bad setup with env none"


def test_a_processor_setting_that_differs_is_readable_in_the_row(pair):
    p = pair.bad / "policy_preprocessor.json"
    doc = json.loads(p.read_text())
    doc["steps"][1]["config"].update(a=1, b=2, c=3, tokenizer_name="other")
    p.write_text(json.dumps(doc))
    q = pair.good / "policy_preprocessor.json"
    doc["steps"][1]["config"]["tokenizer_name"] = "one"
    q.write_text(json.dumps(doc))
    assert pair.diff()["differences"] == ["Processors"]
    assert "tokenizer_name" in pair.rows["Processors"]["bad"] and "other" in pair.rows["Processors"]["bad"]
    assert "one" in pair.rows["Processors"]["good"]


def test_another_device_is_not_another_setting(pair):
    for policy, device in ((pair.good, "cuda"), (pair.bad, "mps")):
        p = policy / "policy_preprocessor.json"
        doc = json.loads(p.read_text())
        doc["steps"].append({"registry_name": "device_processor", "config": {"device": device, "float_dtype": None}})
        p.write_text(json.dumps(doc))
    assert pair.diff()["differences"] == []


def test_the_stats_that_turn_the_models_output_into_commands_are_compared(pair):
    for policy, std in ((pair.good, 1.0), (pair.bad, 2.0)):
        name = "policy_postprocessor_step_0_unnormalizer_processor.safetensors"
        wp._write_safetensors(policy / name, {"action.mean": np.zeros(4), "action.std": np.full(4, std)})
        (policy / "policy_postprocessor.json").write_text(json.dumps(
            {"steps": [{"registry_name": "unnormalizer_processor", "config": {}, "state_file": name}]}))
        p = policy / "policy_preprocessor.json"
        doc = json.loads(p.read_text())
        doc["steps"][1]["state_file"] = "policy_preprocessor_step_1_normalizer_processor.safetensors"
        p.write_text(json.dumps(doc))
    assert pair.diff()["differences"] == ["Normalization stats"]
    assert "std" in pair.rows["Normalization stats"]["bad"]


def test_stats_of_very_small_numbers_are_compared_and_rounding_is_not_a_difference(pair):
    name = "policy_preprocessor_step_1_normalizer_processor.safetensors"
    for policy, std in ((pair.good, 3e-7), (pair.bad, 5e-7)):
        wp._write_safetensors(policy / name, {"action.mean": np.zeros(4), "action.std": np.full(4, std)})
    assert pair.diff()["differences"] == ["Normalization stats"]
    for policy, x in ((pair.good, 100.0), (pair.bad, 100.00001)):
        wp._write_safetensors(policy / name, {"action.mean": np.full(4, x), "action.std": np.ones(4)})
    assert pair.diff()["differences"] == []


def test_task_text_beyond_the_third_and_its_punctuation_are_compared(pair):
    pair.good_run["eval_prompt"], pair.bad_run["eval_prompt"] = "Open the drawer", "open the drawer."
    assert pair.diff()["differences"] == ["Task text"]


def test_a_task_that_differs_is_shown_however_far_down_the_list(pair):
    import pyarrow as pa
    import pyarrow.parquet as pq
    for run, last in ((pair.good_run, "stack the cups"), (pair.bad_run, "stack the plates")):
        d = wp._make_lerobot_dataset(pair.root / run["name"] / "eval_ds")
        pq.write_table(pa.table({"task": ["a", "b", "c", "d", last]}), d / "meta" / "tasks.parquet")
        run["eval_dataset"] = str(d)
    pair.diff()
    row = pair.rows["Task text"]
    assert "stack the cups" in row["good"] and "stack the plates" in row["bad"]
    assert "'stack the cups' instead of 'stack the plates'" in row["to_test"]


# ---- what could not be compared is not called the same, or a difference

def test_local_checkpoints_are_compared_by_their_weights(pair):
    (pair.bad / "model.safetensors").write_bytes(b"x" * 100)
    assert pair.diff()["differences"] == ["Checkpoint"]
    for p in (pair.good, pair.bad):
        (p / "model.safetensors").unlink()
    pair.diff()
    assert pair.rows["Checkpoint"]["status"] == "not compared" and pair.rc == 0


def test_a_downloaded_copy_of_a_hub_checkpoint_is_the_same(pair, monkeypatch):
    import hashlib
    from types import SimpleNamespace as NS

    import huggingface_hub

    import lampic.setupcheck.lerobot as lr
    sha = hashlib.sha256(b"w" * 100).hexdigest()
    info = NS(sha="f" * 40, siblings=[NS(rfilename="model.safetensors", lfs=NS(sha256=sha)), NS(rfilename="README.md", lfs=None)])
    monkeypatch.setattr(huggingface_hub.HfApi, "model_info", lambda self, *a, **k: info)

    def fetch(repo, name, kind, revision=None):
        f = pair.good / name
        return str(f) if f.is_file() else None
    monkeypatch.setattr(lr, "hub_file", fetch)
    import lampic.diff_runs.lerobot as dl
    monkeypatch.setattr(dl, "hub_file", fetch)
    pair.good_run["policy"] = "demo/policy"
    pair.diff()
    assert pair.rows["Checkpoint"]["status"] == "same"
    info.siblings[0].lfs.sha256 = "0" * 64
    pair.diff()
    assert pair.rows["Checkpoint"]["status"] == "differs"


def test_settings_neither_run_records_are_not_called_the_same(pair):
    for p in (pair.good, pair.bad):
        pair.train(p, seed=...)
        (p / "policy_preprocessor.json").unlink()
        (p / "policy_postprocessor.json").unlink()
    pair.diff()
    assert pair.rows["Seed"]["status"] == "not compared"
    assert pair.rows["Processors"]["status"] == "not available"


def test_something_read_on_one_side_only_is_not_a_difference(pair):
    pair.good_run["eval_prompt"] = "OpenDrawer"
    pair.good_run["eval_image_size"] = [256, 256]
    (pair.bad / "policy_preprocessor_step_1_normalizer_processor.safetensors").unlink()
    pair.diff()
    assert pair.doc["differences"] == []
    for name in ("Task text", "Normalization stats", "Image size"):
        assert pair.rows[name]["status"] == "not compared", name


def test_exit_code_2_when_most_settings_could_not_be_compared(pair, capsys):
    for p in (pair.good, pair.bad):
        (p / "train_config.json").unlink()
        (p / "model.safetensors").unlink()
    assert pair.cli() == 2
    out = capsys.readouterr().out
    assert "could not compare" in out and "of" in out
    assert "could not" in pair.html.split("</h1>")[0]


def test_training_tasks_that_could_not_be_read_are_not_said_to_lack_the_prompt(pair):
    (pair.ds / "meta" / "tasks.parquet").unlink()
    for run in (pair.good_run, pair.bad_run):
        run["eval_prompt"] = "OpenDrawer"
    pair.diff()
    assert "not in training tasks" not in pair.rows["Task text"]["good"]


def test_a_training_dataset_that_cannot_be_read_does_not_stop_the_comparison(pair, monkeypatch):
    import lampic.setupcheck.lerobot as lr

    def gone(*a, **k):
        raise FileNotFoundError("no such dataset")
    monkeypatch.setattr(lr, "hub_file", gone)
    for run in (pair.good_run, pair.bad_run):
        del run["dataset"]
    assert pair.diff()["differences"] == []


# ---- the run file

def test_a_misspelled_key_in_the_run_file_is_mentioned(pair, capsys):
    pair.bad_run["eval_promt"] = "OpenDrawer"
    assert pair.cli() == 0
    assert "eval_promt" in pair.html and "eval_promt" in capsys.readouterr().out


@pytest.mark.parametrize("key, value", [("rename_map", "left"), ("videos", ["a.mp4"]), ("policy", 3), ("gpus", "two")])
def test_a_wrong_kind_of_value_in_the_run_file_is_named(pair, capsys, key, value):
    pair.bad_run[key] = value
    (pair.root / "g.json").write_text(json.dumps(pair.good_run))
    (pair.root / "b.json").write_text(json.dumps(pair.bad_run))
    assert main(["diff-runs", str(pair.root / "g.json"), str(pair.root / "b.json"), "--out", str(pair.root / "out")]) == 2
    err = capsys.readouterr().err
    assert key in err and "b.json" in err


def test_a_run_file_saved_by_notepad_is_read(pair):
    pair.diff()
    p = pair.root / "g.json"
    p.write_bytes(b"\xef\xbb\xbf" + p.read_bytes())
    assert diff_runs(str(p), str(pair.root / "b.json"), str(pair.root / "out"))[1] == 0


def test_a_policy_folder_named_404_is_not_called_missing(pair, capsys):
    folder = pair.root / "run_404"
    folder.mkdir()
    (folder / "config.json").write_text('{"type": "act"}')
    pair.bad_run["policy"] = str(folder)
    with pytest.raises(Exception, match="input_features"):
        pair.diff()


def test_a_damaged_stats_file_is_an_error_not_a_huge_read(pair):
    (pair.bad / "policy_preprocessor_step_1_normalizer_processor.safetensors").write_bytes(b"\xff" * 7 + b"\x7f" + b"{}")
    with pytest.raises(ValueError, match="normalizer_processor.safetensors"):
        pair.diff()


def test_a_number_that_is_not_finite_gives_valid_json(pair):
    pair.train(pair.good, optimizer__grad_clip_norm=float("inf"))
    pair.diff()

    def refuse(x):
        raise AssertionError(x)
    json.loads((pair.root / "out" / "diff.json").read_text(), parse_constant=refuse)
    assert "inf" in pair.rows["Learning rate and schedule"]["good"].lower()


# ---- pictures

def test_a_long_video_is_not_kept_in_memory(tmp_path):
    import tracemalloc

    from lampic.diff_runs.lerobot import extract_strip
    from lampic.schema import VideoRef
    n, h, w = 300, 240, 320
    frames = [np.full((h, w, 3), i % 250, np.uint8) for i in range(n)]
    synth.write_mp4(str(tmp_path / "v.mp4"), frames)
    del frames
    ref = VideoRef("cam", "mp4", path=str(tmp_path / "v.mp4"))
    extract_strip(ref, 20.0, 2)
    tracemalloc.start()
    strip = extract_strip(ref, 20.0)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert len(strip["frames"]) == 6 and strip["changing"] is not None
    assert peak < n * h * w * 3 / 2


def test_a_video_that_cannot_be_read_is_said(pair):
    v = pair.root / "bad.mp4"
    v.write_bytes(b"not a video")
    for run in (pair.good_run, pair.bad_run):
        run["videos"] = {"camera1": str(v)}
    pair.diff()
    assert "not available" in pair.doc["cameras"]["observation.images.camera1"]["good"]["error"]


# ---- OpenVLA

@pytest.fixture
def openvla(tmp_path, libero_like, monkeypatch):
    monkeypatch.setattr(lampic.loaders, "resolve", lambda path, **k: path)
    monkeypatch.setattr(lampic.loaders, "load", lambda path, **k: copy.deepcopy(libero_like))

    def run(good, bad, **both):
        for name, repo in (("g", good), ("b", bad)):
            (tmp_path / f"{name}.json").write_text(json.dumps(
                {"name": name, "stack": "openvla", "repo": str(repo), "key": "libero_10_no_noops", "dataset": "d", "env": "libero",
                 **both}))
        doc, rc = diff_runs(str(tmp_path / "g.json"), str(tmp_path / "b.json"), str(tmp_path / "out"))
        return {r["setting"]: r for r in doc["rows"]}, rc
    return run


def test_openvla_two_checkouts_of_the_same_code_do_not_differ(openvla, tmp_path):
    rows, rc = openvla(ov.fake_openvla(tmp_path / "a"), ov.fake_openvla(tmp_path / "b"))
    assert rc == 0 and {r["status"] for r in rows.values()} == {"same"}, rows


def test_openvla_an_extra_flip_at_deploy_is_shown(openvla, tmp_path):
    rows, rc = openvla(ov.fake_openvla(tmp_path / "a"), ov.fake_openvla(tmp_path / "b", extra=ov.EXTRA_FLIP))
    assert rc == 1 and [k for k, r in rows.items() if r["status"] == "differs"] == ["Deploy code"]


def test_openvla_code_that_could_not_be_replayed_is_not_called_the_same(openvla, tmp_path):
    a, b = (ov.fake_openvla(tmp_path / n, grip="    grip = some_library.unknown(trajectory)\n") for n in "ab")
    rows, _ = openvla(a, b)
    assert rows["Action transform"]["status"] == "not compared" and rows["Deploy code"]["status"] == "not compared"


def test_openvla_without_an_env_the_deploy_code_is_not_compared(openvla, tmp_path):
    rows, _ = openvla(ov.fake_openvla(tmp_path / "a"), ov.fake_openvla(tmp_path / "b"), env=None)
    assert rows["Deploy code"]["status"] == "not compared"
