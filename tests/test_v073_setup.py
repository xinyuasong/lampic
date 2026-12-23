"""setup-check: what the training code does to the gripper is replayed as written, or it says it can't tell."""
import copy
import os
import subprocess

import numpy as np
import pytest
import test_setup_check as ov
import test_wp2 as other

from lampic.cli import main
from lampic.setupcheck.check import check_openvla
from lampic.setupcheck.groot import check_groot
from lampic.setupcheck.openpi import check_openpi
from lampic.setupcheck.pyreplay import Module, Replayer, Unsupported

KEY = "libero_10_no_noops"
EVAL_REL = "experiments/robot/libero/run_libero_eval.py"
TRANSFORMS_REL = "prismatic/vla/datasets/rlds/oxe/transforms.py"
libero_like = ov.libero_like

HEAD = """from experiments.robot import robot_utils
from experiments.robot.robot_utils import get_action, invert_gripper_action, normalize_gripper_action
import numpy as np


def eval_libero(cfg):
    for t in range(10):
        action = get_action(cfg, model, observation, task_description, processor=processor)
"""
STEP = "        obs, reward, done, info = env.step(action.tolist())\n"
NORMALIZE = "        action = normalize_gripper_action(action, binarize=True)\n"
INVERT = "        action = invert_gripper_action(action)\n"


def _repo(root, eval_text=None, **kw):
    repo = ov.fake_openvla(root, **kw)
    if eval_text is not None:
        _put(repo, EVAL_REL, eval_text)
    return repo


def _put(repo, rel, text):
    p = os.path.join(str(repo), rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "wb") as f:
        f.write(text if isinstance(text, bytes) else text.encode("utf-8"))


def _get(repo, rel):
    with open(os.path.join(str(repo), rel), "rb") as f:
        return f.read()


def _edit(repo, rel, old, new):
    text = _get(repo, rel).decode("utf-8")
    assert old in text
    _put(repo, rel, text.replace(old, new))


def _check(ds, repo, **kw):
    return check_openvla(ds, repo, KEY, env="libero", **kw)


# ---- what the eval script does between the model and the robot

RIGHT = {
    "stock": NORMALIZE + INVERT,
    "invert written out": NORMALIZE + "        action[..., -1] = -action[..., -1]\n",
    "last value by position": NORMALIZE + "        action[-1] = -1.0 * action[-1]\n",
    "sixth value by position": NORMALIZE + "        action[6] *= -1\n",
    "called through the module": "        action = robot_utils.normalize_gripper_action(action)\n"
                                "        action = robot_utils.invert_gripper_action(action)\n",
    "in one expression": "        action = invert_gripper_action(normalize_gripper_action(action))\n",
    "unrelated lines between": NORMALIZE + "        print(action)\n        frames.append(img)\n        n_seen = n_seen + 1\n"
                               "        if cfg.save_video:\n            writer.add(img)\n" + INVERT,
    "flips that cancel out": NORMALIZE + INVERT + INVERT + INVERT,
}


@pytest.mark.parametrize("body", RIGHT.values(), ids=RIGHT.keys())
def test_a_right_eval_script_is_ok_however_it_is_written(libero_like, tmp_path, body):
    r = _check(libero_like, _repo(tmp_path, HEAD + body + STEP))
    assert r.status == "ok" and r.data["robot_close"] == 1 and r.data["robot_open"] == -1, r.lines


WRONG = {
    "extra flip written out": (NORMALIZE + INVERT + "        action[..., -1] = -action[..., -1]\n", 11),
    "extra flip by position": (NORMALIZE + INVERT + "        action[-1] *= -1\n", 11),
    "whole action negated": (NORMALIZE + INVERT + "        action = -action\n", 11),
}


@pytest.mark.parametrize("body,line", WRONG.values(), ids=WRONG.keys())
def test_an_extra_flip_is_found_and_its_line_named(libero_like, tmp_path, body, line):
    r = _check(libero_like, _repo(tmp_path, HEAD + body + STEP))
    assert r.status == "mismatch" and "FLIPPED at deploy" in r.lines[-1], r.lines
    assert len(r.fixes) == 1 and r.fixes[0].startswith(f"{EVAL_REL}:{line}:"), r.fixes


def test_a_missing_flip_is_not_blamed_on_a_line_that_is_right(libero_like, tmp_path):
    r = _check(libero_like, _repo(tmp_path, HEAD + NORMALIZE + STEP))
    assert r.status == "mismatch"
    assert "flips the gripper again" not in r.fixes[0] and "nothing in the eval script flips" in r.fixes[0], r.fixes


UNREAD = {
    "an unknown helper": NORMALIZE + "        action = my_filter(action)\n",
    "a helper that may change it in place": NORMALIZE + INVERT + "        fix_gripper(action)\n",
    "a condition we can't know": NORMALIZE + "        if cfg.flip:\n            action = invert_gripper_action(action)\n",
    "a loop": NORMALIZE + "        for i in range(3):\n            action[-1] *= -1\n",
}


@pytest.mark.parametrize("body", UNREAD.values(), ids=UNREAD.keys())
@pytest.mark.parametrize("grip", [ov.STOCK, ov.CLIP_ONLY], ids=["trained right", "trained backwards"])
def test_an_eval_script_that_cannot_be_read_is_said_to_be_unchecked(libero_like, tmp_path, body, grip):
    r = _check(libero_like, _repo(tmp_path, HEAD + body + STEP, grip=grip))
    assert "robot_close" not in r.data and "robot side comes out right" not in r.lines[-1]
    if grip == ov.STOCK:
        assert r.status == "unknown" and EVAL_REL + ":" in r.lines[-1], r.lines
    else:
        assert r.status == "mismatch" and "deploy side not checked" in r.lines[-1], r.lines


def test_a_chunk_changed_before_the_action_is_taken_from_it_is_unchecked(libero_like, tmp_path):
    text = ("from experiments.robot.robot_utils import get_action, invert_gripper_action, normalize_gripper_action\n\n\n"
            "def run(cfg):\n    while True:\n        if not queue:\n            actions = get_action(cfg, model)\n"
            "{edit}            queue.extend(actions)\n        action = queue.popleft()\n" + NORMALIZE + INVERT + STEP)
    ok = _check(libero_like, _repo(tmp_path / "a", text.replace("{edit}", "")))
    assert ok.status == "ok", ok.lines
    edited = _check(libero_like, _repo(tmp_path / "b", text.replace("{edit}", "            actions[:, -1] *= -1\n")))
    assert edited.status == "unknown" and f"{EVAL_REL}:8" in edited.lines[-1], edited.lines


def test_the_step_call_is_the_one_that_sends_the_models_action(libero_like, tmp_path):
    """LIBERO scripts first send a fixed waiting action, and OpenVLA-OFT does the gripper steps in a function."""
    text = ("from experiments.robot.robot_utils import get_action, invert_gripper_action, normalize_gripper_action\n\n\n"
            "def process_action(action, model_family):\n    action = normalize_gripper_action(action, binarize=True)\n"
            "    if model_family == \"openvla\":\n        action = invert_gripper_action(action)\n    return action\n\n\n"
            "def run(cfg):\n    while t < 100:\n        try:\n            if t < 10:\n"
            "                obs, reward, done, info = env.step(get_libero_dummy_action(cfg.model_family))\n"
            "                continue\n            action = queue.popleft()\n"
            "            action = process_action(action, cfg.model_family)\n"
            "            obs, reward, done, info = env.step(action.tolist())\n        except Exception:\n            break\n")
    r = _check(libero_like, _repo(tmp_path, text))
    assert r.status == "ok" and r.data["robot_close"] == 1, r.lines


def test_no_robot_utils_file_is_unchecked_not_a_crash(libero_like, tmp_path):
    repo = _repo(tmp_path)
    os.remove(os.path.join(repo, "experiments/robot/robot_utils.py"))
    r = _check(libero_like, repo)
    assert r.status == "unknown" and "robot_close" not in r.data, r.lines


# ---- the training code

@pytest.mark.parametrize("line,why", [
    ('    trajectory["language_instruction"] = trajectory["observation"]["natural_language_instruction"]\n',
     "natural_language_instruction"),
    ('    trajectory["observation"]["EEF_state"] = trajectory["observation"]["state"][:, :6]\n', "state"),
    ("    x = 1 / 0\n", "division"),
    ("    trajectory = libero_dataset_transform(trajectory)\n", "deep"),
])
def test_training_code_that_stops_the_replay_is_named_with_its_line(libero_like, tmp_path, line, why):
    repo = _repo(tmp_path)
    _edit(repo, TRANSFORMS_REL, "    gripper_action = trajectory", line + "    gripper_action = trajectory")
    ds = copy.deepcopy(libero_like)
    for e in ds.episodes:
        e.signals.pop("observation.state")
    r = _check(ds, repo, closes_at=1.0)
    assert r.status == "unknown" and f"{TRANSFORMS_REL}:8" in r.lines[-1] and why in r.lines[-1], r.lines


def test_files_python_can_read_are_read(libero_like, tmp_path):
    """A byte order mark and a coding line are fine in Python source."""
    repo = _repo(tmp_path)
    for rel in (TRANSFORMS_REL, "prismatic/vla/datasets/rlds/oxe/configs.py", EVAL_REL):
        _put(repo, rel, b"\xef\xbb\xbf" + _get(repo, rel))
    rel = "experiments/robot/robot_utils.py"
    _put(repo, rel, b"# -*- coding: latin-1 -*-\n# r\xe9sum\xe9\n" + _get(repo, rel))
    assert _check(libero_like, repo).status == "ok"


@pytest.mark.parametrize("rel", [TRANSFORMS_REL, "prismatic/vla/datasets/rlds/oxe/configs.py",
                                 "prismatic/vla/action_tokenizer.py", EVAL_REL])
def test_a_file_with_a_syntax_error_gives_cannot_tell(libero_like, tmp_path, rel):
    repo = _repo(tmp_path)
    _put(repo, rel, "def broken(:\n    pass\n")
    r = _check(libero_like, repo)
    assert r.status == "unknown" and f"{rel}:1" in r.lines[-1], r.lines


# ---- the recording

def test_missing_numbers_in_the_data_are_not_blamed_on_the_code(libero_like, tmp_path):
    ds = copy.deepcopy(libero_like)
    ds.episodes[0].action[30:33, -1] = np.nan
    ds.episodes[1].action[5, 2] = np.inf
    r = _check(ds, _repo(tmp_path))
    assert r.status == "ok" and np.isfinite(r.data["taught_open"]), r.lines
    assert any("4 of" in w and "lampic audit" in w for w in r.warnings), r.warnings


def test_missing_numbers_for_openpi_and_groot(tmp_path):
    ds = other._make_libero_ds(str(tmp_path / "ds"), close_val=1.0, open_val=-1.0)
    ds.episodes[0].action[10:12, -1] = np.nan
    r = check_openpi(ds, str(other._write_mini_openpi_repo(tmp_path / "pi")), "pi0_libero", closes_at=1.0)
    assert r.status == "ok" and any("2 of" in w for w in r.warnings), (r.lines, r.warnings)
    ds = other._make_libero_ds(str(tmp_path / "ds2"), close_val=0.0, open_val=1.0)
    ds.episodes[0].action[10:12, -1] = np.nan
    r = check_groot(ds, str(other._write_mini_groot_repo(tmp_path / "gr")), closes_at=0.0)
    assert r.status == "ok" and any("2 of" in w for w in r.warnings), (r.lines, r.warnings)


def test_a_gripper_name_that_is_not_in_the_recording_is_said(libero_like, tmp_path):
    r = _check(libero_like, _repo(tmp_path), explicit_gripper=["hand"])
    assert r.status == "unknown" and "--gripper hand" in r.lines[-1], r.lines
    ds = other._make_libero_ds(str(tmp_path / "ds"), close_val=1.0, open_val=-1.0)
    for r in (check_openpi(ds, str(other._write_mini_openpi_repo(tmp_path / "pi")), "pi0_libero", ["hand"], 1.0),
              check_groot(ds, str(other._write_mini_groot_repo(tmp_path / "gr")), ["hand"], 1.0)):
        assert r.status == "unknown" and "--gripper hand" in r.lines[-1], r.lines


def test_episodes_too_short_to_judge_are_said_to_be_so(libero_like, tmp_path):
    ds = copy.deepcopy(libero_like)
    for e in ds.episodes:
        e.t = e.t[:1]
        e.signals = {k: v[:1] for k, v in e.signals.items()}
    r = _check(ds, _repo(tmp_path), closes_at=1.0)
    assert r.status == "unknown" and "no episode" in r.lines[-1] and "gripper joint" not in r.lines[-1], r.lines


def test_episodes_that_could_not_be_read_are_mentioned(libero_like, tmp_path):
    from lampic.schema import ERROR, Finding

    ds = copy.deepcopy(libero_like)
    ds.load_findings.append(Finding("schema", "schema.unreadable", ERROR, "episode 3 can't be read", 3))
    r = _check(ds, _repo(tmp_path))
    assert r.status == "ok" and any("episode 3 can't be read" in w for w in r.warnings), r.warnings


def test_a_gripper_that_never_closes_is_not_made_up(tmp_path):
    ds = other._make_libero_ds(str(tmp_path / "ds"), close_val=-1.0, open_val=-1.0)
    r = check_openpi(ds, str(other._write_mini_openpi_repo(tmp_path / "pi")), "pi0_libero", closes_at=1.0)
    assert r.status == "unknown", r.lines


# ---- OpenPI and GR00T: a gripper with one value left

def test_openpi_gripper_with_one_value_left_is_lost(tmp_path):
    ds = other._make_libero_ds(str(tmp_path / "ds"), close_val=1.0, open_val=-1.0)
    repo = other._write_mini_openpi_repo(tmp_path / "pi", flip_action=True)
    p = "src/openpi/policies/libero_policy.py"
    text = _get(repo, p).decode()
    line = next(ln for ln in text.splitlines() if "*= -1" in ln)
    _edit(repo, p, line, line.split("actions")[0] + "actions[..., 6] = np.where(actions[..., 6] > 1, 1.0, -1.0)")
    r = check_openpi(ds, str(repo), "pi0_libero", closes_at=1.0)
    assert r.status == "mismatch" and "GRIPPER LOST" in r.lines[-1], r.lines


def test_openpi_recording_of_0_and_1_never_opens_in_libero(tmp_path):
    """LIBERO opens below 0 and closes above 0, so 0 for open leaves the gripper where it is."""
    ds = other._make_libero_ds(str(tmp_path / "ds"), close_val=1.0, open_val=0.0)
    r = check_openpi(ds, str(other._write_mini_openpi_repo(tmp_path / "pi")), "pi0_libero", closes_at=1.0)
    assert r.status == "mismatch" and "opens below 0" in r.lines[-1], r.lines


def test_groot_gripper_with_one_value_left_is_lost(tmp_path):
    ds = other._make_libero_ds(str(tmp_path / "ds"), close_val=0.0, open_val=1.0)
    repo = other._write_mini_groot_repo(tmp_path / "gr", extra_invert=True)
    rel = "gr00t/eval/sim/LIBERO/libero_env.py"
    text = _get(repo, rel).decode().replace("\r\n", "\n")
    head, _, tail = text.rpartition("        action_vector = invert_gripper_action(action_vector)\n")
    _put(repo, rel, head + "        action_vector[..., -1] = 0 * action_vector[..., -1]\n" + tail)
    r = check_groot(ds, str(repo), closes_at=0.0)
    assert r.status == "mismatch" and "GRIPPER LOST" in r.lines[-1], r.lines


def test_groot_uses_the_gripper_column_the_setup_names(tmp_path):
    """meta/modality.json says which column is the gripper. Another gripper's values are not used in its place."""
    import json

    ds = other._make_libero_ds(str(tmp_path / "ds"), close_val=0.0, open_val=1.0)
    _put(ds.root, "meta/modality.json", json.dumps({"action": {"gripper": {"start": 2, "end": 3}}}))
    for e in ds.episodes:
        e.action[:, 2] = np.where(np.arange(e.length) % 40 < 20, 5.0, 9.0)
    r = check_groot(ds, str(other._write_mini_groot_repo(tmp_path / "gr")), closes_at=9.0)
    assert r.data.get("close_val", 9.0) == pytest.approx(9.0, abs=0.1), r.lines
    assert any("dim 2" in ln and "9" in ln for ln in r.lines), r.lines


def test_groot_example_that_names_another_column_is_not_followed(tmp_path):
    """Without a meta/modality.json of its own, the recording's gripper is used and the difference is said."""
    ds = _wide(other._make_libero_ds(str(tmp_path / "ds"), close_val=0.0, open_val=1.0))
    r = check_groot(ds, str(other._write_mini_groot_repo(tmp_path / "gr")), closes_at=0.0)
    assert r.status == "ok" and r.data["close_val"] == pytest.approx(0, abs=0.01), r.lines
    assert any("[6:7]" in w and "column 9" in w for w in r.warnings), r.warnings


def test_openpi_policy_that_cuts_the_gripper_off_is_lost(tmp_path):
    """LiberoOutputs keeps the first 7 values. A recording with its gripper in column 9 never reaches the robot."""
    ds = _wide(other._make_libero_ds(str(tmp_path / "ds"), close_val=1.0, open_val=-1.0))
    r = check_openpi(ds, str(other._write_mini_openpi_repo(tmp_path / "pi")), "pi0_libero", closes_at=1.0)
    assert r.status == "mismatch" and "column 9" in r.lines[-1] and "first 7" in r.lines[-1], r.lines


def test_openvla_says_which_column_it_reads_when_the_gripper_is_another(libero_like, tmp_path):
    ds = copy.deepcopy(libero_like)
    for e in ds.episodes:
        for key in ("action", "observation.state"):
            e.signals[key] = e.signals[key][:, ::-1].copy()
            e.names[key] = e.names[key][::-1]
    r = _check(ds, _repo(tmp_path))
    last = ds.episodes[0].names["action"][-1]
    assert r.status == "unknown" and repr(last) in r.lines[-1] and "'gripper.pos'" in r.lines[-1], r.lines


def _wide(ds):
    """The same recording with three more joints before the gripper."""
    for e in ds.episodes:
        for key in ("action", "observation.state"):
            x, n = e.signals[key], e.names[key]
            e.signals[key] = np.hstack([x[:, :6], x[:, :3], x[:, 6:]])
            e.names[key] = [*n[:6], "rot_4", "rot_5", "rot_6", *n[6:]]
    return ds


# ---- the replayer never guesses

def _replay(tmp_path, body, *args):
    p = tmp_path / "m.py"
    p.write_text("import numpy as np\n\n\ndef f(x):\n" + "".join(f"    {ln}\n" for ln in body.splitlines()))
    return Replayer([Module.parse(str(p))]).call_function("f", list(args))


@pytest.mark.parametrize("expr,want", [
    ("tf.cast(x, tf.int32)", [0, 0, 1]),
    ("tf.cast(x > 0.5, tf.float32)", [0, 1, 1]),
    ("tf.cast(x, tf.bool)", [False, True, True]),
    ("np.asarray(x, dtype=np.int64)", [0, 0, 1]),
    ("np.array(x, np.uint8)", [0, 0, 1]),
    ("np.asarray(x)", [0.0, 0.6, 1.2]),
    ("x.astype(np.int32)", [0, 0, 1]),
    ("x.clip(0.5, 1)", [0.5, 0.6, 1.0]),
    ("np.clip(x, a_min=0.5, a_max=1)", [0.5, 0.6, 1.0]),
    ("tf.clip_by_value(x, clip_value_min=0.5, clip_value_max=1)", [0.5, 0.6, 1.0]),
    ("x if (x.ndim == 1 and not x.ndim == 2) else 0", [0.0, 0.6, 1.2]),
])
def test_replay_gives_what_numpy_and_tensorflow_give(tmp_path, expr, want):
    got = np.asarray(_replay(tmp_path, f"return {expr}", np.array([0.0, 0.6, 1.2])))
    assert np.allclose(got, want) and (got.dtype == bool) == (np.asarray(want).dtype == bool)


@pytest.mark.parametrize("body", [
    "return np.zeros((100000, 100000))",
    "return np.asarray(x, dtype=np.complex64)",
    "return 'a' * 10 ** 12",
    "return [0] * 10 ** 12",
    "y = 9 ** 64\ny = y ** 64\ny = y ** 64\ny = y ** 64\ny = y ** 64\nreturn y",
    "return f(x)",
    "return x.nope",
    "return x[99]",
    "return np.where(x)[5]",
])
def test_replay_stops_at_what_it_cannot_do(tmp_path, body):
    with pytest.raises(Unsupported) as ex:
        _replay(tmp_path, body, np.array([0.0, 0.6, 1.2]))
    assert ex.value.line >= 5


# ---- --stock

@pytest.fixture
def stock(tmp_path, monkeypatch):
    """A pinned repo that is a folder on this computer: (cache folder, git in the origin)."""
    from lampic.setupcheck import stock as S

    origin = tmp_path / "origin"
    origin.mkdir()

    def git(*a, cwd=origin):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *a], cwd=cwd, check=True,
                              capture_output=True, text=True).stdout.strip()

    git("init", "-q")
    git("config", "uploadpack.allowAnySHA1InWant", "true")
    (origin / "code.py").write_text("x = 1\n")
    git("add", "."), git("commit", "-qm", "one")

    def pin():
        monkeypatch.setitem(S.STOCK_REPOS, "openvla", ("openvla/openvla", str(origin), git("rev-parse", "HEAD"), "openvla"))
    pin()
    return S, tmp_path / "cache", origin, git, pin


def test_stock_checkout_that_was_changed_is_not_called_unmodified(stock):
    S, cache, _, _, _ = stock
    path = S.ensure_stock_repo("openvla", str(cache))[0]
    assert S.ensure_stock_repo("openvla", str(cache))[0] == path
    _put(path, "code.py", "x = 2\n")
    with pytest.raises(RuntimeError, match="changed"):
        S.ensure_stock_repo("openvla", str(cache))
    assert _get(path, "code.py") == b"x = 2\n"


def test_stock_moves_to_a_newer_pin(stock):
    S, cache, origin, git, pin = stock
    path = S.ensure_stock_repo("openvla", str(cache))[0]
    (origin / "code.py").write_text("x = 3\n")
    git("commit", "-qam", "two")
    pin()
    assert S.ensure_stock_repo("openvla", str(cache))[0] == path
    assert _get(path, "code.py").split() == [b"x", b"=", b"3"]      # git may write Windows line ends


def test_stock_never_deletes_a_folder_it_did_not_make(stock):
    S, cache, _, _, _ = stock
    mine = cache / "stock" / "openvla"
    mine.mkdir(parents=True)
    (mine / "notes.txt").write_text("mine")
    with pytest.raises(RuntimeError, match="notes.txt|not a checkout"):
        S.ensure_stock_repo("openvla", str(cache))
    assert (mine / "notes.txt").read_text() == "mine"


# ---- the command

def test_command_never_ends_in_a_traceback(tmp_path, capsys):
    import synth

    root = synth.write_v21(str(tmp_path / "ds"), n_episodes=4, seed=5, n_frames=160)
    repo = _repo(tmp_path / "ov")
    _put(repo, TRANSFORMS_REL, "def broken(:\n")
    assert main(["setup-check", root, "--repo", repo, "--key", KEY, "--quiet"]) == 2
    assert f"{TRANSFORMS_REL}:1" in capsys.readouterr().err
    assert main(["setup-check", root, "--repo", repo, "--key", KEY, "--closes-at", "nan", "--quiet"]) == 2
