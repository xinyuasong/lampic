"""setup-check says OK for setups that are wrong. Each test is a mistake that a team could make in its own checkout."""
import json

import numpy as np
import pytest
import test_setup_check as ov
import test_v073_setup as ts
import test_wp2 as other
import test_wpT as wt

from lampic.cli import main
from lampic.setupcheck.groot import check_groot
from lampic.setupcheck.lerobot import _score_camera_assignment, check_lerobot
from lampic.setupcheck.openpi import check_openpi

libero_like = ov.libero_like
CONFIG = "src/openpi/training/config.py"
LIBERO_POLICY = "src/openpi/policies/libero_policy.py"


# ---- OpenVLA

def test_a_changed_binarize_function_is_replayed_as_it_is_in_the_checkout(libero_like, tmp_path):
    """data_utils.py is edited so that binarize_gripper_actions gives 1 for closed. The checkout's own version counts."""
    repo = ts._repo(tmp_path, grip="binarize_gripper_actions(tf.clip_by_value(0.5 - 2 * gripper_action[:, 0], 0, 1))[:, None]")
    body = "\n\ndef binarize_gripper_actions(actions):\n    return {}\n"
    du = "prismatic/vla/datasets/rlds/utils/data_utils.py"
    stock = ts._get(repo, du).decode()
    ts._put(repo, du, stock + body.format("tf.where(actions > 0.5, 0.0, 1.0)"))
    r = ts._check(libero_like, repo)
    assert r.status != "ok", r.lines


def test_a_value_set_in_a_branch_that_is_not_followed_is_not_known(libero_like, tmp_path):
    """`if cfg.real_robot: sign = -1` can't be decided, and the value from before the `if` is no longer known."""
    body = (ts.NORMALIZE + ts.INVERT + "        sign = 1.0\n        if cfg.real_robot:\n            sign = -1.0\n"
            "        action[-1] *= sign\n")
    r = ts._check(libero_like, ts._repo(tmp_path, ts.HEAD + body + ts.STEP))
    assert r.status == "unknown", r.lines


def test_a_flip_inside_the_scripts_own_get_action_function_is_not_overlooked(libero_like, tmp_path):
    """The eval script's own get_robot_action() already inverts the gripper, and the loop inverts it again."""
    text = ("from experiments.robot.robot_utils import get_action, invert_gripper_action, normalize_gripper_action\n\n\n"
            "def get_robot_action(cfg, model, obs):\n    a = get_action(cfg, model, obs)\n"
            "    a = 1.0 - a\n    return a\n\n\n"
            "def eval_libero(cfg):\n    for t in range(10):\n        action = get_robot_action(cfg, model, obs)\n"
            + ts.NORMALIZE + ts.INVERT + ts.STEP)
    r = ts._check(libero_like, ts._repo(tmp_path, text))
    assert r.status != "ok", r.lines


def test_a_changed_copy_that_is_never_sent_does_not_count(libero_like, tmp_path):
    """np.array(action) is a copy in numpy. The flip is made on the copy, and the unflipped action goes to the robot."""
    body = ts.NORMALIZE + "        sent = np.array(action)\n        sent[-1] = -sent[-1]\n"
    r = ts._check(libero_like, ts._repo(tmp_path, ts.HEAD + body + ts.STEP))
    assert r.status == "mismatch", r.lines


def test_an_edit_through_out_is_not_overlooked(libero_like, tmp_path):
    """np.negative(action[-1:], out=action[-1:]) flips the gripper again."""
    body = ts.NORMALIZE + ts.INVERT + "        np.negative(action[-1:], out=action[-1:])\n"
    r = ts._check(libero_like, ts._repo(tmp_path, ts.HEAD + body + ts.STEP))
    assert r.status != "ok", r.lines


def test_an_edit_in_place_by_a_function_with_a_result_is_not_overlooked(libero_like, tmp_path):
    """`changed = fix_gripper(action)` may change the action itself."""
    body = ts.NORMALIZE + ts.INVERT + "        changed = fix_gripper(action)\n"
    r = ts._check(libero_like, ts._repo(tmp_path, ts.HEAD + body + ts.STEP))
    assert r.status == "unknown", r.lines


def test_a_transform_replaced_further_down_the_file_is_the_one_checked(libero_like, tmp_path):
    """OXE_STANDARDIZATION_TRANSFORMS["libero_10_no_noops"] = my_transform, below the table."""
    repo = ts._repo(tmp_path)
    text = ts._get(repo, ts.TRANSFORMS_REL).decode()
    ts._put(repo, ts.TRANSFORMS_REL, text + "\n\ndef my_transform(trajectory):\n    return trajectory\n\n\n"
            f'OXE_STANDARDIZATION_TRANSFORMS["{ts.KEY}"] = my_transform\n')
    r = ts._check(libero_like, repo)
    assert r.status != "ok", r.lines


def test_a_transform_that_returns_a_new_trajectory_is_judged_by_what_it_returns(libero_like, tmp_path):
    """The transform builds a new dict with the gripper the wrong way round. What counts is what comes back."""
    repo = ts._repo(tmp_path)
    ts._edit(repo, ts.TRANSFORMS_REL, "    return trajectory\n".replace("\n", ""),
             '    out = {"action": tf.concat([trajectory["action"][:, :-1], 1 - trajectory["action"][:, -1:]], axis=1)}\n'
             "    return out")
    r = ts._check(libero_like, repo)
    assert r.status != "ok", r.lines


def test_a_right_transform_that_returns_a_new_trajectory_is_not_called_flipped(libero_like, tmp_path):
    """The same transform as the stock one, written as `return {"action": ...}`."""
    repo = ts._repo(tmp_path)
    ts._edit(repo, ts.TRANSFORMS_REL, '    trajectory["action"] = tf.concat(', "    new = tf.concat(")
    ts._edit(repo, ts.TRANSFORMS_REL, "    return trajectory", '    return {"action": new}')
    r = ts._check(libero_like, repo)
    assert r.status != "mismatch", r.lines


def test_a_flip_around_get_action_on_one_line_is_not_overlooked(libero_like, tmp_path):
    """`action = flip(get_action(...))`: flip() already inverts the gripper."""
    text = (ts.HEAD.replace("action = get_action(cfg, model, observation, task_description, processor=processor)",
                            "action = flip(get_action(cfg, model, observation))") + ts.NORMALIZE + ts.INVERT + ts.STEP
            ).replace("def eval_libero", "def flip(a):\n    a[-1] = 1 - a[-1]\n    return a\n\n\ndef eval_libero")
    r = ts._check(libero_like, ts._repo(tmp_path, text))
    assert r.status != "ok", r.lines


def test_a_change_through_a_view_counts(libero_like, tmp_path):
    """`grip = action[-1:]` and `grip *= -1` change the action in numpy."""
    body = ts.NORMALIZE + ts.INVERT + "        grip = action[-1:]\n        grip *= -1\n"
    r = ts._check(libero_like, ts._repo(tmp_path, ts.HEAD + body + ts.STEP))
    assert r.status == "mismatch", r.lines

GET = "action = get_action(cfg, model, observation, task_description, processor=processor)"
FIXED = ts.NORMALIZE + ts.INVERT


def _own(body, call="get_robot_action(cfg, model, observation)"):
    """An eval script that gets its action from a function of its own, with BODY."""
    head = ts.HEAD.replace("def eval_libero", f"def get_robot_action(cfg, model, obs):\n{body}\n\n\ndef eval_libero")
    return head.replace(GET, f"action = {call}") + FIXED + ts.STEP


def _loop(*lines):
    """The stock eval script with LINES added before env.step()."""
    return ts.HEAD + FIXED + "".join(f"        {x}\n" for x in lines) + ts.STEP


def _call(line, after=FIXED):
    return ts.HEAD.replace(GET, line) + after + ts.STEP


MODEL = "    a = get_action(cfg, model, obs)\n"
QUEUE = "if not queue:\n            acts = {}\n            queue.extend(acts)\n        action = queue.popleft()"


@pytest.mark.parametrize("text, allowed", [
    # around the call of the model
    (_call("action = invert_gripper_action(normalize_gripper_action(get_action(cfg, model, observation), binarize=True))", ""), "unknown"),    # right, but only the first look can follow it
    (_call("action = normalize_gripper_action(get_action(cfg, model, observation), binarize=True)", ""), "mismatch"),
    (_call("action = 1 - get_action(cfg, model, observation)"), "mismatch"),
    (_call("action = np.asarray(get_action(cfg, model, observation))[:7]"), "ok"),
    (_call(QUEUE.format("get_action(cfg, model, observation)")), "ok"),
    (_call(QUEUE.format("flip(get_action(cfg, model, observation))")), "unknown"),
    # in a function of the script's own
    (_own(MODEL + "    a = np.asarray(a)\n    return a"), "ok"),
    (_own("    return get_action(cfg, model, obs)"), "ok"),
    (_own("    if cfg.model_family == 'octo':\n        a = 1 - get_action(cfg, model, obs)\n    else:\n    " + MODEL + "    return a"), "ok"),
    (_own("    r = requests.post(url, json=dict(x=obs / 255))\n    a = np.array(r.json()['a'])\n    return a"), "ok"),
    (_own("    r = requests.post(url, json=obs)\n    a = np.array(r.json()['a'])\n    a[-1] = 1 - a[-1]\n    return a"), "unknown"),
    (_own("    return 1 - get_action(cfg, model, obs)"), "unknown"),
    (_own("    return flip(get_action(cfg, model, obs))"), "unknown"),
    (_own(MODEL + "    a[-1] *= -1\n    return a"), "unknown"),
    (_own(MODEL + "    b = flip(a)\n    return b"), "unknown"),
    (_own(MODEL + "    g = a[-1:]\n    g *= -1\n    return a"), "unknown"),
    (_own(MODEL + "    np.negative(a, out=a)\n    return a"), "unknown"),
    (_own(MODEL + "    grip = 1 - a[-1]\n    return np.append(a[:-1], grip)"), "unknown"),
    # between the model and the robot
    (_loop("b = np.asarray(action)", "b[-1] *= -1"), "mismatch"),
    (_loop("b = action.reshape(1, 7)", "b[0, 6] *= -1"), "mismatch"),
    (_loop("b = action.copy()", "b[-1] *= -1"), "ok"),
    (_loop("size = np.linalg.norm(action)", "logs.append(size)", "m = action.mean()"), "ok"),
    (_loop("np.put(action, -1, 5)"), "unknown"),
    (_loop("np.add(action, 1, out=action)"), "unknown"),
    (_loop("x = action.sort()"), "unknown"),
    (_loop("x = ctrl.send(action)"), "unknown"),
    (_loop("sign = 1.0", "for k in cfg.flips:", "    sign = -sign", "action[-1] *= sign"), "unknown"),
    (_loop("sign = 1.0", "if cfg.model_family == 'openvla':", "    sign = -1.0", "action[-1] *= sign"), "mismatch"),
    (_loop("sign = [1.0]", "flipper.fix(sign)", "action[-1] *= sign[0]"), "unknown"),
])
def test_the_eval_code_is_followed_from_the_model_to_the_robot(libero_like, tmp_path, text, allowed):
    r = ts._check(libero_like, ts._repo(tmp_path, text))
    assert r.status == allowed, r.lines


def test_a_helper_that_the_script_takes_from_another_file_is_not_the_published_one(libero_like, tmp_path):
    """`from my_utils import invert_gripper_action`: it has the name of the published function and may do anything."""
    head = ts.HEAD.replace("import get_action, invert_gripper_action, normalize", "import get_action, normalize")
    assert head != ts.HEAD
    text = head.replace("def eval_libero", "from my_utils import invert_gripper_action\n\n\ndef eval_libero") + FIXED + ts.STEP
    r = ts._check(libero_like, ts._repo(tmp_path, text))
    assert r.status == "unknown", r.lines


def test_a_function_that_is_given_the_action_by_its_caller_is_not_judged_alone(libero_like, tmp_path):
    """The caller flips the gripper before it hands the action to the function that steps the robot."""
    text = ts.HEAD.replace("def eval_libero", "def act(env, action):\n" + FIXED.replace("        ", "    ")
                           + "    env.step(action.tolist())\n\n\ndef eval_libero")
    r = ts._check(libero_like, ts._repo(tmp_path, text + "        action[-1] = 1 - action[-1]\n        act(env, action)\n"))
    assert r.status == "mismatch", r.lines


# ---- OpenPI

ALOHA_POLICY = '''import dataclasses
import numpy as np


@dataclasses.dataclass(frozen=True)
class AlohaInputs:
    adapt_to_pi: bool = True

    def __call__(self, data: dict) -> dict:
        inputs = {"state": _decode_state(data["state"], adapt_to_pi=self.adapt_to_pi)}
        if "actions" in data:
            actions = np.asarray(data["actions"])
            actions = _encode_actions_inv(actions, adapt_to_pi=self.adapt_to_pi)
            inputs["actions"] = actions
        return inputs


@dataclasses.dataclass(frozen=True)
class AlohaOutputs:
    adapt_to_pi: bool = True

    def __call__(self, data: dict) -> dict:
        actions = np.asarray(data["actions"][:, :14])
        return {"actions": _encode_actions(actions, adapt_to_pi=self.adapt_to_pi)}


def _decode_state(state, *, adapt_to_pi=False):
    if adapt_to_pi:
        state[[6, 13]] = 0.5 + 0.1 * state[[6, 13]]
    return state


def _encode_actions(actions, *, adapt_to_pi=False):
    if adapt_to_pi:
        actions[:, [6, 13]] = (actions[:, [6, 13]] - 0.5) / 0.1
    return actions


def _encode_actions_inv(actions, *, adapt_to_pi=False):
    if adapt_to_pi:
        actions[:, [6, 13]] = 0.5 + 0.1 * actions[:, [6, 13]]
    return actions
'''
ALOHA_CONFIG = '''import dataclasses

ADAPT = False


@dataclasses.dataclass(frozen=True)
class LeRobotAlohaDataConfig:
    adapt_to_pi: bool = True

    def create(self, assets_dirs, model_config):
        return _transforms.Group(
            inputs=[aloha_policy.AlohaInputs(adapt_to_pi=self.adapt_to_pi)],
            outputs=[aloha_policy.AlohaOutputs(adapt_to_pi=self.adapt_to_pi)],
        )


_CONFIGS = [TrainConfig(name="pi0_aloha", data=LeRobotAlohaDataConfig(repo_id="me/aloha"))]
'''


def _aloha(tmp_path):
    """(a two-arm recording whose grippers close at 0 and open at 1, an OpenPI checkout for it)"""
    ds = other._make_libero_ds(str(tmp_path / "ds"), close_val=0.0, open_val=1.0)
    for e in ds.episodes:
        for key in ("action", "observation.state"):
            x, n = e.signals[key][:, :7], e.names[key][:7]
            e.signals[key] = np.hstack([x, x])
            e.names[key] = [f"{side}_{k}" for side in ("left", "right") for k in n]
    repo = tmp_path / "pi"
    ts._put(repo, CONFIG, ALOHA_CONFIG)
    ts._put(repo, "src/openpi/policies/aloha_policy.py", ALOHA_POLICY)
    return ds, repo


def _pi(ds, repo, config="pi0_aloha", **kw):
    kw.setdefault("closes_at", 0.0)
    return check_openpi(ds, str(repo), config, **kw)


def test_the_aloha_checkout_of_these_tests_is_right(tmp_path):
    """The control: untouched, it is OK."""
    r = _pi(*_aloha(tmp_path))
    assert r.status == "ok", r.lines


def test_a_policy_that_converts_only_on_the_way_out_is_not_ok(tmp_path):
    """AlohaInputs leaves the gripper as it is and AlohaOutputs converts it: the robot gets -5 to 5, not 0 to 1."""
    ds, repo = _aloha(tmp_path)
    ts._edit(repo, CONFIG, "AlohaInputs(adapt_to_pi=self.adapt_to_pi)", "AlohaInputs(adapt_to_pi=False)")
    r = _pi(ds, repo)
    assert r.status != "ok", r.lines


def test_the_second_gripper_is_looked_at_too(tmp_path):
    """AlohaOutputs flips only the right gripper."""
    ds, repo = _aloha(tmp_path)
    ts._edit(repo, "src/openpi/policies/aloha_policy.py", "        return {\"actions\": _encode_actions(",
             "        actions[:, 13] = 1.1 - actions[:, 13]\n        return {\"actions\": _encode_actions(")
    r = _pi(ds, repo)
    assert r.status != "ok" or any("right_gripper" in x or "column 13" in x for x in [*r.lines, *r.warnings]), (r.lines, r.warnings)


def test_what_the_aloha_input_class_itself_does_is_replayed(tmp_path):
    """A flip in AlohaInputs.__call__ counts, not only what its two helper functions do."""
    ds, repo = _aloha(tmp_path)
    ts._edit(repo, "src/openpi/policies/aloha_policy.py", '            inputs["actions"] = actions\n',
             '            actions[:, 6] = 1.1 - actions[:, 6]\n            inputs["actions"] = actions\n')
    r = _pi(ds, repo)
    assert r.status != "ok", r.lines


def test_a_setting_that_is_not_a_plain_value_is_not_replaced_by_the_default(tmp_path):
    """AlohaOutputs(adapt_to_pi=ADAPT), with ADAPT = False above: the class default, True, isn't what runs."""
    ds, repo = _aloha(tmp_path)
    ts._edit(repo, CONFIG, "AlohaOutputs(adapt_to_pi=self.adapt_to_pi)", "AlohaOutputs(adapt_to_pi=ADAPT)")
    r = _pi(ds, repo)
    assert r.status != "ok", r.lines


def test_norm_stats_with_another_spread_do_not_match(tmp_path):
    """The stats have the right mean and 50 times the spread, so the model is taught almost nothing."""
    ds = other._make_libero_ds(str(tmp_path / "ds"), close_val=1.0, open_val=-1.0)
    ds, repo = _aloha(tmp_path)
    x = np.concatenate([e.action for e in ds.episodes])
    x[:, [6, 13]] = 0.5 + 0.1 * x[:, [6, 13]]
    p = tmp_path / "norm_stats.json"

    def verdict(std):
        p.write_text(json.dumps({"norm_stats": {"actions": {"mean": x.mean(0).tolist(), "std": std.tolist()}}}))
        return _pi(ds, repo, norm_stats_path=str(p))
    assert verdict(x.std(0)).status == "ok"
    r = verdict(50 * x.std(0) + 1)
    assert r.status != "ok" or "match" not in r.lines[-1].split("not checked")[0], r.lines


def test_norm_stats_of_a_robot_with_fewer_joints_do_not_match(tmp_path):
    """Stats of one arm (7 numbers) for a recording of two arms (14)."""
    ds, repo = _aloha(tmp_path)
    x = np.concatenate([e.action for e in ds.episodes])
    x[:, [6, 13]] = 0.5 + 0.1 * x[:, [6, 13]]
    p = tmp_path / "norm_stats.json"
    p.write_text(json.dumps({"norm_stats": {"actions": {"mean": x.mean(0)[:7].tolist(), "std": x.std(0)[:7].tolist()}}}))
    r = _pi(ds, repo, norm_stats_path=str(p))
    assert r.status != "ok" or "match" not in r.lines[-1].split("not checked")[0], r.lines


SIMPLE = '''
_CONFIGS = [TrainConfig(name="pi0_simple", data=SimpleDataConfig(
    repo_id="me/x",
    data_transforms=lambda model: _transforms.Group(
        inputs=[libero_policy.LiberoInputs(), _transforms.DeltaActions(_transforms.make_bool_mask(7))],
        outputs=[libero_policy.LiberoOutputs()],
    )))]
'''


def test_delta_actions_in_a_simple_data_config_are_not_dropped(tmp_path):
    """SimpleDataConfig with DeltaActions on all 7 values and no AbsoluteActions: the gripper is taught as 0 both ways."""
    ds = other._make_libero_ds(str(tmp_path / "ds"), close_val=1.0, open_val=-1.0)
    for e in ds.episodes:
        e.signals["observation.state"][:, 6] = e.signals["action"][:, 6]
    repo = other._write_mini_openpi_repo(tmp_path / "pi")
    ts._put(repo, CONFIG, SIMPLE)
    r = check_openpi(ds, str(repo), "pi0_simple", closes_at=1.0)
    assert r.status != "ok", r.lines


@pytest.mark.parametrize("edits, allowed", [
    ([("aloha_policy.AlohaInputs(adapt_to_pi=self.adapt_to_pi)", "aloha_policy.AlohaInputs(self.adapt_to_pi)")], "ok"),
    ([("aloha_policy.AlohaInputs(adapt_to_pi=self.adapt_to_pi)", "aloha_policy.AlohaInputs(False)")], "unknown"),
    ([("AlohaInputs(adapt_to_pi=self.adapt_to_pi)", "AlohaInputs(adapt_to_pi=self.adapt_to_pi), FlipGripper()")], "unknown"),
    ([("AlohaInputs(adapt_to_pi=self.adapt_to_pi)", "AlohaInputs(adapt_to_pi=self.adapt_to_pi), mine")], "unknown"),
    ([("    adapt_to_pi: bool = True", "    adapt_to_pi: bool = ADAPT"), ("AlohaOutputs(adapt_to_pi=self.adapt_to_pi)", "AlohaOutputs()")],
     "unknown"),
])
def test_every_transform_an_openpi_config_names_counts(tmp_path, edits, allowed):
    ds, repo = _aloha(tmp_path)
    for old, new in edits:
        ts._edit(repo, CONFIG, old, new)
    r = _pi(ds, repo)
    assert r.status == allowed, r.lines


# ---- GR00T

def test_a_modality_json_that_names_a_column_past_the_end_is_not_ok(tmp_path):
    """meta/modality.json says the gripper is column 7 of 7 (0 to 6). GR00T would read nothing there."""
    ds = other._make_libero_ds(str(tmp_path / "ds"), close_val=0.0, open_val=1.0)
    ts._put(ds.root, "meta/modality.json", json.dumps({"action": {"gripper": {"start": 7, "end": 8}}}))
    r = check_groot(ds, str(other._write_mini_groot_repo(tmp_path / "gr")), closes_at=0.0)
    assert r.status != "ok", r.lines


def test_an_edit_before_the_groot_action_is_put_together_is_not_overlooked(tmp_path):
    """LiberoEnv.step() flips action["action.gripper"] in the line above np.concatenate."""
    ds = other._make_libero_ds(str(tmp_path / "ds"), close_val=0.0, open_val=1.0)
    repo = other._write_mini_groot_repo(tmp_path / "gr")
    ts._edit(repo, "gr00t/eval/sim/LIBERO/libero_env.py", "        action_vector = np.concatenate(",
             '        action["action.gripper"] = 1.0 - action["action.gripper"]\n        action_vector = np.concatenate(')
    r = check_groot(ds, str(repo), closes_at=0.0)
    assert r.status != "ok", r.lines


def test_a_sign_inside_the_groot_concatenate_is_not_overlooked(tmp_path):
    """np.concatenate([... 1 - action["action.gripper"]]) flips the gripper in the very line that builds the action."""
    ds = other._make_libero_ds(str(tmp_path / "ds"), close_val=0.0, open_val=1.0)
    repo = other._write_mini_groot_repo(tmp_path / "gr")
    ts._edit(repo, "gr00t/eval/sim/LIBERO/libero_env.py", '[action["action.gripper"]]', '[1.0 - action["action.gripper"]]')
    r = check_groot(ds, str(repo), closes_at=0.0)
    assert r.status != "ok", r.lines


# ---- LeRobot

@pytest.mark.parametrize("key,field,size", [("observation.state", "input_features", 6), ("action", "output_features", 7)])
def test_a_policy_for_another_number_of_joints_does_not_match(tmp_path, key, field, size):
    """The policy takes 6 joint readings (or gives 7 commands), and the dataset has 16 (12)."""
    policy, ds = wt._make_fake_policy(tmp_path / "p"), wt._make_fake_dataset(tmp_path / "d", tasks=["OpenDrawer"])
    p = tmp_path / "p" / "config.json"
    doc = json.loads(p.read_text())
    doc["type"] = "act"          # it takes exactly the numbers it was trained on
    doc[field][key]["shape"] = [size]
    p.write_text(json.dumps(doc))
    r = check_lerobot(ds, policy, skip_video=True)
    assert r.status != "ok", r.lines


def test_two_cameras_that_look_the_same_are_not_called_right():
    """The best and the next best order fit equally well, so nothing shows that the cameras are the right way round."""
    img = {c: np.full((12, 16, 3), 100.0) for c in "ab"}
    img["b"] = img["a"] + 0.01
    res = _score_camera_assignment(["a", "b"], {"a": 0.5, "b": 0.5}, img, ["x", "y"], {"x": 0.5, "y": 0.5},
                                   {"x": img["a"] + 40, "y": img["b"] + 40}, {"a": "x", "b": "y"})
    assert res["verdict"] != "ok", res


@pytest.mark.parametrize("said", [{"eval_prompt": "OpenDrawer"}, {"eval_dataset": True}], ids=["prompt", "dataset"])
def test_a_policy_that_does_not_say_what_it_was_trained_on_is_not_ok(tmp_path, said):
    """Without train_config.json the task text (and the cameras) can only be compared with the dataset you pass in, so with itself."""
    policy, ds = wt._make_fake_policy(tmp_path / "p"), wt._make_fake_dataset(tmp_path / "d", tasks=["OpenDrawer"])
    if "eval_dataset" in said:
        said = {"eval_dataset": ds}
    r = check_lerobot(ds, policy, skip_video=True, **said)
    assert r.status != "ok" or "task text" not in r.lines[-1].split("not checked")[0], r.lines


def test_a_policy_that_fills_up_a_shorter_state_can_not_be_judged_by_its_size(tmp_path):
    """SmolVLA pads what it gets to 32 numbers, so 6 against 16 may be fine. That is not a mismatch, and not an OK."""
    policy, ds = wt._make_fake_policy(tmp_path / "p"), wt._make_fake_dataset(tmp_path / "d", tasks=["OpenDrawer"])
    p = tmp_path / "p" / "config.json"
    doc = json.loads(p.read_text())
    doc["type"] = "smolvla"
    doc["input_features"]["observation.state"]["shape"] = [6]
    p.write_text(json.dumps(doc))
    r = check_lerobot(ds, policy, skip_video=True)
    assert r.status == "unknown" and "6" in r.lines[-1] and "16" in r.lines[-1], r.lines


def test_the_training_set_can_be_named_on_the_command_line(tmp_path, capsys):
    """--train-dataset gives what train_config.json would have said, and the task text is then compared."""
    policy = wt._make_fake_policy(tmp_path / "p")
    ds, trained = wt._make_fake_dataset(tmp_path / "d", tasks=["OpenDrawer"]), wt._make_fake_dataset(tmp_path / "t", tasks=["CloseDrawer"])
    command = ["setup-check", ds, "--policy", policy, "--eval-prompt", "OpenDrawer", "--no-video"]
    main(command)
    assert "not checked" in capsys.readouterr().out
    assert main([*command, "--train-dataset", trained]) == 1
    assert "CloseDrawer" in capsys.readouterr().out



@pytest.mark.parametrize("folder", ["/data/robots/take3", "sets/monday/take3", "./take3", "C:\\data\\take3"])
def test_a_training_folder_of_another_computer_is_said_in_plain_words(tmp_path, folder):
    """It used to give Hugging Face's sentence about the characters a dataset name may have."""
    policy, ds = wt._make_fake_policy(tmp_path / "p", train_ds=folder), wt._make_fake_dataset(tmp_path / "d", tasks=["OpenDrawer"])
    r = check_lerobot(ds, policy, skip_video=True, eval_prompt="OpenDrawer")
    assert r.status == "unknown"
    assert any("isn't on this computer" in line and "--train-dataset" in line for line in r.lines), r.lines
