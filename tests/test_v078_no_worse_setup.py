"""0.7.8: setups that 0.7.7 judged right. Following more of a team's code must not get these wrong."""
import json

import numpy as np
import pytest

from lampic.schema import Dataset, Episode
from lampic.setupcheck.check import check_openvla
from lampic.setupcheck.groot import check_groot
from lampic.setupcheck.lerobot import check_lerobot
from lampic.setupcheck.openpi import check_openpi

SEVEN = [f"j{i}" for i in range(6)] + ["gripper"]


def _put(root, files):
    for name, text in files.items():
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return root


def _ds(root, *actions, total=None, names=SEVEN):
    eps = [Episode(i, 20, np.arange(len(a)) / 20, None, {"action": a, "observation.state": a.copy()},
                   {"action": names, "observation.state": names}, []) for i, a in enumerate(actions)]
    return Dataset(str(root), "lerobot", "v2.1", 20, eps, total_episodes=total)


SECOND = "ok at first"        # the first look says OK, the second one (setupcheck/before) doesn't, so nobody gets an OK


def _is(r, status):
    second = "its second look doesn't" in r.lines[-1]
    assert (r.status, second) == (("unknown", True) if status == SECOND else (status, False)), r.lines


def _grips(first=0.0, last=1.0):
    a = np.zeros((40, 7))
    a[:20, 6], a[20:, 6] = first, last
    return a


# ---- GR00T: the parts of the action have more than one number

BLOCKS = """
import numpy as np
class LiberoEnv:
    def step(self, action):
        action_vector = np.concatenate([{}])
        {}
        return self._env.step(action_vector)
"""
FLIP, NOTHING = "action_vector[6:] *= -1", "action_vector = action_vector.copy()"


@pytest.mark.parametrize("parts", ['action["xyz"], action["rpy"], action["gripper"]', 'action["arm"], action["gripper"]',
                                   ", ".join(f'action["{k}"]' for k in ("x", "y", "z", "roll", "pitch", "yaw", "gripper"))],
                         ids=["position and rotation", "one arm part", "seven parts"])
@pytest.mark.parametrize("edit", [FLIP, NOTHING], ids=["flipped", "right"])
def test_a_groot_action_in_parts_has_seven_numbers(tmp_path, parts, edit):
    repo = _put(tmp_path, {"gr00t/eval/sim/LIBERO/libero_env.py": BLOCKS.format(parts, edit)})
    r = check_groot(_ds(repo, _grips(-1, 1)), str(repo), closes_at=1)
    assert (r.status == "ok") == (edit is NOTHING), r.lines


def test_the_modality_json_says_how_long_each_part_of_a_groot_action_is(tmp_path):
    """Four parts can't share six numbers evenly."""
    spec = {"action": {"xyz": {"start": 0, "end": 3}, "gripper": {"start": 6, "end": 7}}
            | {k: {"start": i, "end": i + 1} for i, k in enumerate(("roll", "pitch", "yaw"), 3)}}
    text = BLOCKS.format(", ".join(f'action["action.{k}"]' for k in ("xyz", "roll", "pitch", "yaw", "gripper")), FLIP)
    repo = _put(tmp_path, {"gr00t/eval/sim/LIBERO/libero_env.py": text})
    assert check_groot(_ds(repo, _grips(-1, 1)), str(repo), closes_at=1).status == "unknown"
    _put(tmp_path, {"examples/LIBERO/modality.json": json.dumps(spec)})
    r = check_groot(_ds(repo, _grips(-1, 1)), str(repo), closes_at=1)
    assert r.status == "mismatch", r.lines


ASIDE = """
def get_position(action):
    return action[{!r}]
"""


@pytest.mark.parametrize("edit", ["action_vector[3:6] *= -1", "action_vector[6:] *= -1"], ids=["the arm", "the gripper"])
@pytest.mark.parametrize("part", ["arm", "xyz"])
def test_a_part_that_only_other_code_reads_does_not_change_how_long_the_parts_are(tmp_path, part, edit):
    """With "xyz" counted as a part of its own, columns 3 to 5 would hold the gripper and the turned one passes."""
    spec = {"action": {"arm": {"start": 0, "end": 6}, "gripper": {"start": 6, "end": 7}}}
    script = BLOCKS.format('action["arm"], action["gripper"]', edit) + ASIDE.format(part)
    repo = _put(tmp_path, {"gr00t/eval/sim/LIBERO/libero_env.py": script, "examples/LIBERO/modality.json": json.dumps(spec)})
    right = check_groot(_ds(repo, _grips(-1, 1)), str(repo), closes_at=1)
    turned = check_groot(_ds(repo, _grips(-1, 1)), str(repo), closes_at=-1)
    assert [right.status, turned.status] == ["ok", "mismatch"][::1 if "3:6" in edit else -1], right.lines
    (repo / "examples/LIBERO/modality.json").unlink()       # nothing says how long the parts are
    r = check_groot(_ds(repo, _grips(-1, 1)), str(repo), closes_at=1)
    assert r.status == ("unknown" if part == "xyz" else right.status), r.lines


def test_a_note_with_the_name_of_a_part_is_no_part(tmp_path):
    script = BLOCKS.format('action["xyz"], action["rpy"], action["gripper"]', FLIP + '\n        note = {"arm": action_vector[:6]}')
    repo = _put(tmp_path, {"gr00t/eval/sim/LIBERO/libero_env.py": script + ASIDE.format("arm")})
    r = check_groot(_ds(repo, _grips(-1, 1)), str(repo), closes_at=1)
    assert r.status == "unknown", r.lines
    _put(tmp_path, {"meta/modality.json": json.dumps({"action": {k: {"start": i, "end": j} for k, i, j in (
        ("xyz", 0, 3), ("rpy", 3, 6), ("gripper", 6, 7))}})})
    r = check_groot(_ds(repo, _grips(-1, 1)), str(repo), closes_at=1)
    assert r.status == "mismatch", r.lines


def test_a_function_that_the_action_goes_through_is_no_other_code(tmp_path):
    limit = '\ndef limit(action):\n    action["xyz"][:] = np.clip(action["xyz"], -1, 1)\n    return action\n'
    script = BLOCKS.format('limit(action)["xyz"], action["rpy"], action["gripper"]', NOTHING) + limit
    repo = _put(tmp_path, {"gr00t/eval/sim/LIBERO/libero_env.py": script})
    r = check_groot(_ds(repo, _grips(-1, 1)), str(repo), closes_at=1)
    assert r.status == "ok", r.lines

# ---- OpenPI

SIMPLE = """
cfg = TrainConfig(name="arm", {}data=SimpleDataConfig(
    data_transforms=lambda model_config: Group(
        inputs=[arm_policy.Inputs()], outputs=[arm_policy.Outputs()])))
"""
POLICY = """
class Inputs:
    {}
    def __call__(self, d):
        {}
        return d
class Outputs:
    def __call__(self, d):
        return {{"actions": d["actions"]{}}}
"""


PLAIN = SIMPLE.format("")


def _openpi(root, config=PLAIN, field="", body="pass", out=""):
    return _put(root, {"src/openpi/training/config.py": config,
                       "src/openpi/policies/arm_policy.py": POLICY.format(field, body, out)})


SWITCH = """
class ArmData(DataConfigFactory):
    restore: bool = {}
    def create(self, assets_dirs, model_config):
        group = Group(inputs=[arm_policy.Inputs()], outputs=[arm_policy.Outputs()])
        mask = make_bool_mask({})
        group = group.push(inputs=[DeltaActions(mask)], outputs=[AbsoluteActions(mask)] if {} else [])
        return dataclasses.replace(self.create_base_config(assets_dirs, model_config), data_transforms=group)
cfg = TrainConfig(name="arm", data=ArmData())
"""


@pytest.mark.parametrize("on, test, status", [("False", "self.restore", "mismatch"), ("True", "self.restore", SECOND),
                                              ("False", "os.environ.get('RESTORE')", "unknown")])
def test_a_transform_behind_a_switch_counts_only_when_the_switch_is_on(tmp_path, on, test, status):
    """DeltaActions covers the gripper too, so without AbsoluteActions every command that rests becomes 0."""
    repo = _openpi(tmp_path, SWITCH.format(on, "7", test))
    r = check_openpi(_ds(repo, _grips()), str(repo), "arm", closes_at=1)
    _is(r, status)


@pytest.mark.parametrize("field, bad", [('model_type: str = "PI05"', True), ('model_type: str = "PI0"', False), ("model_type: str", False)])
def test_the_policys_own_model_type_is_used(tmp_path, field, bad):
    body = 'd["actions"][:, -1] = 1 - d["actions"][:, -1] if self.model_type == "PI05" else d["actions"][:, -1]'
    repo = _openpi(tmp_path, SIMPLE.format("model=Pi0Config(pi05=True), "), field, body)
    r = check_openpi(_ds(repo, _grips()), str(repo), "arm", closes_at=1)
    assert (r.status != "ok") == bad, r.lines


@pytest.mark.parametrize("out, status", [("[:8]", "ok"), ("[:8, :7]", "ok"), ("[::2]", SECOND)])
def test_a_policy_that_sends_the_first_few_commands_is_replayed(tmp_path, out, status):
    repo = _openpi(tmp_path, out=out)
    r = check_openpi(_ds(repo, _grips()), str(repo), "arm", closes_at=1)
    _is(r, status)


@pytest.mark.parametrize("out", ["[:8]", "[::2]", "[1:9]"])
def test_a_joint_that_comes_back_changed_is_seen_when_not_every_command_is_sent(tmp_path, out):
    a = _grips()
    a[:, 0] = np.linspace(-1, 1, 40)
    repo = _openpi(tmp_path, body='d["actions"][:, 0] *= 2', out=out)
    r = check_openpi(_ds(repo, a), str(repo), "arm", closes_at=1)
    assert r.status == "unknown" and (out == "[1:9]" or "j0" in "\n".join(r.lines)), r.lines


def test_a_gripper_that_deploy_sends_as_a_difference_is_not_ok(tmp_path):
    """The recorded state doesn't follow the command, so the differences keep the direction and only the numbers are wrong."""
    config = SWITCH.format("True", "7", "self.restore").replace("AbsoluteActions(mask)", "AbsoluteActions(make_bool_mask(6, -1))")
    repo = _openpi(tmp_path, config)
    ds = _ds(repo, _grips())
    ds.episodes[0].state[:, 6] = 0.4 * ds.episodes[0].state[:, 6]
    r = check_openpi(ds, str(repo), "arm", closes_at=1)
    assert r.status == "unknown" and "AbsoluteActions" in r.lines[-1], r.lines


def _quiet_first():
    x = np.linspace(-1, 1, 40)
    return [np.column_stack([s * x, -s * x, (x > 0).astype(float)]) for s in (0.02, 0.8)]


def test_norm_stats_of_the_whole_set_fit_a_part_of_it(tmp_path):
    """The episode that was read moves far less than the one that wasn't. When everything was read, that is no excuse."""
    acts = _quiet_first()
    every = np.concatenate(acts)
    repo = _openpi(tmp_path)
    p = repo / "norm_stats.json"
    p.write_text(json.dumps({"norm_stats": {"actions": {"mean": every.mean(0).tolist(), "std": every.std(0).tolist()}}}), encoding="utf-8")

    def check(actions, total):
        ds = _ds(repo, *actions, total=total, names=["shoulder", "elbow", "gripper"])
        return check_openpi(ds, str(repo), "arm", closes_at=1, norm_stats_path=str(p))
    assert check(acts, 2).status == "ok"
    part = check(acts[:1], 2)
    assert part.status == "ok" and any("1 of 2 episodes" in w for w in part.warnings), (part.lines, part.warnings)
    assert check(acts[:1], 1).status == "mismatch"


# ---- OpenVLA

DATA = {"prismatic/vla/datasets/rlds/utils/data_utils.py": "",
        "prismatic/vla/datasets/rlds/oxe/transforms.py":
            'def keep(t): return t\nOXE_STANDARDIZATION_TRANSFORMS = {"demo": keep}\n'}
EVAL = "experiments/robot/libero/run_libero_eval.py"
RIGHT = "    action[-1] = 1 - 2 * action[-1]\n"


def _openvla(root, script=None, transforms=""):
    files = dict(DATA)
    files["prismatic/vla/datasets/rlds/oxe/transforms.py"] = transforms or DATA["prismatic/vla/datasets/rlds/oxe/transforms.py"]
    _put(root, files | ({EVAL: script} if script else {}))
    return check_openvla(_ds(root, _grips()), str(root), "demo", env="libero" if script else None, closes_at=0)


@pytest.mark.parametrize("extra", ["'''Transforms in OXE_STANDARDIZATION_TRANSFORMS.'''\n", 'print("OXE_STANDARDIZATION_TRANSFORMS")\n',
                                   "print(len(OXE_STANDARDIZATION_TRANSFORMS))\n"])
def test_a_line_that_only_names_the_table_of_transforms_does_not_change_it(tmp_path, extra):
    table = DATA["prismatic/vla/datasets/rlds/oxe/transforms.py"]
    r = _openvla(tmp_path, transforms=table + extra if extra.startswith("print") else extra + table)
    assert r.status == "ok", r.lines


@pytest.mark.parametrize("extra", ["OXE_STANDARDIZATION_TRANSFORMS.pop('demo')\n", "register(OXE_STANDARDIZATION_TRANSFORMS)\n"])
def test_a_line_that_may_change_the_table_of_transforms_does(tmp_path, extra):
    r = _openvla(tmp_path, transforms=DATA["prismatic/vla/datasets/rlds/oxe/transforms.py"] + extra)
    assert r.status == "unknown", r.lines


INVERT = "def invert(a):\n    a[-1] = -a[-1]\n    return a\n\n"
RUN = "def run(env, policy, obs):\n"
QUEUE = ("import numpy as np\nfrom collections import deque\n\n" + RUN + "    chunk = policy.predict_actions(obs)\n{}"
         "    queue = deque()\n    queue.extend(chunk)\n    action = np.clip(queue.popleft(), -1, 1)\n" + RIGHT + "    env.step(action)\n")
LIMITS = "[-.1, -.1, -.1, -.5, -.5, -.5, 0], [.1, .1, .1, .5, .5, .5, 1]"
BATCH = "import numpy as np\n\ndef predict_actions(policy, obs):\n    return policy.predict_action(obs)[None, :]\n\n" + RUN
SEND = "def send(env, action):\n" + RIGHT + "    env.step(action)\n\n"
SENDS = "def send(env, action, *, show=False):\n    return env.step(action)\n\n"
ACT = "    action = policy.predict_action(obs)\n"
OWN = "def send(env, action, **kwargs):\n    if kwargs['turn']:\n        action[-1] *= -1\n    env.step(action)\n\n"
POST = "def post(action, turn=True):\n    if turn:\n        action[-1] = 1 - 2 * action[-1]\n    return action\n\n"
OTHER = "def preview(env, policy, obs):\n" + ACT + RIGHT + "    return send(env, action)\n"
SCRIPTS = {
    "a function in place, then copied": (INVERT + RUN + "    action = policy.predict_action(obs)\n" + RIGHT
                                         + "    action = invert(action).copy()\n    env.step(action)\n", "mismatch"),
    "the same twice": (INVERT + RUN + "    action = policy.predict_action(obs)\n" + RIGHT
                       + "    action = invert(invert(action).copy()).copy()\n    env.step(action)\n", "ok"),
    "a queue whose chunk was flipped": (QUEUE.format("    chunk[:, -1] = 1 - chunk[:, -1]\n"), "unknown"),
    "a queue": (QUEUE.format(""), "ok"),
    "a name with a type and no value": ("import numpy as np\n\ndef get_action(policy, obs):\n    action: np.ndarray\n"
                                        "    action = policy.predict_action(obs)\n    return action\n\n" + RUN
                                        + "    action = get_action(policy, obs)\n" + RIGHT + "    env.step(action)\n", "ok"),
    "the same in the loop": ("import numpy as np\n\n" + RUN + "    action: np.ndarray\n    action = policy.predict_action(obs)\n"
                             + RIGHT + "    env.step(action)\n", "ok"),
    "the same in front of a queue": (QUEUE.format("").replace("    chunk = ", "    queue: deque\n    chunk: np.ndarray\n    chunk = "), "ok"),
    "the first of a batch, clipped": (BATCH + f"    action = np.clip(predict_actions(policy, obs)[0], {LIMITS})\n" + RIGHT
                                      + "    env.step(action)\n", "ok"),
    "the first of a batch, clipped, wrong": (BATCH + f"    action = np.clip(predict_actions(policy, obs)[0], {LIMITS})\n"
                                             "    env.step(action)\n", "mismatch"),
    "a tensor of the first of a batch": (BATCH + "    action = 1.0 * np.asarray(predict_actions(policy, obs)[0])\n" + RIGHT
                                         + "    env.step(action)\n", "ok"),
    "a helper that sends": (SEND + RUN + "    action = policy.predict_action(obs)\n    send(env, action)\n", "ok"),
    "a helper that gets the call": (SEND + RUN + "    send(env, policy.predict_action(obs))\n", "ok"),
    "a helper that gets it by name": (SEND + RUN + "    a = policy.predict_action(obs)\n    send(env=env, action=a)\n", "ok"),
    "a helper that also sends the waiting steps": (SEND + "WAIT = [0, 0, 0, 0, 0, 0, 1]\n\n" + RUN + "    for _ in range(10):\n"
                                                   "        send(env, WAIT)\n    action = policy.predict_action(obs)\n"
                                                   "    send(env, action)\n", "ok"),
    "a helper that gets a flipped one": (SEND + RUN + "    action = policy.predict_action(obs)\n    action[-1] = 1 - action[-1]\n"
                                         "    send(env, action)\n", "mismatch"),
    "two helpers that call each other": ("def send(env, action):\n    env.step(action)\n    again(env, action)\n\n"
                                         "def again(env, action):\n    send(env, action)\n", "unknown"),
    "a helper that two places call": (SEND + RUN + "    action = policy.predict_action(obs)\n    if obs:\n"
                                      "        action[-1] = 1 - action[-1]\n        send(env, action)\n    else:\n"
                                      "        send(env, action)\n", "unknown"),
    **{f"a helper that {name} and another place call": (SENDS + RUN + ACT + f"    {line}\n        pass\n\n" + OTHER, "unknown")
       for name, line in (("a condition", "if send(env, action)[2]:"), ("a while", "while not send(env, action)[2]:"),
                          ("a for", "for x in send(env, action):"), ("a with", "with send(env, action):"))},
    "a helper that only a condition calls": (SENDS + RUN + ACT + RIGHT + "    if send(env, action)[2]:\n        pass\n", "unknown"),
    "a helper that gets who knows what": (SENDS + RUN + ACT + RIGHT + "    send(env, action)\n    send(*obs)\n", "unknown"),
    "a helper that gets who knows what by name": (SENDS + RUN + ACT + RIGHT + "    send(env, action)\n    send(env, **obs)\n", "unknown"),
    "a helper with more settings": (SENDS + RUN + ACT + RIGHT + "    send(env, action, **obs)\n", SECOND),
    "a helper with callbacks": (SENDS + RUN + ACT + RIGHT + "    send(env, action, *obs)\n", SECOND),
    "a helper that gets only fixed actions with callbacks": (SENDS + RUN + "    send(env, WAIT, *obs)\n" + ACT + RIGHT + "    send(env, action)\n", SECOND),
    "a helper that reads its own settings": (OWN + RUN + ACT + RIGHT + "    kwargs = {'turn': False}\n    send(env, action, **kwargs)\n", "unknown"),
    "a helper that reads a name of its own": (OWN.replace("**kwargs", "turn=True").replace("kwargs['turn']", "turn") + RUN + ACT + RIGHT
                                              + "    turn = False\n    send(env, action)\n", "unknown"),
    **{f"settings that {name} the action": (POST + RUN + ACT + f"    opts = {{'turn': {on}}}\n    env.step(post(action, **opts))\n", status)
       for name, on, status in (("turn", True, "ok"), ("leave", False, "mismatch"))},
    "settings that nobody knows": (POST + RUN + ACT + "    env.step(post(action, **obs))\n", "unknown"),
    "a step in a condition, and a right one": (RUN + ACT + "    if env.step(action)[2]:\n        pass\n" + ACT + RIGHT + "    env.step(action)\n", "unknown"),
    "a waiting step in a condition": (RUN + "    if env.step(WAIT)[2]:\n        pass\n" + ACT + RIGHT + "    env.step(action)\n", "ok"),
}


@pytest.mark.parametrize("name", SCRIPTS)
def test_an_eval_script_is_judged_by_what_the_robot_gets(tmp_path, name):
    script, status = SCRIPTS[name]
    _is(_openvla(tmp_path, script), status)


# ---- LeRobot

@pytest.mark.parametrize("prompt", ["Close the drawer", "  ", "Open the drawer"])
def test_a_prompt_that_could_not_be_compared_does_not_pass(tmp_path, prompt):
    """The checkpoint doesn't name its training set, and the prompt was given to be compared."""
    key = "observation.state"
    ds, policy = tmp_path / "training", tmp_path / "policy"
    _put(tmp_path, {
        "training/meta/info.json": json.dumps({"features": {key: {"dtype": "float32", "shape": [6]}}}),
        "training/meta/tasks.jsonl": json.dumps({"task_index": 0, "task": "Open the drawer"}) + "\n",
        "policy/config.json": json.dumps({"type": "smolvla", "input_features": {key: {"type": "STATE", "shape": [6]}}})})
    r = check_lerobot(str(ds), str(policy), eval_prompt=prompt)
    assert r.status == "unknown", r.lines
    assert ("empty" if not prompt.strip() else "--train-dataset") in "\n".join(r.lines), r.lines
    r = check_lerobot(str(ds), str(policy), eval_prompt=prompt, train_dataset=str(ds))
    assert r.status == {"C": "mismatch", " ": "unknown", "O": "ok"}[prompt[0]], r.lines
