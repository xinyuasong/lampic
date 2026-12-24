"""setup-check says OK only when two ways of reading the code say so (setupcheck/two_readings.py)."""
from __future__ import annotations

import importlib

import pytest
from test_v078_no_worse_setup import ACT, RIGHT, RUN, _ds, _grips, _openpi, _openvla

from lampic.setupcheck.check import check_openvla
from lampic.setupcheck.groot import check_groot
from lampic.setupcheck.openpi import check_openpi
from lampic.setupcheck.result import SetupResult

# each sends the gripper the wrong way round, and the first look alone says OK
CONVERT = "def convert(a, invert=False):\n" + RIGHT.replace("action", "a").replace("1 - 2 * a[-1]", "2 * a[-1] - 1") + (
    "    if invert:\n        a[-1] *= -1\n    return a\n\n")
WRONG = {
    "a setting that is taken out again": CONVERT + "def run(env, a):\n    opts = {'invert': True}\n    asked = opts.pop('invert')\n"
                                         "    return env.step(convert(a, **opts))\n",
    "a method with the name of a function": "class Runner:\n    def convert(self, a, **opts):\n        a = convert(a, **opts)\n"
        "        a[-1] *= -1\n        return a\n\n    def run(self, env, a):\n        opts = {'invert': True}\n"
        "        return env.step(self.convert(a, **opts))\n\n" + CONVERT,
    "one function for single actions and for chunks": """def send(env, a, *hooks):
    result = env.step(a)
    for hook in hooks:
        hook(result)
    return result

def run(env, policy, *hooks):
    if policy.chunked:
        for a in policy.predict_actions():
            a[-1] = 2 * a[-1] - 1
            result = send(env, a, *hooks)
        return result
    else:
        a = policy.predict_action()
        a[-1] = 1 - 2 * a[-1]
        return send(env, a, *hooks)
""",
}


@pytest.mark.parametrize("name", WRONG)
def test_a_wrong_setup_does_not_pass(tmp_path, name):
    r = _openvla(tmp_path, WRONG[name])
    assert r.status == "unknown" and r.data["second_look"], r.lines


def _right(tmp_path, stack):
    if stack == "openvla":
        r = _openvla(tmp_path, RUN + ACT + RIGHT + "    env.step(action)\n")
        return r, "check", "check_openvla", lambda **k: _openvla(tmp_path, RUN + ACT + RIGHT + "    env.step(action)\n")
    repo = _openpi(tmp_path)

    def run(**k):
        return check_openpi(_ds(repo, _grips()), str(repo), "arm", **({"closes_at": 1} | k))
    return run(), "openpi", "check_openpi", run


@pytest.mark.parametrize("stack", ["openvla", "openpi"])
@pytest.mark.parametrize("second", ["mismatch", "unknown", "crash"])
def test_an_ok_needs_the_second_look(tmp_path, monkeypatch, stack, second):
    r, module, name, again = _right(tmp_path, stack)
    assert r.status == "ok" and "second_look" not in r.data, r.lines

    def older(*args, **options):
        if second == "crash":
            raise IndexError("no such column")
        return SetupResult("unknown").end(second, "something else")
    monkeypatch.setattr(importlib.import_module(f"lampic.setupcheck.before.{module}"), name, older)
    r = again()
    verdicts = [line for line in r.lines if line.startswith("verdict")]
    assert r.status == "unknown" and len(verdicts) == 1 and "CANNOT TELL" in verdicts[0], r.lines
    assert ("IndexError" if second == "crash" else "something else") in r.data["second_look"], r.data


def test_the_second_look_does_not_ask_again(tmp_path):
    asked = []

    def ask(name, lo, hi):
        asked.append(name)
        return hi
    r = _right(tmp_path, "openpi")[3](closes_at=None, ask=ask)
    assert r.status == "ok" and asked == ["gripper"], (asked, r.lines)


def test_a_flip_needs_no_second_look(tmp_path):
    r = _openvla(tmp_path, RUN + ACT + "    env.step(action)\n")
    assert r.status == "mismatch" and "second_look" not in r.data, r.lines


def test_every_stack_that_replays_code_has_the_rule():
    assert all(hasattr(f, "__wrapped__") for f in (check_openvla, check_openpi, check_groot))
