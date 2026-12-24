"""diff-runs, watch, Zarr, HDF5 and output folders: two different runs are never called the same, a crash in Lampic never
costs a take, and nothing is left out of a dataset without a word."""
import io
import json
import os

import numpy as np
import pytest
import test_setup_check as ov
import test_v073_diff as td
import test_v073_setup as ts
import test_wpD as wp

from lampic._paths import windows_refuses
from lampic.loaders import load

pair, openvla, libero_like = td.pair, td.openvla, ov.libero_like
STATS = "policy_postprocessor_step_0_unnormalizer_processor.safetensors"


# ---- diff-runs

def test_the_same_code_a_line_further_down_is_the_same(openvla, tmp_path):
    """One more import at the top moves every line number."""
    a, b = ov.fake_openvla(tmp_path / "a"), ov.fake_openvla(tmp_path / "b")
    for rel in (ts.TRANSFORMS_REL, ts.EVAL_REL):
        ts._put(b, rel, b"import os\n" + ts._get(b, rel))
    rows, rc = openvla(a, b)
    assert rc == 0, {k: (r["status"], r["good"], r["bad"]) for k, r in rows.items()}


def test_a_transform_that_changes_the_arm_is_not_the_same(openvla, tmp_path):
    """The bad run's transform doubles the six arm values. Its gripper is right."""
    a, b = ov.fake_openvla(tmp_path / "a"), ov.fake_openvla(tmp_path / "b")
    ts._edit(b, ts.TRANSFORMS_REL, 'trajectory["action"][:, :-1],', '2 * trajectory["action"][:, :-1],')
    rows, rc = openvla(a, b)
    row = rows["Action transform"]
    assert row["status"] != "same" or "gripper" in row["setting"].lower(), row


def test_two_folders_with_one_name_are_two_datasets(pair):
    """Each run file names `data`, beside itself, and the two folders hold different recordings."""
    for side, run in (("g", pair.good_run), ("b", pair.bad_run)):
        d = pair.root / side
        wp._make_lerobot_dataset(d / "data")
        run["dataset"] = "data"
        (d / "run.json").write_text(json.dumps(run))
    info = pair.root / "b" / "data" / "meta" / "info.json"
    doc = json.loads(info.read_text())
    doc["fps"] = 30
    info.write_text(json.dumps(doc))
    from lampic.diff_runs import diff_runs
    out, rc = diff_runs(str(pair.root / "g" / "run.json"), str(pair.root / "b" / "run.json"), str(pair.root / "out"))
    row = next(r for r in out["rows"] if r["setting"] == "Input dataset")
    assert row["status"] != "same", row


def test_two_revisions_of_a_dataset_are_a_difference_for_openvla(openvla, tmp_path):
    """The two run files name revision v1 and v2 of one dataset."""
    from lampic.diff_runs import diff_runs

    openvla(ov.fake_openvla(tmp_path / "a"), ov.fake_openvla(tmp_path / "b"))
    for n, rev in (("g", "v1"), ("b", "v2")):
        p = tmp_path / f"{n}.json"
        p.write_text(json.dumps({**json.loads(p.read_text()), "revision": rev}))
    doc, rc = diff_runs(str(tmp_path / "g.json"), str(tmp_path / "b.json"), str(tmp_path / "out"))
    assert rc == 1, [(r["setting"], r["status"], r["good"]) for r in doc["rows"]]


def _stats(pair, side, name, **tensors):
    wp._write_safetensors(getattr(pair, side) / name, {k.replace("__", "."): np.array(v, dtype=np.float32) for k, v in tensors.items()})


def test_stats_for_the_output_that_only_one_run_has_are_a_difference(pair):
    """The bad run has no stats to turn the model's output into commands."""
    _stats(pair, "good", STATS, action__mean=[9.0], action__std=[1.0])
    pair.diff()
    assert pair.rows["Normalization stats"]["status"] != "same", pair.rows["Normalization stats"]


def test_a_missing_std_is_a_difference(pair):
    """The bad run's stats have a mean and no std."""
    _stats(pair, "good", STATS, action__mean=[0.0], action__std=[2.0])
    _stats(pair, "bad", STATS, action__mean=[0.0])
    pair.diff()
    assert pair.rows["Normalization stats"]["status"] != "same", pair.rows["Normalization stats"]


def test_an_infinite_std_is_a_difference(pair):
    """std is inf in the bad run, which makes every input 0."""
    _stats(pair, "good", STATS, action__std=[1.0])
    _stats(pair, "bad", STATS, action__std=[np.inf])
    pair.diff()
    assert pair.rows["Normalization stats"]["status"] != "same", pair.rows["Normalization stats"]


def test_a_state_that_comes_from_another_column_is_a_difference(pair):
    """The good checkpoint feeds observation.joints into observation.state, the bad one observation.ee_pose."""
    for p, col in ((pair.good, "joints"), (pair.bad, "ee_pose")):
        f = p / "policy_preprocessor.json"
        doc = json.loads(f.read_text())
        doc["steps"][0]["config"]["rename_map"][f"observation.{col}"] = "observation.state"
        f.write_text(json.dumps(doc))
    pair.diff()
    assert pair.rc == 1, [(k, r["status"]) for k, r in pair.rows.items()]


def test_the_quantiles_that_a_newer_lerobot_adds_are_no_difference(pair):
    """Newer versions save q01 and q99 too. A policy that scales with mean and std doesn't use them."""
    _stats(pair, "good", STATS, action__mean=[0.5], action__std=[2.0])
    _stats(pair, "bad", STATS, action__mean=[0.5], action__std=[2.0], action__q01=[-3.0], action__q99=[3.0])
    pair.diff()
    assert pair.rows["Normalization stats"]["status"] == "same", pair.rows["Normalization stats"]


def test_one_folder_written_in_two_ways_is_one_dataset(pair):
    pair.good_run["dataset"], pair.bad_run["dataset"] = str(pair.ds), os.path.join(str(pair.ds), "..", pair.ds.name)
    pair.diff()
    assert pair.rows["Input dataset"]["status"] == "same", pair.rows["Input dataset"]


def test_eval_code_that_changes_the_arm_is_not_the_same(openvla, tmp_path):
    """The bad run's eval script sends the arm half as far. Its gripper is right."""
    a, b = ov.fake_openvla(tmp_path / "a"), ov.fake_openvla(tmp_path / "b")
    ts._edit(b, ts.EVAL_REL, "        obs, reward, done, info = env.step(", "        action[:6] *= 0.5\n        obs, reward, done, info = env.step(")
    rows, rc = openvla(a, b)
    assert rc == 1 and rows["Deploy code"]["status"] == "differs" and rows["Action transform"]["status"] == "same", rows


# ---- watch

def _screen(reason, label=None):
    from rich.console import Console

    from lampic.live.supervisor import EpisodeSummary, LiveSupervisor
    from lampic.live.ui import OperatorUI

    out, sup = io.StringIO(), LiveSupervisor("x")
    s = EpisodeSummary(episode=0, label=label, duration_s=1.0, audit_s=0.1, verdict="fail", reason=reason)
    sup.records.append(s)
    OperatorUI(console=Console(file=out, width=200)).show_episode(sup, s)
    return out.getvalue()


def test_the_operator_sees_the_whole_name_of_a_joint(tmp_path):
    """A joint called arm[left] is no colour for the terminal library."""
    assert "arm[left] stuck at 0.0" in _screen("arm[left] stuck at 0.0")


def test_a_name_with_a_slash_in_brackets_does_not_stop_the_watch(tmp_path):
    """cmd[/left] would end `lampic watch` in the middle of a shift."""
    assert "stuck" in _screen("cmd[/left] stuck at 0.0")


def test_a_check_that_crashed_does_not_throw_a_take_away(tmp_path, monkeypatch):
    """--fail-on warn with --no-prompt discards a take with a warning, but not when the warning is a bug in Lampic."""
    import synth

    from lampic.live import supervisor as sv
    from lampic.live.ui import OperatorUI

    ds = load(synth.write_v21(str(tmp_path / "d"), n_episodes=1), video=False)

    def broken(*a, **k):
        raise RuntimeError("a bug in Lampic")
    monkeypatch.setattr(sv.norm, "check_take", broken)
    s = sv.LiveSupervisor("x", video=False, fail_on="warn")
    got = s.audit_episode(ds.episodes[0])
    assert [f.code for f in got.findings] and all(f.code.endswith("check_failed") for f in got.findings), got.findings
    assert OperatorUI(prompt=False).ask_decision(got) == "keep", (got.verdict, got.reason)


# ---- Zarr and HDF5

def _zarr(root, ends, **arrays):
    def put(key, x):
        x = np.asarray(x)
        d = root / key
        d.mkdir(parents=True)
        (d / ".zarray").write_text(json.dumps({
            "zarr_format": 2, "shape": list(x.shape), "chunks": list(x.shape), "dtype": x.dtype.str, "compressor": None,
            "fill_value": 0, "order": "C", "filters": None}))
        (d / ".".join("0" * x.ndim)).write_bytes(x.tobytes())
    put("meta/episode_ends", np.array(ends, dtype=np.int64))
    for k, x in arrays.items():
        put(f"data/{k}", np.asarray(x, dtype=np.float32))
    return load(str(root), fps=10)


def _walk(n, width):
    return np.cumsum(np.random.default_rng(0).normal(0, 0.01, (n, width)), axis=0) + 1


def test_a_zarr_action_with_many_columns_is_not_dropped_in_silence(tmp_path):
    """65 commands per row (a humanoid, or a chunk of actions) are commands, not a picture."""
    pytest.importorskip("numcodecs")
    ds = _zarr(tmp_path / "a.zarr", [100], state=_walk(100, 7), action=_walk(100, 65))
    assert ds.episodes[0].action is not None or any("action" in f.message for f in ds.load_findings), ds.load_findings


def test_zarr_rows_after_the_last_episode_are_mentioned(tmp_path):
    """episode_ends stops at row 100 of 250. The 150 other rows are not checked."""
    pytest.importorskip("numcodecs")
    ds = _zarr(tmp_path / "a.zarr", [100], state=_walk(250, 7), action=_walk(250, 7))
    assert any("250" in f.message or "150" in f.message for f in ds.load_findings), ds.load_findings


@pytest.mark.parametrize("name,width", [("agent_pos", 7), ("obs", 7), ("state", 65)])
def test_a_zarr_state_under_another_name_is_used_or_mentioned(tmp_path, name, width):
    """The state is called agent_pos or obs, or has more than 64 columns."""
    pytest.importorskip("numcodecs")
    ds = _zarr(tmp_path / "a.zarr", [100], action=_walk(100, 7), **{name: _walk(100, width)})
    assert ds.episodes[0].state is not None or any("state" in f.message for f in ds.load_findings), ds.load_findings


def test_hdf5_readings_of_different_length_are_not_dropped_in_silence(tmp_path):
    """robot0_gripper_qpos lost rows. The rest of the state is still checked."""
    h5py = pytest.importorskip("h5py")
    with h5py.File(tmp_path / "a.hdf5", "w") as f:
        g = f.create_group("data/demo_0")
        g["actions"] = _walk(100, 7)
        g["obs/robot0_joint_pos"], g["obs/robot0_gripper_qpos"] = _walk(100, 7), _walk(60, 2)
    ds = load(str(tmp_path))
    fs = [*ds.load_findings, *(f for e in ds.episodes for f in e.load_findings)]
    assert any(f.code in ("schema.shape_mismatch", "schema.no_state") for f in fs) or ds.episodes[0].state is not None, fs


def test_a_gripper_that_is_only_open_or_closed_is_not_a_dropped_message(tmp_path):
    """The one signal of this Zarr set is gripper_state, 0 or 1. 0 is a position, not a lost message."""
    pytest.importorskip("numcodecs")
    from lampic.cli import main

    n = 200
    grip = np.zeros((2 * n, 1))
    for s in (40, 120, 240, 320):
        grip[s:s + 30] = 1
    _zarr(tmp_path / "a.zarr", [n, 2 * n], gripper_state=grip)
    main(["audit", str(tmp_path / "a.zarr"), "--out", str(tmp_path / "rep"), "--fps", "10", "--no-video"])
    doc = json.loads((tmp_path / "rep" / "quarantine.json").read_text(encoding="utf-8"))
    assert "spikes.zero_frame" not in json.dumps(doc), doc["quarantine_episodes"]


def test_a_zarr_array_that_is_not_read_is_named(tmp_path):
    pytest.importorskip("numcodecs")
    ds = _zarr(tmp_path / "a.zarr", [100], state=_walk(100, 7), action=_walk(100, 7), embedding=_walk(100, 700))
    assert [f.severity for f in ds.load_findings if "embedding (100 x 700)" in f.message] == ["info"], ds.load_findings


def test_an_hdf5_array_without_a_row_per_frame_is_no_reading(tmp_path):
    """A camera matrix beside the readings has 3 rows, not one per frame. That is no fault of the recording."""
    h5py = pytest.importorskip("h5py")
    with h5py.File(tmp_path / "a.hdf5", "w") as f:
        g = f.create_group("data/demo_0")
        g["actions"], g["obs/arm"], g["obs/camera_matrix"] = _walk(100, 7), _walk(100, 6), np.eye(3)
    e = load(str(tmp_path)).episodes[0]
    assert e.state.shape == (100, 6) and not [f for f in e.load_findings if f.severity == "error"], e.load_findings


def test_a_lost_message_in_an_arm_that_holds_still_is_still_found(tmp_path):
    """Each joint then has two values, its place and the 0.0 of the lost message, like a switch has."""
    pytest.importorskip("numcodecs")
    from lampic.engine import run_audit

    state = np.tile(np.linspace(0.3, 0.9, 7), (200, 1))
    state[90] = 0
    ds = _zarr(tmp_path / "a.zarr", [200], state=state, action=_walk(200, 7))
    assert any(f.code == "spikes.zero_frame" for f in run_audit(ds).findings)


# ---- output folders

@pytest.mark.parametrize("folder, part", [
    ("report ", "report "), ("...", "..."), ("o?x", "o?x"), ("C:\\data\\o|x\\y", "o|x"), ("a/nul", "nul"), ("a/con.txt", "con.txt"),
    ("report", None), ("C:\\data\\report.d", None), ("../out", None), (".", None), ("a/console", None), ("\\\\pc\\share\\out", None),
])
def test_a_folder_name_that_windows_changes_or_refuses_is_known_before_the_work(folder, part):
    assert windows_refuses(folder) == part

