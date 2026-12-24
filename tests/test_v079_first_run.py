"""What a new team meets first: a folder that Lampic can't read, and a report that says what to do next."""
import os
import shlex

import numpy as np
import pytest

from lampic import cli
from lampic.loaders import load, unknown


def put(root, *paths):
    for p in paths:
        (root / p).parent.mkdir(parents=True, exist_ok=True)
        (root / p).write_bytes(b"x")
    return str(root)


def said(path):
    with pytest.raises(ValueError) as e:
        load(path)
    return str(e.value)


def test_a_ros_1_bag_is_named_and_gets_its_commands(tmp_path):
    text = said(put(tmp_path, "monday/run 1.bag"))
    assert "this is a ROS 1 bag" in text and "pip install rosbags" in text and "lampic audit converted" in text
    line = next(x for x in text.splitlines() if "rosbags-convert" in x)
    if os.name != "nt":
        assert shlex.split(line) == ["rosbags-convert", "--src", str(tmp_path / "monday" / "run 1.bag"), "--dst", "converted/run 1",
                                     "--dst-storage", "mcap"]


@pytest.mark.skipif(os.name == "nt", reason="a loop of the shell on Linux and Mac")
def test_many_bags_get_one_line_that_converts_all(tmp_path):
    text = said(put(tmp_path, "a.bag", "b.bag", "c.bag"))
    assert "these are 3 ROS 1 bags" in text and f'for b in {tmp_path}/*.bag; do rosbags-convert --src "$b"' in text


def test_a_ros_2_bag_is_its_folder(tmp_path):
    text = said(put(tmp_path, "take/take_0.db3", "take/take_1.db3", "take/metadata.yaml"))
    assert "this is a ROS 2 bag" in text and f"--src {unknown._quote(str(tmp_path / 'take'))} " in text


@pytest.mark.skipif(os.name == "nt", reason="Windows has no such file names")
def test_a_file_name_is_never_a_command(tmp_path):
    text = said(put(tmp_path, "a;touch x$(id)\x1b[31m.bag"))
    assert "\x1b" not in text
    assert any(w.endswith("a;touch x$(id)?[31m.bag") for w in shlex.split(next(x for x in text.splitlines() if "rosbags-convert" in x)))


@pytest.mark.skipif(os.name == "nt", reason="Windows has no such file names")
@pytest.mark.parametrize("name", ["rec.\x1b[2J", "a.txt\n  pip install something", "a.b c"])
def test_a_file_ending_is_never_a_line_of_its_own(tmp_path, name):
    text = said(put(tmp_path, name))
    assert "1 without a usual ending" in text and "\x1b" not in text and "pip install" not in text


def test_a_folder_of_datasets_names_them(tmp_path):
    text = said(put(tmp_path, "cups/meta/info.json", "towels/meta/info.json"))
    assert "2 LeRobot datasets" in text and str(tmp_path / "cups") in text


@pytest.mark.parametrize("files, words", [([], "no files found in this folder"), (["a.npz", "b.npz", "c.csv"], "found 2 .npz, 1 .csv")])
def test_other_folders_say_what_lampic_reads(tmp_path, files, words):
    text = said(put(tmp_path, *files))
    assert words in text and ".mcap" in text and ("observations/qpos" in text) == bool(files)


def test_after_a_hold_the_next_step_is_there(tmp_path, capsys):
    import h5py
    t = np.arange(100) / 20
    for i in range(6):
        q = np.sin(np.outer(t, [1.0, 1.3]) + i)
        with h5py.File(tmp_path / f"episode_{i}.hdf5", "w") as f:
            f["action"] = q
            f["observations/qpos"] = q * (np.nan if i == 2 else 1)
    assert cli.main(["audit", str(tmp_path), "--fps", "20", "--out", str(tmp_path / "out")]) == 1
    page = (tmp_path / "out" / "autopsy.html").read_text(encoding="utf-8")
    assert "lampic export YOUR_DATASET --out clean" in capsys.readouterr().out
    assert "FAIL: 1 episode to keep out of training" in page and "lampic export YOUR_DATASET --out clean" in page
    assert "add the same --fps" in page        # the file has no rate, so export would write its own guess
    assert "quarantined" not in page and "Nothing found:" in page


@pytest.mark.parametrize("fmt, held, checked, there", [("mcap", 1, 6, True), ("mcap", 6, 6, False), ("mcap", 0, 6, False), ("webdataset", 1, 6, False)])
def test_no_export_is_offered_that_would_write_nothing(fmt, held, checked, there):
    from lampic.report.html_report import export_hint
    assert bool(export_hint(fmt, held, checked)[0]) == there
