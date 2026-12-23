"""What Lampic sends and what it writes, watched from inside the process while real commands run.

Python calls the hook below for every connection, name lookup, started program and opened file, in Lampic and in every
package it uses. Compiled code (video, HDF5) doesn't pass through it, so the last tests listen instead."""

import contextlib
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tarfile
import threading
import time
import types

import pytest

from tests import synth

HOOK = '''
import os, sys
NET = {"socket.connect", "socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr", "socket.sendto"}
RUN = {"subprocess.Popen", "os.system", "os.startfile", "os.posix_spawn", "os.exec"}
def hook(event, args):
    if event in NET or event in RUN:
        line = f"{event} {[a for a in args if isinstance(a, (str, bytes, tuple, list))]}"
    elif event == "open" and isinstance(args[0], str) and args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
        line = f"write {os.path.abspath(args[0])}"
    elif event in ("os.remove", "os.rename", "os.rmdir", "os.mkdir"):
        line = f"write {os.path.abspath(args[0])}"
    else:
        return
    fd = os.open(os.environ["HOOK_LOG"], os.O_WRONLY | os.O_CREAT | os.O_APPEND) if "HOOK_LOG" not in line else None
    os.write(fd, (line + "\\n").encode("utf-8", "replace")); os.close(fd)
    if event in NET:
        raise OSError(101, "no network in this test")
busy = []
def once(event, args):
    if not busy:
        busy.append(1)
        try: hook(event, args)
        finally: busy.pop()
sys.addaudithook(once)
if os.environ.get("AS_TERMINAL"):
    sys.stderr.isatty = lambda: True
'''


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    return synth.write_v21(str(tmp_path_factory.mktemp("d") / "take"), n_episodes=4)


@pytest.fixture()
def run(tmp_path):
    (tmp_path / "hook").mkdir()
    (tmp_path / "hook" / "sitecustomize.py").write_text(HOOK, encoding="utf-8")
    for d in ("home", "tmp", "work"):
        (tmp_path / d).mkdir()

    def go(*args, **env):
        log = tmp_path / "log.txt"
        log.write_text("")
        clean = {k: v for k, v in os.environ.items()
                 if not k.startswith(("HF_", "LAMPIC_", "HUGGING", "XDG_")) and not k.lower().endswith("_proxy") and k not in
                 ("CI", "GITHUB_ACTIONS", "GITLAB_CI", "BUILDKITE", "JENKINS_URL", "TF_BUILD")}
        r = subprocess.run([sys.executable, "-B", "-m", "lampic", *args], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", cwd=tmp_path / "work", env={
                               **clean, "HOOK_LOG": str(log), "HOME": str(tmp_path / "home"),
                               "USERPROFILE": str(tmp_path / "home"), "TMP": str(tmp_path / "tmp"),
                               "TEMP": str(tmp_path / "tmp"), "TMPDIR": str(tmp_path / "tmp"),
                               "PYTHONPATH": os.pathsep.join([str(tmp_path / "hook"), *sys.path]), **env})
        lines = log.read_text(encoding="utf-8").splitlines()
        return r, [x for x in lines if not x.startswith("write ")], [x[6:] for x in lines if x.startswith("write ")]

    go.dir = tmp_path
    return go


OFF = {"LAMPIC_NO_UPDATE_CHECK": "1", "HF_HUB_OFFLINE": "1"}


def test_a_folder_on_this_machine_is_audited_without_one_connection(run, data):
    r, sent, wrote = run("audit", data, "--out", "rep", "--workers", "2", "--full-video", AS_TERMINAL="1", **OFF)
    assert r.returncode == 1 and "Verdicts for scripts" in r.stdout, r.stderr
    assert sent == []
    work = str(run.dir / "work")         # --out is made here, after a test that it can be
    pipes_and_null = (os.path.abspath(os.devnull), "/dev/")
    assert [w for w in wrote if not w.startswith((work, *pipes_and_null))] == []
    assert sorted(p.name for p in (run.dir / "work").iterdir()) == ["rep"]
    assert sorted(p.name for p in (run.dir / "work" / "rep").iterdir()) == ["autopsy.html", "quarantine.json"]
    assert list((run.dir / "home").iterdir()) == [] and list((run.dir / "tmp").iterdir()) == []

    for cmd in (("report", "rep", "--out", "r.html"),):
        r, sent, _ = run(*cmd, AS_TERMINAL="1", **OFF)
        assert (r.returncode, sent) == (0, []), r.stderr


def test_the_recordings_are_not_changed(run, data):
    def state():
        return {os.path.join(d, n): (os.stat(os.path.join(d, n)).st_mtime_ns, os.stat(os.path.join(d, n)).st_size)
                for d, _, ns in os.walk(data) for n in ns}
    before = state()
    run("audit", data, "--out", "rep", "--workers", "1", **OFF)
    assert state() == before


def test_the_update_notice_is_the_only_call_and_has_a_switch(run, data):
    _, sent, _ = run("audit", data, "--out", "rep", "--no-video", AS_TERMINAL="1")
    assert sent and all("pypi.org" in s for s in sent)
    _, sent, _ = run("audit", data, "--out", "rep", "--no-video")           # not a terminal: a script, a log file
    assert sent == []


def test_a_mistyped_folder_name_stays_here_when_hugging_face_is_off(run):
    _, sent, _ = run("audit", "acme/monday_takes", "--out", "rep")
    assert sent and all("huggingface.co" in s for s in sent)        # read as a dataset name, so it is looked up
    r, sent, _ = run("audit", "acme/monday_takes", "--out", "rep", **OFF)
    assert (r.returncode, sent) == (2, [])
    r, sent, _ = run("audit", "./acme/monday_takes", "--out", "rep")        # can't be a dataset name
    assert (r.returncode, sent) == (2, [])


@pytest.mark.parametrize("text", [
    "#EXTM3U\n#EXT-X-TARGETDURATION:10\n#EXTINF:10,\n{url}/a.ts\n#EXT-X-ENDLIST\n",
    "ffconcat version 1.0\nfile '{url}/a.mp4'\nduration 5\n",
], ids=["playlist", "concat"])
def test_a_video_that_is_really_a_list_of_addresses_is_not_followed(tmp_path, data, text):
    bad = tmp_path / "bad"
    shutil.copytree(data, bad)
    with socket.create_server(("127.0.0.1", 0)) as s:
        s.settimeout(0.2)
        calls, done = [], threading.Event()

        def listen():
            while not done.is_set():
                try:
                    c, _ = s.accept()
                    calls.append(1)
                    c.close()
                except TimeoutError:
                    pass
        t = threading.Thread(target=listen)
        t.start()
        url = f"http://127.0.0.1:{s.getsockname()[1]}"
        for d, _, ns in os.walk(bad / "videos"):
            for n in ns:
                with open(os.path.join(d, n), "w") as f:
                    f.write(text.format(url=url))
        r = subprocess.run([sys.executable, "-m", "lampic", "audit", str(bad), "--out", str(tmp_path / "rep"),
                            "--workers", "1", "--full-video", "--json"], capture_output=True, text=True,
                           env={**os.environ, **OFF})
        done.set()
        t.join()
    assert calls == []
    assert json.loads(r.stdout)["summary"]["quarantined"] == 4


LISTS = {
    "m3u8": "#EXTM3U\n#EXT-X-TARGETDURATION:10\n#EXTINF:10,\n{path}\n#EXT-X-ENDLIST\n",
    "sdp": "v=0\no=- 0 0 IN IP4 127.0.0.2\ns=x\nc=IN IP4 127.0.0.2\nt=0 0\nm=video 47110 RTP/AVP 96\na=rtpmap:96 H264/90000\n",
    "ffconcat": "ffconcat version 1.0\nfile 'a.mp4'\n",
}


@pytest.mark.parametrize("kind", LISTS)
def test_only_containers_that_hold_pictures_are_opened(tmp_path, kind):
    """info.json may give the videos any ending, and a file inside a .tar has no ending that FFmpeg sees."""
    import av

    from lampic.loaders.webdataset_loader import open_video

    text = LISTS[kind].format(path="a.ts").encode()
    (tmp_path / f"x.{kind}").write_bytes(text)
    t = time.time()
    for path in (str(tmp_path / f"x.{kind}"), f"{tmp_path / f'x.{kind}'}!/0:{len(text)}"):
        with pytest.raises((av.error.FFmpegError, ValueError)):
            open_video(path)
    assert time.time() - t < 5          # a stream description that is followed waits for its stream


def test_a_stream_description_in_a_tar_opens_no_port(tmp_path):
    with tarfile.open(tmp_path / "s.tar", "w") as tar:
        b = LISTS["sdp"].encode()
        info = tarfile.TarInfo("take0.mp4")
        info.size = len(b)
        tar.addfile(info, io.BytesIO(b))
    t = time.time()
    r = subprocess.run([sys.executable, "-m", "lampic", "audit", str(tmp_path / "s.tar"), "--out", str(tmp_path / "rep"),
                        "--workers", "1", "--json"], capture_output=True, text=True, env={**os.environ, **OFF})
    assert r.returncode in (1, 2) and time.time() - t < 10


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows opens a network share by its path")
def test_a_playlist_does_not_make_windows_open_a_network_share(tmp_path, data):
    """A named pipe on this computer stands in for the share: it is opened by the same kind of path."""
    from multiprocessing.connection import Listener

    calls, name = [], f"lampic{os.getpid()}.ts"
    pipe = Listener(rf"\\.\pipe\{name}", "AF_PIPE")

    def listen():
        while True:
            with contextlib.suppress(OSError):
                pipe.accept().close()
            calls.append(1)
    threading.Thread(target=listen, daemon=True).start()
    share = rf"\\127.0.0.1\pipe\{name}"
    open(share, "rb").close()
    time.sleep(0.3)
    assert calls                        # the pipe does notice
    calls.clear()
    bad = tmp_path / "bad"
    shutil.copytree(data, bad)
    p = bad / "meta" / "info.json"
    p.write_text(p.read_text(encoding="utf-8").replace(".mp4", ".m3u8"), encoding="utf-8")
    for d, _, ns in os.walk(bad / "videos"):
        for n in ns:
            os.remove(os.path.join(d, n))
            with open(os.path.join(d, n[:-4] + ".m3u8"), "w") as f:
                f.write(LISTS["m3u8"].format(path=share))
    r = subprocess.run([sys.executable, "-m", "lampic", "audit", str(bad), "--out", str(tmp_path / "rep"), "--workers", "1",
                        "--full-video", "--json"], capture_output=True, text=True, env={**os.environ, **OFF})
    assert calls == [] and json.loads(r.stdout)["summary"]["quarantined"] == 4


@pytest.mark.parametrize("name", ["//pc/share/a.h5", r"\\pc\share\a.h5", r"/\pc\share\a.h5", r"\/pc/share/a.h5",
                                  r"\\?\UNC\pc\share\a.h5", r"\??\UNC\pc\share\a.h5",
                                  r"\??\GLOBALROOT\Device\Mup\pc\share\a.h5"])
def test_an_hdf5_link_to_another_computer_is_not_looked_up(tmp_path, monkeypatch, name):
    from lampic.loaders import hdf5_loader

    looked = []
    monkeypatch.setattr(hdf5_loader.os.path, "isfile", lambda p: looked.append(p))
    with pytest.raises(ValueError, match="on another computer"):
        hdf5_loader._linked_file(name, str(tmp_path / "x.h5"), str(tmp_path))
    assert looked == []


@pytest.mark.parametrize("separator", [r"/\\pc\share\x", "/../../", r"/C:\x", "", None, 3])
def test_a_zarr_separator_can_not_name_a_file_somewhere_else(tmp_path, separator):
    np = pytest.importorskip("numpy")
    from lampic.loaders import zarr_loader

    a = tmp_path / "s.zarr" / "data" / "state"
    a.mkdir(parents=True)
    meta = {"zarr_format": 2, "shape": [4, 2], "chunks": [4, 2], "dtype": "<f4", "compressor": None, "fill_value": 0,
            "order": "C", "filters": None}
    (a / ".zarray").write_text(json.dumps({**meta, "dimension_separator": separator}), encoding="utf-8")
    store = zarr_loader._Store(str(tmp_path / "s.zarr"))
    with pytest.raises(ValueError, match="dimension_separator"):
        zarr_loader._read(store, "data/state")
    (a / ".zarray").write_text(json.dumps({**meta, "dimension_separator": "/"}), encoding="utf-8")
    (a / "0").mkdir()
    (a / "0" / "0").write_bytes(np.ones((4, 2), "<f4").tobytes())
    assert zarr_loader._read(store, "data/state").sum() == 8


def test_the_message_says_that_nothing_was_looked_up(run):
    r, sent, _ = run("audit", "acme/monday_takes", "--out", "rep", **OFF)
    assert sent == [] and "was not looked up" in r.stderr


def test_an_hdf5_link_is_not_followed_to_the_folder_lampic_was_started_from(tmp_path, monkeypatch):
    """HDF5 looks for a relative name there too. A file of the same name in the dataset made the check miss it."""
    h5py = pytest.importorskip("h5py")
    from lampic.loaders import hdf5_loader

    start, data = tmp_path / "start", tmp_path / "data"
    (start / "private").mkdir(parents=True)
    data.mkdir()
    for p in (start / "private" / "mine.h5", data / "mine.h5"):
        with h5py.File(p, "w") as f:
            f["x"] = [1.0]
    monkeypatch.chdir(start)
    with pytest.raises(ValueError, match="not there"):
        hdf5_loader._linked_file("private/mine.h5", str(data / "a.h5"), str(data))
    assert hdf5_loader._linked_file("mine.h5", str(data / "a.h5"), str(data)) == str(data / "mine.h5")
    moved = str(tmp_path / "old" / "mine.h5")          # an absolute link of a folder that was moved
    assert hdf5_loader._linked_file(moved, str(data / "a.h5"), str(data)) == str(data / "mine.h5")
    with pytest.raises(ValueError, match="outside"):
        hdf5_loader._linked_file(str(start / "private" / "mine.h5"), str(data / "a.h5"), str(data))
    with pytest.raises(ValueError, match="outside"):
        hdf5_loader._linked_file("C:mine.h5", str(data / "a.h5"), str(data))


# ---- names that a policy or an online repo picks

SHARES = [r"\\pc\share\x", "//pc/share/x", r"/\pc\share\x", r"\/pc/share/x", r"\??\UNC\pc\share\x"]
# harmless at the start, but joined to a folder part by part the last one is a place of its own on Windows
LATER = [r"a/\folder\x", r"a/\\pc\share\x", r"a/\??\UNC\pc\share\x", r"a\b/\x", r"a/b/\\pc\share\x", r"a/\/x", "a/D:x", "a/.. /../x"]


@pytest.fixture()
def policy(tmp_path):
    """A policy folder whose training set has the given name."""
    def make(data, trained_on, revision=None):
        p = tmp_path / "policy"
        p.mkdir(exist_ok=True)
        with open(os.path.join(data, "meta", "info.json"), encoding="utf-8") as f:
            features = json.load(f)["features"]
        inputs = {k: {"type": "VISUAL" if v["dtype"] == "video" else "STATE", "shape": v["shape"]}
                  for k, v in features.items() if k.startswith("observation.")}
        (p / "config.json").write_text(json.dumps({"type": "act", "input_features": inputs, "output_features": {}}))
        (p / "train_config.json").write_text(json.dumps({"dataset": {"repo_id": trained_on, "revision": revision}}))
        return p
    return make


@pytest.mark.parametrize("name", ["http://127.0.0.1:9/x.zip", "https://example.invalid/x.zip", "gs://bucket/robot/1.0.0"])
def test_a_policy_can_not_send_lampic_to_a_web_address(run, policy, data, tmp_path, name):
    p = policy(data, name)
    _, sent, _ = run("setup-check", data, "--policy", str(p), "--eval-prompt", "pick", "--rename-map",
                     json.dumps({"observation.images.front": "observation.images.front"}), **OFF)
    assert sent == []
    for n in "ab":
        (tmp_path / f"{n}.json").write_text(json.dumps({"stack": "lerobot", "name": n, "policy": str(p)}))
    r, sent, _ = run("diff-runs", str(tmp_path / "a.json"), str(tmp_path / "b.json"), "--out", "diff", **OFF)
    assert "report.html" in r.stdout and sent == [], r.stderr


ELSEWHERE = [*SHARES, "https://x.org/a.zip", "gs://bucket/a", "hf://datasets/a/b"]


@pytest.mark.parametrize("name", ELSEWHERE)
def test_a_training_set_on_another_computer_is_not_opened(policy, data, name):
    from lampic.setupcheck.lerobot import open_lerobot_policy

    p = open_lerobot_policy(str(policy(data, name)))
    for typed in ("mine", None):
        with pytest.raises(ValueError, match="on another computer, so it was not opened"):
            p.training_set(typed, "main")
    assert p.training_set(name, "main") == (name, None)          # the user gave it too
    p = open_lerobot_policy(str(policy(data, "team/run7")))
    assert p.training_set("mine", "main") == ("team/run7", None)


@pytest.fixture()
def two_cameras(data, tmp_path):
    """The dataset with a second camera and its task text."""
    data = shutil.copytree(data, tmp_path / "two cameras")
    (data / "meta" / "tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": "pick the cube"}))
    path = os.path.join(data, "meta", "info.json")
    with open(path, encoding="utf-8") as f:
        info = json.load(f)
    first = next(k for k, v in info["features"].items() if v["dtype"] == "video")
    second = "observation.images.second"
    info["features"][second] = info["features"][first]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(info, f)
    for folder, _, _ in list(os.walk(os.path.join(data, "videos"))):
        if os.path.basename(folder) == first:
            shutil.copytree(folder, os.path.join(os.path.dirname(folder), second))
    return str(data)


@pytest.mark.parametrize("name", ELSEWHERE)
def test_setup_check_does_not_call_a_training_set_it_did_not_open_ok(policy, two_cameras, monkeypatch, name):
    """It compared the dataset with itself, and then said that task text and cameras match."""
    from lampic import loaders
    from lampic.setupcheck.lerobot import check_lerobot

    def check(trained_on):
        return check_lerobot(two_cameras, str(policy(two_cameras, trained_on)), eval_prompt="pick the cube")

    lines = check(two_cameras).lines
    assert any(x.startswith("tasks      OK") for x in lines) and any(x.startswith("cameras    second") for x in lines)
    monkeypatch.setattr(loaders, "resolve", lambda *a, **k: pytest.fail(f"opened {a}"))
    r = check(name)
    assert r.status == "unknown" and r.lines[-1].startswith("verdict    CANNOT TELL")
    assert "could not read training tasks" in r.lines[-1] and "could not compare cameras" in r.lines[-1]
    assert sum("was not opened" in line for line in r.lines) >= 2


@pytest.mark.parametrize("name", ELSEWHERE)
def test_diff_runs_says_why_the_training_tasks_were_not_read(policy, two_cameras, name):
    from lampic.diff_runs import lerobot
    from lampic.diff_runs.runfile import RunFile

    stated = {"policy": str(policy(two_cameras, name)), "dataset": two_cameras, "eval_prompt": "pick the cube"}
    run = lerobot.resolve(RunFile("a.json", "lerobot", stated))
    assert run.task.training is None and "was not opened" in lerobot._task_row(run, run).good
    assert name in lerobot._train_dataset_row(run, run).good


VERSIONS = [*SHARES, *LATER, "../../x", "D:x", "/etc/x", r"refs\x", "a//pc/share", "a/", "a\0b"]


@pytest.mark.parametrize("version", VERSIONS)
def test_a_policy_can_not_name_a_version_of_its_training_set_on_another_computer(policy, two_cameras, monkeypatch, version):
    """Hugging Face's library looks in its cache for a file with the version's name, when nobody answers online."""
    import huggingface_hub

    from lampic.diff_runs import lerobot
    from lampic.diff_runs.runfile import RunFile
    from lampic.setupcheck.lerobot import check_lerobot

    asked = []
    for f in ("hf_hub_download", "try_to_load_from_cache", "snapshot_download"):
        monkeypatch.setattr(huggingface_hub, f, lambda *a, _f=f, **k: asked.append((_f, a, k)))
    p = str(policy(two_cameras, "org/its-training-set", version))
    for more in ({"eval_prompt": "pick the cube"}, {"eval_dataset": two_cameras}):
        r = check_lerobot(two_cameras, p, **more)
        assert r.status == "unknown" and r.lines[-1].startswith("verdict    CANNOT TELL")
        assert sum("was not opened" in line for line in r.lines) >= 2
    run = lerobot.resolve(RunFile("a.json", "lerobot", {"policy": p, "dataset": two_cameras, "eval_prompt": "pick the cube"}))
    assert run.task.training is None and "was not opened" in lerobot._task_row(run, run).good
    assert asked == []


@pytest.mark.parametrize("version", VERSIONS)
def test_no_version_that_is_a_place_reaches_hugging_face(monkeypatch, tmp_path, version):
    """Wherever it comes from: a run file and a script can hold one too."""
    import huggingface_hub

    from lampic._paths import repo_revision
    from lampic.cli import _check_hf_exists
    from lampic.loaders import resolve
    from lampic.loaders.partial import audit_sources
    from lampic.net import hub_file

    for f in ("hf_hub_download", "try_to_load_from_cache", "snapshot_download"):
        monkeypatch.setattr(huggingface_hub, f, lambda *a, **k: pytest.fail("asked"))
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda *a, **k: pytest.fail("asked"))
    for ask in (lambda: resolve("a/b", cache_dir=str(tmp_path), revision=version), lambda: hub_file("a/b", "x", "dataset", version),
                lambda: resolve("a/b/c", cache_dir=str(tmp_path), revision=version), lambda: audit_sources("a/b", version),
                lambda: _check_hf_exists("a/b", version)):
        with pytest.raises(ValueError, match="not the name of a version"):
            ask()
    for good in (None, "main", "v2.1", "refs/pr/12", "refs/convert/parquet", "feature/new-grip_2", "a" * 40):
        assert repo_revision(good) == good


@pytest.mark.parametrize("name", [*SHARES, *LATER, "../x"])
def test_no_file_name_that_is_a_place_reaches_hugging_face(monkeypatch, name):
    """An online policy names files too, and huggingface_hub refuses such names only since 1.26."""
    import huggingface_hub

    from lampic.net import hub_file

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **k: pytest.fail("asked"))
    with pytest.raises(ValueError, match="unsafe name"):
        hub_file("a/b", name, "model")


def test_a_policy_with_an_ordinary_version_is_still_read(policy, two_cameras, monkeypatch):
    from lampic.setupcheck.lerobot import open_lerobot_policy

    opened = open_lerobot_policy(str(policy(two_cameras, "org/its-training-set", "v2.1")))
    assert opened.training_set(two_cameras, None) == ("org/its-training-set", "v2.1")


def test_a_policy_can_not_name_its_stats_file_on_another_computer(tmp_path):
    from lampic.diff_runs.lerobot import _processors

    names = [f"{s}_normalizer.safetensors" for s in (*SHARES, *LATER)] + ["../normalizer.safetensors", "C:normalizer.safetensors"]
    steps = [{"registry_name": "normalizer_processor", "state_file": n} for n in [*names, "step_1_normalizer.safetensors"]]
    (tmp_path / "policy_preprocessor.json").write_text(json.dumps({"steps": steps}))
    assert _processors(str(tmp_path), None)[2] == {"pre": ["step_1_normalizer.safetensors"]}


@pytest.mark.parametrize("name", [*SHARES, *LATER, "../x", r"a\..\..\x", "/etc/x", "D:x", r"a/D:\x", "a/../../x", "a\0b", ""])
def test_a_name_from_outside_never_leaves_its_folder_however_it_is_joined(name):
    """Checked with the rules of Windows and of Linux, whichever this test runs on."""
    import ntpath
    import posixpath

    from lampic._paths import repo_name, stays_below

    assert not stays_below(name)
    with pytest.raises(ValueError, match="unsafe name"):
        repo_name(name)
    for good in ("data/2026-12-23/x..y.tar", "a.b/-c/d e.tar", "x", "train/ünï/000.tar", "a/..b/c..", "a/...x", "videos//front/0.mp4"):
        assert stays_below(good) and repo_name(good)
        for system, top in ((posixpath, "/top"), (ntpath, "C:\\top")):
            assert system.normpath(system.join(top, *good.split("/"))).startswith(top + system.sep)


@pytest.mark.parametrize("name", [*SHARES, *LATER])
def test_a_camera_named_like_a_network_share_is_not_looked_up(tmp_path, monkeypatch, name):
    pytest.importorskip("av")
    from lampic import export

    asked = []
    real = os.path.realpath
    monkeypatch.setattr(export.os.path, "realpath", lambda p, **k: asked.append(str(p)) or real(p, **k))
    w = export._VideoPacker.__new__(export._VideoPacker)
    w.out_dir, w.video_key, w.chunk_index, w.file_index = str(tmp_path), name, 0, 0
    with pytest.raises(ValueError, match="outside the export folder"):
        w._open_new(64, 64)
    assert not asked


def test_a_list_of_data_files_that_names_another_computer_is_left_out(tmp_path):
    """A stranger's folder can hold the list that a partial download writes."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from lampic.loaders.lerobot import _orphan_data_files

    os.makedirs(tmp_path / "meta" / "episodes" / "chunk-000")
    pq.write_table(pa.table({"data/chunk_index": [0], "data/file_index": [0]}),
                   tmp_path / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    names = [*SHARES, *LATER, "../../x", "data/chunk-000/file-000.parquet", "data/chunk-000/file-077.parquet"]
    (tmp_path / "meta" / ".lampic_data_files.json").write_text(json.dumps({"files": [*([n, 5] for n in names), 3, [None, 1]]}))
    found = _orphan_data_files(str(tmp_path), {})
    assert len(found) == 1 and found[0].message.startswith("1 of 2 data files") and "file-077" in found[0].message


@pytest.mark.parametrize("name", [*SHARES, *LATER, "../x", r"a\..\..\x", "/etc/x", "D:x", r"a/D:\x", ""])
def test_a_file_of_an_online_repo_stays_in_the_download_folder(tmp_path, monkeypatch, name):
    hub = pytest.importorskip("huggingface_hub")
    from lampic._paths import repo_name
    from lampic.loaders import partial, resolve, webdataset_loader

    asked = []
    monkeypatch.setattr(hub, "hf_hub_download", lambda *a, **k: asked.append(a))
    with pytest.raises(ValueError, match="unsafe name"):
        partial._fetch("a/b", ["data/ok.parquet", name], str(tmp_path), None)
    with pytest.raises(ValueError, match="unsafe name"):
        webdataset_loader.fetch_samples([(name, 10)], str(tmp_path), lambda *a: b"\0" * 10)
    listing = types.SimpleNamespace(siblings=[types.SimpleNamespace(rfilename=n) for n in ("meta/info.json", name)])
    monkeypatch.setattr(hub.HfApi, "dataset_info", lambda *a, **k: listing)
    monkeypatch.setattr(hub, "snapshot_download", lambda *a, **k: asked.append(a))
    with pytest.raises(ValueError, match="unsafe name"):
        resolve("a/b", cache_dir=str(tmp_path))
    assert asked == [] and repo_name("data/2026-12-23T10:00/x..y.mcap")


def test_every_video_of_a_dataset_is_opened_in_one_place():
    """open_video() is what keeps playlists out, so nothing else may read a video by itself."""
    import re
    from pathlib import Path

    import lampic

    calls = [(p.name, line.strip()) for p in Path(lampic.__file__).parent.rglob("*.py")
             for line in p.read_text(encoding="utf-8").splitlines() if re.search(r"\bav\.open\(|VideoCapture\(", line)]
    assert sorted(calls) == [
        ("export.py", 'self.container = av.open(path, "w")'),
        ("webdataset_loader.py", '"""What to hand to av.open(): the path itself, or an open slice for a file inside a tar."""'),
        ("webdataset_loader.py", '"""av.open() for a video file of a dataset."""'),
        ("webdataset_loader.py", 'return av.open(open_media(path), options={"format_whitelist": _CONTAINERS})'),
    ]
