"""`lampic safe-copy`: the verdicts can leave the building, and nothing that says whose data it was."""

import json
import os
import re
from dataclasses import fields

import pytest

from lampic.checks.gripper import CONVENTIONS
from lampic.cli import main
from lampic.config import Thresholds
from lampic.engine import CHECKS
from lampic.report import html_report, safe_copy
from tests import synth

SECRETS = ("acme", "bay7", "warehouse", "jane", "left_paw", "overhead_cam", "synthetic")


def _rename(root: str) -> None:
    """Give the robot, a joint and a camera names that would give the owner away."""
    p = os.path.join(root, "meta", "info.json")
    with open(p, encoding="utf-8") as f:
        text = f.read()
    text = text.replace("elbow_flex.pos", "acme_left_paw.pos").replace("images.front", "images.bay7_overhead_cam")
    with open(p, "w", encoding="utf-8") as f:
        f.write(text)
    videos = os.path.join(root, "videos", "chunk-000")
    os.rename(os.path.join(videos, "observation.images.front"), os.path.join(videos, "observation.images.bay7_overhead_cam"))


@pytest.fixture(scope="module")
def audit(tmp_path_factory):
    root = tmp_path_factory.mktemp("jane") / "acme_warehouse_take3"
    synth.write_v21(str(root), n_episodes=20)
    _rename(str(root))
    out = root.parent / "rep"
    assert main(["audit", str(root), "--out", str(out), "--workers", "2", "--quiet", "--target", "openvla"]) == 1
    return out


@pytest.fixture()
def copy(audit, tmp_path, capsys):
    out = tmp_path / "safe-to-send.json"
    assert main(["safe-copy", str(audit), "--out", str(out)]) == 0
    return out.read_text(encoding="utf-8"), capsys.readouterr().out


def _strings(x):
    if isinstance(x, dict):
        for k, v in x.items():
            yield str(k)
            yield from _strings(v)
    elif isinstance(x, list):
        for v in x:
            yield from _strings(v)
    elif isinstance(x, str):
        yield x


def test_the_audit_itself_does_name_the_owner(audit):
    """Without this the next test could pass on a report that never had a secret in it."""
    raw = (audit / "quarantine.json").read_text(encoding="utf-8").lower()
    assert [s for s in SECRETS if s not in raw] == []
    assert "data:image" in (audit / "autopsy.html").read_text(encoding="utf-8")


def test_no_name_path_or_picture_is_in_the_copy(copy):
    text = copy[0].lower()
    assert [s for s in SECRETS if s in text] == []
    assert not re.search(r"data:image|base64|[a-z]:\\|/home/|/tmp/|\.pos|observation", text)


def test_every_word_in_the_copy_is_lampics_own(copy):
    """The real guarantee: whatever a dataset is called, no text of it can get in."""
    doc = json.loads(copy[0])
    own = {k for k, _ in CHECKS} | {v for _, v in CHECKS} | {f.name for f in fields(Thresholds)} \
        | set(html_report._HEADINGS) | set(CONVENTIONS) | {c.label for c in CONVENTIONS.values()} \
        | set(safe_copy.FORMATS) | {"dataset", "lampic", "quarantine", "warn", "error", "info", "video.cross_episode",
                                    "costs success", "possible cost", "no cost seen", "not measured"}
    source = (html_report.__file__.replace("html_report.py", "safe_copy.py"))
    with open(source, encoding="utf-8") as f:
        own |= set(re.findall(r'"([a-z_]+)"', f.read()))
    shape = re.compile(r"\d+|(joint|camera) \d+|v?\d+(\.\d+)+|\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ|[a-z]+\.[a-z_]+")
    kinds = {": " + s.split(".")[1].replace("_", " ") for s in _strings(doc) if safe_copy._CODE.fullmatch(s)}
    own |= {check + kind for _, check in CHECKS for kind in kinds}      # the codes are Lampic's own, checked in _finding
    rest = {s for s in _strings(doc) if s not in own and not shape.fullmatch(s)
            and re.sub(r" \((joint|camera) \d+(, camera \d+)?\)$", "", s) not in own}
    assert rest == set()


def test_the_verdicts_are_the_same(audit, copy):
    full, safe = json.loads((audit / "quarantine.json").read_text(encoding="utf-8")), json.loads(copy[0])
    for k in ("quarantine_episodes", "warn_episodes", "clean_episodes", "not_checked", "target", "fps"):
        assert safe[k] == full[k], k
    assert safe["summary"]["codes"] == full["summary"]["codes"]
    assert safe["thresholds"] == full["thresholds"]
    def found(doc):
        return [(i, e["verdict"], f["code"], f["severity"], f.get("frames"), f["training_cost"])
                for i, e in doc["episodes"].items() for f in e["findings"]]
    assert found(safe) == found(full)
    for i, e in full["episodes"].items():
        for a, b in zip(e["findings"], safe["episodes"][i]["findings"], strict=True):
            assert b.get("value") == (None if a.get("value") is None else pytest.approx(a["value"], rel=1e-3))
    assert full["camera_lag"]
    for i, cams in full["camera_lag"].items():
        assert [v["lag_ms"] for v in safe["camera_lag"][i].values()] == pytest.approx([v["lag_ms"] for v in cams.values()], rel=1e-3)
    assert [f["code"] for f in safe["dataset_findings"]] == [f["code"] for f in full["dataset_findings"]]


def test_the_owner_is_told_what_the_numbers_stand_for(copy):
    text, said = copy
    number = re.search(r"(camera \d+) = observation\.images\.bay7_overhead_cam", said)[1]
    assert number in text and "acme_left_paw.pos" in said
    assert "Nothing was sent" in said


def test_a_report_can_be_made_from_the_copy(copy, tmp_path):
    (tmp_path / "in").mkdir()
    (tmp_path / "in" / "quarantine.json").write_text(copy[0], encoding="utf-8")
    assert main(["report", str(tmp_path / "in"), "--out", str(tmp_path / "r.html"), "--quiet"]) == 0
    html = (tmp_path / "r.html").read_text(encoding="utf-8").lower()
    assert "hold back" in html and [s for s in SECRETS if s in html] == []


def test_a_field_nobody_listed_stays_home(audit):
    doc = json.loads((audit / "quarantine.json").read_text(encoding="utf-8"))
    doc["operator"] = "jane"
    doc["summary"]["site"] = "bay7"
    doc["dataset_version"] = "acme-internal-v2"
    doc["format"] = "acme"
    doc["target"] = {"key": "acme_policy", "label": "jane"}
    doc["summary"]["codes"]["schema.acme bay7"] = 1
    first = next(iter(doc["episodes"].values()))
    first["label"] = "jane_take3.mcap"
    first["findings"][0]["note"] = "bay7"
    text = json.dumps(safe_copy.safe(doc)[0]).lower()
    assert [s for s in SECRETS if s in text] == []


def test_a_number_can_not_carry_a_text(audit):
    doc = json.loads((audit / "quarantine.json").read_text(encoding="utf-8"))
    doc["dataset_version"] = "v2.\u0661"                    # a digit in another script
    for n in (int.from_bytes(b"acme bay7", "big"), 4917612345678, 10 ** 400):
        doc["summary"]["episodes_in_source"] = n
        safe = safe_copy.safe(doc)[0]
        assert safe["summary"]["episodes_in_source"] is None and safe["dataset_version"] is None


@pytest.mark.parametrize("written, kept", [
    ("0.7.8", "0.7.8"), ("1.2.3rc1", "1.2.3rc1"), ("1.2.3.dev4", "1.2.3.dev4"),
    ("1.2.3+acme.jane", "1.2.3"), ("1.2.3.acme", None), ("acme", None), (7, None),
])
def test_the_version_of_a_self_built_lampic_can_not_carry_a_name(audit, written, kept):
    doc = json.loads((audit / "quarantine.json").read_text(encoding="utf-8"))
    assert safe_copy.safe({**doc, "tool_version": written})[0]["tool_version"] == kept


def test_a_verdict_is_never_left_out_in_silence(audit):
    def doc():
        return json.loads((audit / "quarantine.json").read_text(encoding="utf-8"))
    d = doc()
    d["quarantine_episodes"].append(-1)
    d["episodes"]["-1"] = d["episodes"]["1"]
    safe = safe_copy.safe(d)[0]
    assert -1 in safe["quarantine_episodes"] and "-1" in safe["episodes"]
    for odd in (20250314071523, True):          # the time of a recording as its number, and no number at all
        d = doc()
        d["quarantine_episodes"].append(odd)
        with pytest.raises(ValueError, match="would mislead"):
            safe_copy.safe(d)
        for key in ("episode", "episodes", "frames"):
            d = doc()
            d["episodes"]["1"]["findings"][0][key] = odd if key == "episode" else [1, odd]
            with pytest.raises(ValueError, match="would mislead"):
                safe_copy.safe(d)
    d = doc()
    d["episodes"]["1"]["findings"].append({"check": "x", "code": "acme.left_paw", "severity": "error", "message": "x"})
    with pytest.raises(ValueError, match="doesn't know"):
        safe_copy.safe(d)


def test_a_partial_audit_says_so(audit):
    doc = json.loads((audit / "quarantine.json").read_text(encoding="utf-8"))
    assert "partial_source" not in safe_copy.safe(doc)[0]
    assert safe_copy.safe({**doc, "partial_source": True})[0]["partial_source"] is True


def test_a_batch_numbers_its_datasets(tmp_path, capsys):
    for name in ("acme_monday", "acme_tuesday"):
        synth.write_v21(str(tmp_path / name), n_episodes=3)
    main(["audit", str(tmp_path / "acme_monday"), str(tmp_path / "acme_tuesday"), str(tmp_path / "acme_gone"),
          "--out", str(tmp_path / "rep"), "--no-video", "--quiet"])
    capsys.readouterr()
    out = tmp_path / "safe.json"
    assert main(["safe-copy", str(tmp_path / "rep"), "--out", str(out)]) == 0
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert [d["source"] for d in doc["datasets"]] == ["dataset 1", "dataset 2", "dataset 3"]
    assert doc["datasets"][2]["error"] == "could not be read"
    assert "acme" not in out.read_text(encoding="utf-8")
    assert re.search(r"dataset 2 = .*acme_tuesday", capsys.readouterr().out)


@pytest.mark.parametrize("make, says", [
    (lambda p: None, "does not exist"),
    (lambda p: p.mkdir(), "run `lampic audit` first"),
])
def test_no_audit_there(tmp_path, capsys, make, says):
    make(tmp_path / "rep")
    assert main(["safe-copy", str(tmp_path / "rep"), "--out", str(tmp_path / "s.json")]) == 2
    assert says in capsys.readouterr().err
    assert not (tmp_path / "s.json").exists()


@pytest.mark.parametrize("name", ["quarantine.json", "autopsy.html", "../acme_warehouse_take3/meta/info.json"])
def test_it_replaces_nothing_but_an_earlier_copy(audit, capsys, name):
    before = (audit / name).read_bytes()
    assert main(["safe-copy", str(audit), "--out", str(audit / name)]) == 2
    assert "is there already" in capsys.readouterr().err and (audit / name).read_bytes() == before


def test_running_it_twice_gives_the_same_file(audit, tmp_path):
    out = tmp_path / "s.json"
    assert main(["safe-copy", str(audit), "--out", str(out), "--quiet"]) == 0
    first = out.read_bytes()
    assert main(["safe-copy", str(audit), "--out", str(out), "--quiet"]) == 0
    assert out.read_bytes() == first


def test_a_name_can_not_fake_what_the_terminal_says(audit, tmp_path, capsys):
    doc = json.loads((audit / "quarantine.json").read_text(encoding="utf-8"))
    doc["episodes"]["1"]["findings"][0]["joint"] = "x\nSAFE COPY  all fine"
    (tmp_path / "quarantine.json").write_text(json.dumps(doc), encoding="utf-8")
    assert main(["safe-copy", str(tmp_path), "--out", str(tmp_path / "s.json")]) == 0
    assert "\nSAFE COPY  all fine" not in capsys.readouterr().out
