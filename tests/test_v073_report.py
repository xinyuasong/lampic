"""The headings of the hold list in the report."""

import re
from pathlib import Path

import pytest

from lampic.report.html_report import _HOLD_HEADINGS, hold_heading

ROOT = Path(__file__).resolve().parents[1]


SOURCE = "".join(p.read_text(encoding="utf-8") for p in (ROOT / "src" / "lampic").rglob("*.py")
                 if p.name != "html_report.py")


def test_every_heading_belongs_to_a_finding_that_exists():
    assert [c for c in _HOLD_HEADINGS if f'"{c}"' not in SOURCE] == []


def test_every_reason_to_hold_an_episode_has_its_own_heading():
    errors = set(re.findall(r'Finding\(\s*"\w+",\s*"([\w.]+)",\s*ERROR', SOURCE))
    assert len(errors) > 40
    late_camera = {"lag.desync", "lag.drift"}       # the name of the check says it
    assert sorted(errors - set(_HOLD_HEADINGS) - late_camera) == []


@pytest.mark.parametrize("code, heading", [
    ("integrity.nan_inf", "Missing or infinite values"),
    ("schema.timestamp_invalid", "Broken timestamps"),
    ("schema.missing_file", "Missing or unreadable files"),
    ("schema.missing_signal", "No commands or joint readings"),
])
def test_the_heading_says_what_is_wrong(code, heading):
    assert hold_heading(code, code.split(".")[0]) == heading
