"""Live teleop supervision for lampic (lampic watch)."""

from .hooks import (
    LiveEpisodeCapture,
    RecordSession,
    install_lerobot_record_hooks,
    run_lerobot_record_wrapped,
    watch_folder,
    wrap_lerobot_dataset,
)
from .shift_report import render_shift_html, write_shift_report
from .stream import StreamingMonitor
from .supervisor import DISCARD, KEEP, RERECORD, EpisodeSummary, LiveSupervisor, format_one_line
from .ui import OperatorUI

__all__ = [
    "DISCARD",
    "KEEP",
    "RERECORD",
    "EpisodeSummary",
    "LiveEpisodeCapture",
    "LiveSupervisor",
    "OperatorUI",
    "RecordSession",
    "StreamingMonitor",
    "format_one_line",
    "install_lerobot_record_hooks",
    "render_shift_html",
    "run_lerobot_record_wrapped",
    "watch_folder",
    "wrap_lerobot_dataset",
    "write_shift_report",
]
