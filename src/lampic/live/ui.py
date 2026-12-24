"""Rich terminal operator panel, optional audible beep, and keep/re-record/discard prompt."""

from __future__ import annotations

import sys
from collections.abc import Callable

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .supervisor import DISCARD, KEEP, RERECORD, EpisodeSummary, LiveSupervisor

_BADGE_STYLE = {
    "pass": "bold green",
    "warn": "bold yellow",
    "fail": "bold red",
}


class OperatorUI:
    """Renders per-episode feedback and shift yield in a rich terminal panel."""

    def __init__(
        self,
        console: Console | None = None,
        beep: bool = False,
        prompt: bool = True,
        prompt_all: bool = False,
        input_fn: Callable[[str], str] | None = None,
    ) -> None:
        self.console = console or Console()
        self.beep = beep
        self.prompt = prompt
        self.prompt_all = prompt_all
        self._input = input_fn or input

    def show_episode(self, supervisor: LiveSupervisor, summary: EpisodeSummary) -> None:
        if self.beep and summary.verdict == "fail":
            sys.stdout.write("\a")
            sys.stdout.flush()

        stats = supervisor.shift_stats()
        tbl = Table(show_header=True, header_style="bold", expand=True, box=None)
        tbl.add_column("Ep", style="cyan", width=4)
        tbl.add_column("Take", width=5)
        tbl.add_column("Len", width=7)
        tbl.add_column("Verdict", width=8)
        tbl.add_column("Audit", width=7)
        tbl.add_column("Decision", width=10)
        tbl.add_column("Reason")

        for r in supervisor.records[-12:]:
            badge = Text(r.verdict.upper(), style=_BADGE_STYLE.get(r.verdict, ""))
            tbl.add_row(
                str(r.episode),
                Text((r.label or "").replace("take ", "")),     # a Text, so [left] in a name is no colour
                f"{r.duration_s:.1f}s",
                badge,
                f"{r.audit_s:.2f}s",
                r.decision,
                Text(r.reason),
            )

        title = (
            f"lampic watch · {stats['episodes_recorded']} takes · "
            f"kept {stats['episodes_kept']} · discarded {stats['episodes_discarded']} · "
            f"yield {stats['usable_minutes']:.1f}/{stats['total_minutes']:.1f} min ({stats['yield_pct']}%)"
        )
        border = "red" if summary.verdict == "fail" else ("yellow" if summary.verdict == "warn" else "green")
        self.console.print(Panel(tbl, title=title, border_style=border))

    def ask_decision(self, summary: EpisodeSummary) -> str:
        """Ask operator to keep / re-record / discard; falls back cleanly when non-interactive."""
        if not self.prompt:
            return DISCARD if summary.verdict == "fail" else KEEP
        if summary.verdict == "pass" and not self.prompt_all:
            return KEEP

        default = RERECORD if summary.verdict == "fail" else KEEP
        prompt_text = (
            f"Episode {summary.episode}{' (' + summary.label + ')' if summary.label else ''} "
            f"[{summary.verdict.upper()}: {summary.reason}] "
            f"— [k]eep / [r]e-record / [d]iscard (default: {default}): "
        )
        try:
            raw = self._input(prompt_text).strip().lower()
        except EOFError:
            # nobody is there to answer. Recording a bad take again on its own could go on for ever.
            return DISCARD if summary.verdict == "fail" else KEEP
        if not raw:
            return default
        if raw in ("k", "keep"):
            return KEEP
        if raw in ("r", "re-record", "rerecord"):
            return RERECORD
        if raw in ("d", "discard"):
            return DISCARD
        return default
