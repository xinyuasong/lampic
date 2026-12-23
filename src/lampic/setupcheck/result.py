"""What every setup-check gives back."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SetupResult:
    status: str                      # "ok", "mismatch", "unknown"
    lines: list[str] = field(default_factory=list)
    fixes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    data: dict = field(default_factory=dict)

    def end(self, status: str, verdict: str) -> SetupResult:
        self.status = status
        self.lines.append(f"verdict    {verdict}")
        return self

    def cannot_tell(self, why: object) -> SetupResult:
        why = str(why)
        return self.end("unknown", f"CANNOT TELL: {why if why.endswith('.') else why + '.'}")


def fmt(v: float) -> str:
    return f"{v:+.3g}" if v < 0 else f"{v:.3g}"
