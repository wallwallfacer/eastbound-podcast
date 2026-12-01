"""SourceAdapter Protocol（SPEC §5.1）。"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

from ..models import EpisodeMeta, SourceCandidate


@runtime_checkable
class SourceAdapter(Protocol):
    def can_handle(self, uri: str) -> bool: ...

    def discover(self, uri: str, latest: int = 1, match: str | None = None) -> list[SourceCandidate]: ...

    def fetch(
        self,
        candidate: SourceCandidate,
        output_dir: Path,
        force_no_video: bool = False,
    ) -> EpisodeMeta: ...
