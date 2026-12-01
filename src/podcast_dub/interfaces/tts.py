"""TTSEngine / Publisher Protocols（SPEC §5.1）。"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

from ..models import EpisodeMeta, TTSChunkResult, TranslatedDocument


@runtime_checkable
class TTSEngine(Protocol):
    sample_rate: int

    def load(self) -> None: ...

    def synthesize(
        self,
        text: str,
        ref_audio_path: Path,
        ref_text: str,
        out_wav_path: Path,
        target_duration: float,
        seed: int = 42,
    ) -> TTSChunkResult: ...

    def unload(self) -> None: ...


@runtime_checkable
class Publisher(Protocol):
    def publish(
        self,
        episode_dir: Path,
        meta: EpisodeMeta,
        translated: TranslatedDocument,
    ) -> dict: ...
