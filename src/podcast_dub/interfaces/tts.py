"""TTSEngine / Publisher Protocols（SPEC §5.1）。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence, runtime_checkable

from ..models import EpisodeMeta, TTSChunkResult, TranslatedDocument


@dataclass(frozen=True)
class TTSItem:
    """批量合成的最小单元：一句话 + 它的参考音与目标时长。"""

    turn_id: int
    text: str
    ref_audio_path: Path
    ref_text: str
    out_wav_path: Path
    target_duration: float
    seed: int = 42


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
class BatchTTSEngine(TTSEngine, Protocol):
    """可选能力：一次对同一参考音的多句做批量合成（v0.3.3 提速）。

    实现方必须保证 `items` 共用同一个参考音/参考文本；调用方负责分组。
    未实现该方法的引擎由 S5 自动退化为逐句 `synthesize()`。
    """

    def synthesize_batch(self, items: Sequence[TTSItem]) -> list[TTSChunkResult]: ...


@runtime_checkable
class Publisher(Protocol):
    def publish(
        self,
        episode_dir: Path,
        meta: EpisodeMeta,
        translated: TranslatedDocument,
    ) -> dict: ...
