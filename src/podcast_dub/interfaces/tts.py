"""TTSEngine / Publisher Protocols（SPEC §5.1）。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence, runtime_checkable

from ..models import EpisodeMeta, TTSChunkResult, TranslatedDocument


@dataclass(frozen=True)
class TTSItem:
    """批量合成的最小单元：一句话 + 它的参考音/音色 + 目标时长。

    v0.4.0 起 `ref_audio_path`/`ref_text` 可为空（native 模式不需要参考音），
    并新增 `voice`/`instruct` 承载「内置音色 + 风格指令」。
    """

    turn_id: int
    text: str
    out_wav_path: Path
    target_duration: float
    ref_audio_path: Path | None = None
    ref_text: str = ""
    seed: int = 42
    voice: str | None = None
    instruct: str | None = None


@runtime_checkable
class TTSEngine(Protocol):
    sample_rate: int

    def load(self) -> None: ...

    def synthesize(
        self,
        text: str,
        ref_audio_path: Path | None,
        ref_text: str,
        out_wav_path: Path,
        target_duration: float,
        seed: int = 42,
        voice: str | None = None,
        instruct: str | None = None,
    ) -> TTSChunkResult: ...

    def unload(self) -> None: ...


@runtime_checkable
class BatchTTSEngine(TTSEngine, Protocol):
    """可选能力：一次对同一音色的多句做批量合成（v0.3.3 提速）。

    是否真的支持批处理由引擎的 `supports_batch` 属性决定（v0.4.0）：
    `clone+xvector` 因为库内不允许「有 ref_audio 无 ref_text」的批处理而返回 False。
    """

    @property
    def supports_batch(self) -> bool: ...

    def synthesize_batch(self, items: Sequence[TTSItem]) -> list[TTSChunkResult]: ...


@runtime_checkable
class Publisher(Protocol):
    def publish(
        self,
        episode_dir: Path,
        meta: EpisodeMeta,
        translated: TranslatedDocument,
    ) -> dict: ...
