"""Qwen3-TTS Base + mlx-audio 引擎（SPEC Stage 5 5.1）。"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from ..config import Settings
from ..interfaces.tts import TTSEngine
from ..models import TTSChunkResult
from ..utils.media import write_wav
from ..utils.memory import release_memory

log = logging.getLogger(__name__)


class Qwen3MlxTTSEngine(TTSEngine):  # type: ignore[misc]
    """跨语种零样本克隆：Base 模型 + ref_audio/ref_text，显式 lang_code，禁用 speed。"""

    def __init__(self, cfg: Settings):
        self.cfg = cfg
        self.sample_rate = cfg.tts.sample_rate
        self.model = None

    def load(self) -> None:
        if self.model is not None:
            return
        from mlx_audio.tts.utils import load_model

        log.info("加载 TTS 模型 %s ...", self.cfg.tts.model_id)
        self.model = load_model(self.cfg.tts.model_id)
        log.info("TTS 模型加载完成")

    def synthesize(
        self,
        text: str,
        ref_audio_path: Path,
        ref_text: str,
        out_wav_path: Path,
        target_duration: float,
        seed: int = 42,
    ) -> TTSChunkResult:
        import mlx.core as mx

        if self.cfg.tts.split_guard and ("\n" in text or "\t" in text):
            raise ValueError("tts_text 不得包含换行/制表符（split_guard）")
        if not text.strip():
            raise ValueError("tts_text 为空")

        self.load()
        mx.random.seed(seed)
        max_tokens = int(max(120, target_duration * 12.5 * 2.2))

        parts: list[np.ndarray] = []
        rates: list[int] = []
        rtfs: list[float] = []
        peaks: list[float] = []
        tokens: list[int] = []
        # 禁止 voice 参数；禁止 speed=（mlx-audio 的 adjust_speed 是重采样，会变调）
        for result in self.model.generate(
            text=text,
            ref_audio=str(ref_audio_path),
            ref_text=ref_text,
            lang_code=self.cfg.tts.lang_code,
            max_tokens=max_tokens,
            verbose=False,
        ):
            audio = np.asarray(result.audio, dtype=np.float32).reshape(-1)
            if audio.size:
                parts.append(audio)
            if getattr(result, "sample_rate", None):
                rates.append(int(result.sample_rate))
            if getattr(result, "real_time_factor", None) is not None:
                rtfs.append(float(result.real_time_factor))
            if getattr(result, "peak_memory_usage", None) is not None:
                peaks.append(float(result.peak_memory_usage))
            if getattr(result, "token_count", None) is not None:
                tokens.append(int(result.token_count))

        if not parts:
            raise RuntimeError("TTS 未返回任何音频片段")
        audio = np.concatenate(parts) if len(parts) > 1 else parts[0]
        sample_rate = (rates[0] if rates else None) or getattr(self.model, "sample_rate", None) or self.sample_rate

        write_wav(out_wav_path, audio, int(sample_rate))
        duration = float(len(audio) / int(sample_rate))
        return TTSChunkResult(
            turn_id=-1,
            speaker="",
            wav_path=str(out_wav_path),
            actual_duration=duration,
            target_duration=target_duration,
            sample_rate=int(sample_rate),
            rtf=(sum(rtfs) / len(rtfs)) if rtfs else None,
            peak_memory_mb=(max(peaks) / (1024 * 1024)) if peaks else None,
            token_count=sum(tokens) if tokens else None,
        )

    def unload(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
        release_memory()
