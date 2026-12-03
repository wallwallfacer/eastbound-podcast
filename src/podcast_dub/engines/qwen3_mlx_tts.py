"""Qwen3-TTS Base + mlx-audio 引擎（SPEC Stage 5 5.1）。"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Sequence

import numpy as np

from ..config import Settings
from ..interfaces.tts import TTSItem, TTSEngine
from ..models import TTSChunkResult
from ..utils.media import write_wav
from ..utils.memory import release_memory

log = logging.getLogger(__name__)

# Qwen3-TTS 语音帧率：12.5 token/秒
FRAME_RATE_HZ = 12.5
# 单句 token 上限 = 目标时长 × 帧率 × 余量（与 v0.2.x 保持一致，不改变生成上限）
TOKEN_BUDGET_FACTOR = 2.2
MIN_MAX_TOKENS = 120


def max_tokens_for(target_duration: float) -> int:
    return int(max(MIN_MAX_TOKENS, target_duration * FRAME_RATE_HZ * TOKEN_BUDGET_FACTOR))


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

    def _check_text(self, text: str) -> None:
        if self.cfg.tts.split_guard and ("\n" in text or "\t" in text):
            raise ValueError("tts_text 不得包含换行/制表符（split_guard）")
        if not text.strip():
            raise ValueError("tts_text 为空")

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

        self._check_text(text)
        self.load()
        mx.random.seed(seed)
        max_tokens = max_tokens_for(target_duration)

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

    # -- 批量合成（v0.3.3 提速） ---------------------------------------
    def synthesize_batch(self, items: Sequence[TTSItem]) -> list[TTSChunkResult]:
        """同一参考音的多句一次前向（mlx-audio `batch_generate`）。

        质量不变：同一模型、同一 tokenizer、同一采样参数、同一参考音，
        只是把 N 句的权重读取摊薄到一次前向里。
        """
        items = list(items)
        if not items:
            return []
        if len(items) == 1:
            item = items[0]
            return [
                self.synthesize(
                    text=item.text,
                    ref_audio_path=item.ref_audio_path,
                    ref_text=item.ref_text,
                    out_wav_path=item.out_wav_path,
                    target_duration=item.target_duration,
                    seed=item.seed,
                )
            ]

        import mlx.core as mx

        for item in items:
            self._check_text(item.text)
        ref_paths = {str(item.ref_audio_path) for item in items}
        ref_texts = {item.ref_text for item in items}
        if len(ref_paths) > 1 or len(ref_texts) > 1:
            raise ValueError("synthesize_batch 要求整批共用同一个参考音/参考文本")

        self.load()
        # 批内采样种子统一取首个（同批共享一个 RNG 流）
        mx.random.seed(items[0].seed)
        max_tokens = max(max_tokens_for(item.target_duration) for item in items)

        started = time.time()
        audios: dict[int, np.ndarray] = {}
        rates: dict[int, int] = {}
        peaks: list[float] = []
        tokens: dict[int, int] = {}
        for result in self.model.batch_generate(
            texts=[item.text for item in items],
            ref_audio=str(items[0].ref_audio_path),
            ref_text=items[0].ref_text,
            lang_code=self.cfg.tts.lang_code,
            max_tokens=max_tokens,
            stream=False,
            verbose=False,
        ):
            idx = int(getattr(result, "sequence_idx", 0))
            audio = np.asarray(result.audio, dtype=np.float32).reshape(-1)
            if audio.size:
                audios[idx] = audio
                rates[idx] = int(getattr(result, "sample_rate", 0) or self.sample_rate)
            if getattr(result, "token_count", None) is not None:
                tokens[idx] = int(result.token_count)
            if getattr(result, "peak_memory_usage", None) is not None:
                peaks.append(float(result.peak_memory_usage))
        elapsed = time.time() - started

        missing = [i for i in range(len(items)) if i not in audios]
        if missing:
            raise RuntimeError(f"批处理缺少 {len(missing)} 句的音频（idx={missing}）")

        total_audio = sum(len(a) / rates[i] for i, a in audios.items())
        batch_rtf = (elapsed / total_audio) if total_audio > 0 else None
        peak_mb = (max(peaks) / (1024 * 1024)) if peaks else None
        # 库内 get_peak_memory() 常被上一轮 clear_cache 归零，补一个 active 值兜底
        try:
            active_mb = float(mx.get_active_memory()) / (1024 * 1024)
            peak_mb = max(peak_mb or 0.0, active_mb) or None
        except Exception:  # noqa: BLE001
            pass

        out: list[TTSChunkResult] = []
        for idx, item in enumerate(items):
            audio, sr = audios[idx], rates[idx]
            write_wav(item.out_wav_path, audio, sr)
            out.append(
                TTSChunkResult(
                    turn_id=-1,
                    speaker="",
                    wav_path=str(item.out_wav_path),
                    actual_duration=float(len(audio) / sr),
                    target_duration=item.target_duration,
                    sample_rate=sr,
                    rtf=batch_rtf,
                    peak_memory_mb=peak_mb,
                    token_count=tokens.get(idx),
                )
            )
        return out

    def unload(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
        release_memory()
