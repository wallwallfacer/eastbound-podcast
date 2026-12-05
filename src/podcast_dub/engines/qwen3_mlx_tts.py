"""Qwen3-TTS + mlx-audio 引擎（SPEC Stage 5 5.1）。

v0.4.0 三种工作模式，全部显式传采样参数（不再依赖模型 `generation_config`）：

- `voice_mode=native`（默认，整集连续试听后选定）：CustomVoice 模型 + 内置中文音色
  （`voice` + `instruct`），走 mlx-audio 的连续批处理（实测 RTF 0.23）。不需要参考音，
  因此没有跨语种 ICL、也不会命中库内 ICL 分支强制的 `repetition_penalty >= 1.5`。
  代价是语速偏慢（约 3.9 字/秒），成品长度约为原节目 1.28 倍。
- `voice_mode=clone` + `clone_mode=xvector`：Base 模型，只传 `ref_audio`（不给 `ref_text`），
  走 x-vector 声纹路径 —— 保留真人原音色但不继承英文韵律，同时避开 ICL 的 1.5 惩罚；
  语速更贴原文（0.93×），但该模式库内不支持批处理（逐句合成，RTF 1.04）。
- `voice_mode=clone` + `clone_mode=icl`：完整 ICL（`ref_audio` + `ref_text`），
  批处理后检查是否触及 token 上限（库内截断 bug），命中则退回逐句。
"""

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


def _looks_truncated(token_count: int | None, max_tokens: int) -> bool:
    """批处理是否被 token 上限截断（库内 ICL 批处理有 len(tokens)*6 的截断 bug）。"""
    if token_count is None:
        return False
    return token_count >= max_tokens - 2


class BatchTruncatedError(RuntimeError):
    """批处理命中 token 上限（疑似截断）：应退回逐句重跑。"""


class Qwen3MlxTTSEngine(TTSEngine):  # type: ignore[misc]
    """Qwen3-TTS（mlx-audio）引擎：native / xvector / icl 三种路线。"""

    def __init__(
        self,
        cfg: Settings,
        *,
        voice_mode: str | None = None,
        clone_mode: str | None = None,
    ):
        self.cfg = cfg
        self.voice_mode = voice_mode or cfg.tts.voice_mode
        self.clone_mode = clone_mode or cfg.tts.clone_mode
        # CustomVoice 模型没有 ref_audio 克隆路径，clone 模式必须换 Base 模型
        self.model_id = cfg.tts.model_id if self.voice_mode == "native" else cfg.tts.clone_model_id
        self.sample_rate = cfg.tts.sample_rate
        self.model = None

    @property
    def supports_batch(self) -> bool:
        # clone+xvector 在库内不被允许批处理（batch_generate 要求 ref_audio 与 ref_text 同时存在）
        return self.voice_mode == "native" or self.clone_mode == "icl"

    def load(self) -> None:
        if self.model is not None:
            return
        from mlx_audio.tts.utils import load_model

        log.info("加载 TTS 模型 %s（voice_mode=%s）...", self.model_id, self.voice_mode)
        self.model = load_model(self.model_id)
        log.info("TTS 模型加载完成")

    def _check_text(self, text: str) -> None:
        if self.cfg.tts.split_guard and ("\n" in text or "\t" in text):
            raise ValueError("tts_text 不得包含换行/制表符（split_guard）")
        if not text.strip():
            raise ValueError("tts_text 为空")

    def _sampling(self, max_tokens: int) -> dict:
        t = self.cfg.tts
        return {
            "max_tokens": max_tokens,
            "temperature": t.temperature,
            "top_k": t.top_k,
            "top_p": t.top_p,
            "repetition_penalty": t.repetition_penalty,
        }

    def _default_voice(self) -> str | None:
        pool = self.cfg.tts.native_male_voices or self.cfg.tts.native_female_voices
        return pool[0] if pool else None

    def _single_kwargs(
        self,
        text: str,
        ref_audio_path: Path | None,
        ref_text: str,
        target_duration: float,
        voice: str | None,
        instruct: str | None,
    ) -> dict:
        kwargs: dict = {
            "text": text,
            "lang_code": self.cfg.tts.lang_code,
            "verbose": False,
            **self._sampling(max_tokens_for(target_duration)),
        }
        if self.voice_mode == "native":
            kwargs["voice"] = voice or self._default_voice()
            if instruct:
                kwargs["instruct"] = instruct
            return kwargs
        # clone：xvector 只给声纹（显式 ref_text=None），icl 才传参考文本
        kwargs["ref_audio"] = str(ref_audio_path) if ref_audio_path is not None else None
        kwargs["ref_text"] = ref_text if self.clone_mode == "icl" else None
        return kwargs

    @staticmethod
    def _collect(result) -> tuple[np.ndarray, int, dict]:
        audio = np.asarray(result.audio, dtype=np.float32).reshape(-1)
        meta = {
            "sample_rate": int(getattr(result, "sample_rate", 0) or 0),
            "rtf": getattr(result, "real_time_factor", None),
            "peak": getattr(result, "peak_memory_usage", None),
            "tokens": getattr(result, "token_count", None),
        }
        return audio, meta["sample_rate"], meta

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
    ) -> TTSChunkResult:
        import mlx.core as mx

        self._check_text(text)
        self.load()
        mx.random.seed(seed)

        parts: list[np.ndarray] = []
        rates: list[int] = []
        rtfs: list[float] = []
        peaks: list[float] = []
        tokens: list[int] = []
        for result in self.model.generate(
            **self._single_kwargs(text, ref_audio_path, ref_text, target_duration, voice, instruct)
        ):
            audio, rate, meta = self._collect(result)
            if audio.size:
                parts.append(audio)
            if rate:
                rates.append(rate)
            if meta["rtf"] is not None:
                rtfs.append(float(meta["rtf"]))
            if meta["peak"] is not None:
                peaks.append(float(meta["peak"]))
            if meta["tokens"] is not None:
                tokens.append(int(meta["tokens"]))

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

    # -- 批量合成（v0.3.3 提速 / v0.4.0 多模式）------------------------
    def synthesize_batch(self, items: Sequence[TTSItem]) -> list[TTSChunkResult]:
        """一次前向合成 N 句。

        - native：`voices`/`instructs` 逐句传入，命中连续批处理；
        - clone+icl：共用同一参考音，批处理后校验截断，命中则逐句重跑；
        - clone+xvector：库内不支持，直接逐句。
        """
        items = list(items)
        if not items:
            return []
        if len(items) == 1 or not self.supports_batch:
            return [self._single_item(item) for item in items]
        try:
            return self._batch_pass(items)
        except BatchTruncatedError as exc:
            log.warning("%s；该批 %d 句退回逐句", str(exc)[:160], len(items))
            return [self._single_item(item) for item in items]

    def _batch_pass(self, items: list[TTSItem]) -> list[TTSChunkResult]:
        import mlx.core as mx

        for item in items:
            self._check_text(item.text)
        if self.clone_mode == "icl":
            ref_paths = {str(item.ref_audio_path) for item in items}
            ref_texts = {item.ref_text for item in items}
            if len(ref_paths) > 1 or len(ref_texts) > 1:
                raise ValueError("synthesize_batch 要求整批共用同一个参考音/参考文本")

        self.load()
        mx.random.seed(items[0].seed)
        max_tokens = max(max_tokens_for(item.target_duration) for item in items)

        kwargs: dict = {
            "texts": [item.text for item in items],
            "lang_code": self.cfg.tts.lang_code,
            "stream": False,
            "verbose": False,
            **self._sampling(max_tokens),
        }
        if self.voice_mode == "native":
            kwargs["voices"] = [item.voice or self._default_voice() for item in items]
            kwargs["instructs"] = [item.instruct for item in items]
        else:
            kwargs["ref_audio"] = str(items[0].ref_audio_path)
            kwargs["ref_text"] = items[0].ref_text

        started = time.time()
        audios: dict[int, np.ndarray] = {}
        rates: dict[int, int] = {}
        peaks: list[float] = []
        tokens: dict[int, int] = {}
        for result in self.model.batch_generate(**kwargs):
            idx = int(getattr(result, "sequence_idx", 0))
            audio, rate, meta = self._collect(result)
            if audio.size:
                audios[idx] = audio
                rates[idx] = int(rate or self.sample_rate)
            if meta["tokens"] is not None:
                tokens[idx] = int(meta["tokens"])
            if meta["peak"] is not None:
                peaks.append(float(meta["peak"]))
        elapsed = time.time() - started

        missing = [i for i in range(len(items)) if i not in audios]
        if missing:
            raise RuntimeError(f"批处理缺少 {len(missing)} 句的音频（idx={missing}）")
        truncated = [i for i, count in tokens.items() if _looks_truncated(count, max_tokens)]
        if truncated:
            raise BatchTruncatedError(f"批处理疑似被 token 上限截断（idx={truncated}）")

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

    def _single_item(self, item: TTSItem) -> TTSChunkResult:
        return self.synthesize(
            text=item.text,
            ref_audio_path=item.ref_audio_path,
            ref_text=item.ref_text,
            out_wav_path=item.out_wav_path,
            target_duration=item.target_duration,
            seed=item.seed,
            voice=item.voice,
            instruct=item.instruct,
        )

    def unload(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
        release_memory()
