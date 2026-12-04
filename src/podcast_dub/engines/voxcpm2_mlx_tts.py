"""VoxCPM2（mlx-audio, 48kHz）引擎（SPEC Stage 5 5.1，v0.4.0 新增）。

VoxCPM2 的价值是「无限个标准普通话音色」——它没有内置音色表，但有
VoiceDesign：给一段中文音色描述就能凭空造出一个声音。于是 native 模式做成
两步锁定：

1. 每个说话人只用 `instruct`（音色描述）合成一条固定中文锚点句，存到
   `work/speaker_refs/<slot>_anchor_zh.wav`；
2. 之后这个说话人的所有句子都以该锚点 WAV 作为 `ref_audio`（不传 `ref_text`），
   音色被完全锁定，不会随句子漂移。

clone 模式则直接把 S3 挖到的参考音交给 VoxCPM2（它原生支持无 ref_text 克隆）。
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import numpy as np

from ..config import Settings
from ..interfaces.tts import TTSItem, TTSEngine
from ..models import TTSChunkResult
from ..utils.media import write_wav
from ..utils.memory import release_memory

log = logging.getLogger(__name__)

VOX_FALLBACK_SR = 48000


class VoxCPM2MlxTTSEngine(TTSEngine):  # type: ignore[misc]
    """VoxCPM2 引擎：native = VoiceDesign→Anchor 克隆锁定；clone = 直接克隆原声。"""

    supports_batch = False

    def __init__(self, cfg: Settings, *, work_dir: Path | None = None, voice_mode: str | None = None):
        self.cfg = cfg
        self.voice_mode = voice_mode or cfg.tts.voice_mode
        self.work_dir = Path(work_dir) if work_dir is not None else cfg.workspace
        self.sample_rate = VOX_FALLBACK_SR
        self.model = None
        self._anchor_cache: dict[str, Path] = {}

    def load(self) -> None:
        if self.model is not None:
            return
        from mlx_audio.tts.utils import load_model

        log.info("加载 VoxCPM2 模型 %s（voice_mode=%s）...", self.cfg.tts.voxcpm2_model_id, self.voice_mode)
        self.model = load_model(self.cfg.tts.voxcpm2_model_id)
        self.sample_rate = int(getattr(self.model, "sample_rate", None) or VOX_FALLBACK_SR)
        log.info("VoxCPM2 加载完成（%dHz）", self.sample_rate)

    # -- 锚点音 ---------------------------------------------------------
    def anchor_path(self, slot: str) -> Path:
        return self.work_dir / "speaker_refs" / f"{slot}_anchor_zh.wav"

    def _description_for(self, slot: str | None) -> str:
        descriptions = self.cfg.tts.voxcpm2_voice_descriptions or {}
        if slot and slot in descriptions:
            return descriptions[slot]
        if descriptions:
            return next(iter(descriptions.values()))
        return "一位中文播客主持人，声音沉稳清晰，标准普通话"

    def ensure_anchor(self, slot: str | None) -> Path:
        """生成（或复用）该音色槽位的中文锚点音，返回其路径。"""
        key = slot or "default"
        cached = self._anchor_cache.get(key)
        if cached is not None and cached.exists():
            return cached
        path = self.anchor_path(key)
        if path.exists() and path.stat().st_size > 0:
            self._anchor_cache[key] = path
            return path
        path.parent.mkdir(parents=True, exist_ok=True)
        log.info("VoxCPM2 VoiceDesign 生成锚点音 %s ...", path.name)
        audio = self._render(
            text=self.cfg.tts.voxcpm2_anchor_text,
            instruct=self._description_for(slot),
            target_duration=8.0,
        )
        write_wav(path, audio, self.sample_rate)
        self._anchor_cache[key] = path
        return path

    # -- 渲染 -----------------------------------------------------------
    def _render(self, *, text: str, instruct: str | None = None, ref_audio: Path | None = None,
                target_duration: float = 0.0) -> np.ndarray:
        cfg = self.cfg.tts
        # VoxCPM2 的 max_tokens 是「音频 patch」数：48kHz 下 1 patch ≈ 采样点/patch_size
        max_tokens = int(max(200, target_duration * 25)) if target_duration else 2000
        kwargs: dict = {
            "text": text,
            "max_tokens": max_tokens,
            "cfg_value": cfg.voxcpm2_cfg_value,
            "inference_timesteps": cfg.voxcpm2_timesteps,
        }
        if instruct:
            kwargs["instruct"] = instruct
        if ref_audio is not None:
            kwargs["ref_audio"] = str(ref_audio)

        parts: list[np.ndarray] = []
        for result in self.model.generate(**kwargs):
            audio = np.asarray(result.audio, dtype=np.float32).reshape(-1)
            rate = int(getattr(result, "sample_rate", 0) or self.sample_rate)
            self.sample_rate = rate
            if audio.size:
                parts.append(audio)
        if not parts:
            raise RuntimeError("VoxCPM2 未返回任何音频片段")
        return np.concatenate(parts) if len(parts) > 1 else parts[0]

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
        if not (text or "").strip():
            raise ValueError("tts_text 为空")
        if self.cfg.tts.split_guard and ("\n" in text or "\t" in text):
            raise ValueError("tts_text 不得包含换行/制表符（split_guard）")
        self.load()

        if self.voice_mode == "native":
            # voice 此处是音色槽位名（male_1 / female_1 ...），锚点音只生成一次
            anchor = self.ensure_anchor(voice or instruct)
            audio = self._render(text=text, ref_audio=anchor, target_duration=target_duration)
        else:
            ref = Path(ref_audio_path) if ref_audio_path is not None else None
            audio = self._render(text=text, ref_audio=ref, target_duration=target_duration)

        write_wav(out_wav_path, audio, self.sample_rate)
        return TTSChunkResult(
            turn_id=-1,
            speaker="",
            wav_path=str(out_wav_path),
            actual_duration=float(len(audio) / self.sample_rate),
            target_duration=target_duration,
            sample_rate=self.sample_rate,
            rtf=None,
        )

    def synthesize_batch(self, items: Sequence[TTSItem]) -> list[TTSChunkResult]:
        """VoxCPM2 无连续批处理：退化为逐句（音色由锚点音保证一致）。"""
        return [
            self.synthesize(
                text=item.text,
                ref_audio_path=item.ref_audio_path,
                ref_text=item.ref_text,
                out_wav_path=item.out_wav_path,
                target_duration=item.target_duration,
                seed=item.seed,
                voice=item.voice,
                instruct=item.instruct,
            )
            for item in items
        ]

    def unload(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
        release_memory()


__all__ = ["VoxCPM2MlxTTSEngine"]
