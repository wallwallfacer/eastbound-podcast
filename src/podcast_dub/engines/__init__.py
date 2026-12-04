"""TTS 引擎工厂（SPEC §5.1，v0.4.0 多引擎）。"""

from __future__ import annotations

from pathlib import Path

from ..config import Settings
from ..interfaces.tts import TTSEngine


def create_tts_engine(cfg: Settings, *, work_dir: Path | None = None) -> TTSEngine:
    """按 `tts.engine` 路由到具体引擎；未知引擎直接报错（配置错误不该静默降级）。"""
    engine = cfg.tts.engine
    if engine == "voxcpm2":
        from .voxcpm2_mlx_tts import VoxCPM2MlxTTSEngine

        return VoxCPM2MlxTTSEngine(cfg, work_dir=work_dir)
    if engine == "qwen3_mlx":
        from .qwen3_mlx_tts import Qwen3MlxTTSEngine

        return Qwen3MlxTTSEngine(cfg)
    raise ValueError(f"未知的 tts.engine：{engine}（只支持 qwen3_mlx / voxcpm2）")


__all__ = ["create_tts_engine"]
