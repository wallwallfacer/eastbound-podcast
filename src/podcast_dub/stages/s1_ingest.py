"""Stage 1：多源素材拉取与音频标准化（SPEC Stage 1）。"""

from __future__ import annotations

import logging
import time
from pathlib import Path

from ..models import SourceCandidate
from ..sources.local_source import LocalSource
from ..sources.podcast_rss_source import PodcastRssSource
from ..sources.ytdlp_source import YtdlpSource
from ..utils.media import extract_wav_16k_mono, extract_wav_44k_stereo
from .base import Stage, StageContext

log = logging.getLogger(__name__)


def build_adapters(cfg) -> list:
    """适配器优先级：本地文件 -> 播客 RSS -> yt-dlp（SPEC §5.2）。"""
    return [LocalSource(cfg), PodcastRssSource(cfg), YtdlpSource(cfg)]


def pick_adapter(cfg, uri: str):
    for adapter in build_adapters(cfg):
        if adapter.can_handle(uri):
            return adapter
    raise RuntimeError(f"没有可处理该输入的适配器：{uri}")


class IngestStage(Stage):
    name = "s1_ingest"

    def __init__(self, force_no_video: bool = False):
        self.force_no_video = force_no_video

    def is_complete(self, ctx: StageContext) -> bool:
        meta_file = ctx.episode_dir / "meta.json"
        return (
            meta_file.exists()
            and (ctx.work / "audio_16k_mono.wav").exists()
            and (ctx.work / "audio_44k_stereo.wav").exists()
        )

    def run(self, ctx: StageContext) -> dict:
        started = time.time()
        ctx.work.mkdir(parents=True, exist_ok=True)
        from ..utils.io import split_section_suffix

        uri, section = split_section_suffix(ctx.meta.source_uri)
        if section:
            ctx.cfg.ingest.section = section
        adapter = pick_adapter(ctx.cfg, uri)
        candidates = adapter.discover(uri, latest=1)
        if not candidates:
            raise RuntimeError(f"未发现任何候选单集：{uri}")
        candidate: SourceCandidate = candidates[0]
        candidate.title_en = candidate.title_en or ctx.meta.title_en
        meta = adapter.fetch(candidate, ctx.work, force_no_video=self.force_no_video)
        # DB 里的 episode_id 是权威值：Stage 1 只补齐元数据，不换 id（SPEC §4.5 稳定映射）
        meta.episode_id = ctx.meta.episode_id
        meta.render_video = meta.has_video and ctx.cfg.mastering.render_video
        ctx.meta = meta
        ctx.save_meta()
        ctx.db.update_episode(
            meta.episode_id,
            has_video=meta.has_video,
            render_video=meta.render_video,
            duration_sec=meta.duration_sec,
            title_en=meta.title_en,
            channel_name=meta.channel_name,
        )

        extract_wav_16k_mono(meta.raw_media_path, ctx.work / "audio_16k_mono.wav", ctx.cfg.tools.ffmpeg_path)
        extract_wav_44k_stereo(meta.raw_media_path, ctx.work / "audio_44k_stereo.wav", ctx.cfg.tools.ffmpeg_path)
        ctx.save_meta()
        log.info(
            "Stage1 完成：has_video=%s render_video=%s 时长=%.1fs",
            meta.has_video,
            meta.render_video,
            meta.duration_sec,
        )
        return {"elapsed_sec": round(time.time() - started, 2), "device": None}
