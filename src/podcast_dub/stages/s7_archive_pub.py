"""Stage 7：本地 Obsidian 归档 + RSS 发布（SPEC Stage 7）。"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

from ..models import EpisodeMeta, TranslatedDocument
from ..publishers.local_publisher import LocalPublisher
from ..publishers.s3_rss_publisher import S3RssPublisher
from ..utils.io import atomic_write_text, human_ts
from .base import Stage, StageContext

log = logging.getLogger(__name__)


def build_transcript_markdown(meta: EpisodeMeta, doc: TranslatedDocument) -> str:
    frontmatter = [
        "---",
        f"episode_id: {meta.episode_id}",
        f'title_en: "{meta.title_en.replace(chr(34), chr(39))}"',
        f'title_zh: "{doc.title_zh.replace(chr(34), chr(39))}"',
        f"source_uri: {meta.source_uri}",
        f"channel_name: {meta.channel_name}",
        f"duration_sec: {meta.duration_sec}",
        f"upload_date: {meta.upload_date or ''}",
        f"source_type: {meta.source_type}",
        "tags: [podcast, dubbed, zh]",
        "---",
        "",
    ]
    lines = [*frontmatter, f"# {doc.title_zh or meta.title_en}", ""]
    if doc.summary_zh:
        lines += [f"> {doc.summary_zh}", ""]
    for turn in doc.turns:
        role = doc.speaker_roles.get(turn.speaker, turn.speaker)
        lines += [
            f"**{role}** `{human_ts(turn.start)}`",
            "",
            turn.text_zh or turn.text_en,
            "",
            f"<sub>{turn.text_en}</sub>",
            "",
        ]
    return "\n".join(lines)


def build_shownotes_markdown(ctx: StageContext, doc: TranslatedDocument) -> str:
    footer = ctx.cfg.publisher.disclaimer_footer
    parts = [f"# {doc.title_zh or ctx.meta.title_en}", ""]
    if doc.summary_zh:
        parts += [doc.summary_zh, ""]
    if doc.shownotes_md:
        parts += [doc.shownotes_md, ""]
    if doc.chapters_zh:
        parts.append("## 章节")
        for chapter in doc.chapters_zh:
            parts.append(f"- {human_ts(chapter.start_sec)} {chapter.title}")
        parts.append("")
    parts += ["## 原节目", f"- 标题：{ctx.meta.title_en}", f"- 链接：{ctx.meta.source_uri}", ""]
    if footer:
        parts += ["---", footer]
    return "\n".join(parts)


class ArchivePublishStage(Stage):
    name = "s7_archive_pub"

    def is_complete(self, ctx: StageContext) -> bool:
        return (ctx.dist / "transcript.md").exists() and (ctx.dist / "shownotes.md").exists()

    def run(self, ctx: StageContext) -> dict:
        started = time.time()
        ctx.dist.mkdir(parents=True, exist_ok=True)
        doc = TranslatedDocument.model_validate(
            json.loads((ctx.work / "translated_zh.json").read_text(encoding="utf-8"))
        )
        atomic_write_text(ctx.dist / "transcript.md", build_transcript_markdown(ctx.meta, doc))
        atomic_write_text(ctx.dist / "shownotes.md", build_shownotes_markdown(ctx, doc))

        result = {"uploaded": [], "skipped": [], "feed_url": ""}
        if ctx.cfg.publisher.enabled:
            publisher = S3RssPublisher(ctx.cfg)
            try:
                result = publisher.publish(ctx.episode_dir, ctx.meta, doc)
                ctx.db.update_episode(
                    ctx.meta.episode_id,
                    publish_status="published",
                    published_at=datetime.now(timezone.utc).isoformat(),
                )
                log.info("RSS 发布完成：%s", result.get("feed_url"))
            except Exception as exc:  # noqa: BLE001
                ctx.db.update_episode(ctx.meta.episode_id, publish_status="failed")
                log.error("发布失败：%s", str(exc)[:300])
                raise
        else:
            result = LocalPublisher().publish(ctx.episode_dir, ctx.meta, doc)
            log.info("publisher.enabled=false，仅本地归档")

        return {
            "elapsed_sec": round(time.time() - started, 2),
            "words": len(doc.turns),
            "device": None,
        }
