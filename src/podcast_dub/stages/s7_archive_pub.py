"""Stage 7：本地 Obsidian 归档 + RSS 发布（SPEC Stage 7）。"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

from ..models import Chapter, EpisodeMeta, TranslatedDocument
from ..publishers.local_publisher import LocalPublisher
from ..publishers.s3_rss_publisher import S3RssPublisher
from ..utils.io import atomic_write_text, human_ts
from ..utils.timeline import strip_llm_timestamps
from .base import Stage, StageContext

log = logging.getLogger(__name__)


def load_timeline(work: Path) -> dict:
    """读 S6 产出的中文时间轴；缺失时返回空 dict（旧工作区可重跑）。"""
    path = work / "timeline.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        log.warning("timeline.json 读取失败，回退原始时间戳：%s", str(exc)[:200])
        return {}


def build_transcript_markdown(meta: EpisodeMeta, doc: TranslatedDocument, timeline: dict | None = None) -> str:
    starts = (timeline or {}).get("turns") or {}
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
        shown_at = starts.get(str(turn.turn_id), turn.start)
        lines += [
            f"**{role}** `{human_ts(float(shown_at))}`",
            "",
            turn.text_zh or turn.text_en,
            "",
            f"<sub>{turn.text_en}</sub>",
            "",
        ]
    return "\n".join(lines)


def build_shownotes_markdown(ctx: StageContext, doc: TranslatedDocument, timeline: dict | None = None) -> str:
    footer = ctx.cfg.publisher.disclaimer_footer
    parts = [f"# {doc.title_zh or ctx.meta.title_en}", ""]
    if doc.summary_zh:
        parts += [doc.summary_zh, ""]
    if doc.shownotes_md:
        parts += [strip_llm_timestamps(doc.shownotes_md), ""]
    chapters = [Chapter.model_validate(c) for c in (timeline or {}).get("chapters") or []] or doc.chapters_zh
    if chapters:
        parts.append("## 章节")
        for chapter in chapters:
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
        timeline = load_timeline(ctx.work)
        atomic_write_text(ctx.dist / "transcript.md", build_transcript_markdown(ctx.meta, doc, timeline))
        atomic_write_text(ctx.dist / "shownotes.md", build_shownotes_markdown(ctx, doc, timeline))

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
