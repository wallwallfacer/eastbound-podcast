"""S3 兼容存储上传 + 标准播客 feed.xml 生成（SPEC Stage 7）。"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from email.utils import format_datetime
from pathlib import Path
from xml.sax.saxutils import escape

from ..config import Settings
from ..models import EpisodeMeta, TranslatedDocument
from ..utils.io import atomic_write_json, human_ts

log = logging.getLogger(__name__)


def _rfc2822(iso: str | None) -> str:
    if iso:
        try:
            dt = datetime.fromisoformat(iso.replace("Z", "+00:00"))
        except ValueError:
            dt = datetime.now(timezone.utc)
    else:
        dt = datetime.now(timezone.utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return format_datetime(dt)


def build_feed_xml(items: list[dict], cfg: Settings) -> str:
    """items: [{episode_id, title_zh, description, pub_date, duration_sec, enclosure_url, size, cover_url}]"""
    pub = cfg.publisher
    base = pub.public_base_url.rstrip("/")
    parts: list[str] = []
    parts.append('<?xml version="1.0" encoding="UTF-8"?>')
    parts.append(
        '<rss version="2.0" '
        'xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd" '
        'xmlns:atom="http://www.w3.org/2005/Atom" '
        'xmlns:content="http://purl.org/rss/1.0/modules/content/">'
    )
    parts.append("<channel>")
    parts.append(f"<title>{escape(pub.podcast_title)}</title>")
    parts.append(f"<link>{escape(base)}</link>")
    parts.append(f"<description>{escape(pub.podcast_description)}</description>")
    parts.append(f"<language>{escape(pub.podcast_language)}</language>")
    parts.append(
        f'<atom:link href="{escape(base)}/feed.xml" rel="self" type="application/rss+xml"/>'
    )
    parts.append(f"<itunes:author>{escape(pub.podcast_author)}</itunes:author>")
    parts.append(
        "<itunes:owner>"
        f"<itunes:name>{escape(pub.podcast_author)}</itunes:name>"
        f"<itunes:email>{escape(pub.podcast_email)}</itunes:email>"
        "</itunes:owner>"
    )
    parts.append(f'<itunes:image href="{escape(pub.podcast_cover_url)}"/>')
    parts.append(f'<itunes:category text="{escape(pub.podcast_category)}"/>')
    parts.append("<itunes:explicit>false</itunes:explicit>")
    for item in items:
        parts.append("<item>")
        parts.append(f"<title>{escape(item['title_zh'])}</title>")
        parts.append(f"<description>{escape(item.get('description') or '')}</description>")
        parts.append(f"<link>{escape(item.get('link') or base)}</link>")
        parts.append(f'<guid isPermaLink="false">{escape(item["episode_id"])}</guid>')
        parts.append(f"<pubDate>{_rfc2822(item.get('pub_date'))}</pubDate>")
        parts.append(f"<itunes:duration>{human_ts(item.get('duration_sec') or 0)}</itunes:duration>")
        parts.append(f'<itunes:image href="{escape(item.get("cover_url") or pub.podcast_cover_url)}"/>')
        parts.append(
            f'<enclosure url="{escape(item["enclosure_url"])}" '
            f'length="{int(item.get("size") or 0)}" type="audio/mpeg"/>'
        )
        parts.append("<itunes:explicit>false</itunes:explicit>")
        parts.append("</item>")
    parts.append("</channel>")
    parts.append("</rss>")
    return "\n".join(parts) + "\n"


class S3RssPublisher:
    def __init__(self, cfg: Settings, client=None):
        self.cfg = cfg
        self._client = client

    @property
    def client(self):
        if self._client is None:
            import boto3

            self._client = boto3.client(
                "s3",
                endpoint_url=self.cfg.publisher.endpoint_url,
                region_name=self.cfg.publisher.region_name,
                aws_access_key_id=__import__("os").environ.get("S3_ACCESS_KEY_ID"),
                aws_secret_access_key=__import__("os").environ.get("S3_SECRET_ACCESS_KEY"),
            )
        return self._client

    @staticmethod
    def _etag(path: Path) -> str:
        return hashlib.md5(path.read_bytes()).hexdigest()

    def publish(self, episode_dir: Path, meta: EpisodeMeta, translated: TranslatedDocument) -> dict:
        pub = self.cfg.publisher
        dist = episode_dir / "dist"
        state_path = episode_dir / "work" / "s3_state.json"
        state: dict = {}
        if state_path.exists():
            state = json.loads(state_path.read_text(encoding="utf-8"))

        uploaded: list[str] = []
        skipped: list[str] = []
        targets: list[tuple[Path, str]] = []
        mp3 = dist / "episode_zh.mp3"
        if mp3.exists():
            targets.append((mp3, f"{meta.episode_id}/episode_zh.mp3"))
        mp4 = dist / "episode_zh.mp4"
        if mp4.exists():
            targets.append((mp4, f"{meta.episode_id}/episode_zh.mp4"))
        if meta.cover_path and Path(meta.cover_path).exists():
            targets.append((Path(meta.cover_path), "cover.jpg"))

        for path, key in targets:
            etag = self._etag(path)
            size = path.stat().st_size
            previous = state.get(key) or {}
            if previous.get("etag") == etag and previous.get("size") == size:
                skipped.append(key)
                continue
            extra = {"ContentType": "image/jpeg"} if key.endswith(".jpg") else {}
            self.client.upload_file(
                str(path), pub.bucket_name, key, ExtraArgs=extra or None
            )
            state[key] = {"etag": etag, "size": size}
            uploaded.append(key)

        # feed.xml 汇总
        base = pub.public_base_url.rstrip("/")
        entry = {
            "episode_id": meta.episode_id,
            "title_zh": translated.title_zh or meta.title_en,
            "description": (translated.summary_zh or "") + "\n\n" + pub.disclaimer_footer,
            "link": base,
            "pub_date": datetime.now(timezone.utc).isoformat(),
            "duration_sec": meta.duration_sec,
            "enclosure_url": f"{base}/{meta.episode_id}/episode_zh.mp3",
            "size": mp3.stat().st_size if mp3.exists() else 0,
            "cover_url": pub.podcast_cover_url,
        }
        feed = build_feed_xml([entry], self.cfg)
        feed_path = episode_dir / "work" / "feed.xml"
        feed_path.write_text(feed, encoding="utf-8")
        self.client.upload_file(str(feed_path), pub.bucket_name, "feed.xml", ExtraArgs={"ContentType": "application/rss+xml"})
        uploaded.append("feed.xml")
        atomic_write_json(state_path, state)

        feed_url = f"{base}/feed.xml"
        return {"uploaded": uploaded, "skipped": skipped, "feed_url": feed_url}
