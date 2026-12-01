"""英文播客 RSS Feed 适配器（SPEC §5.2 第 2 条）。"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from urllib.parse import urlparse

import httpx

from ..config import Settings
from ..interfaces.source import SourceAdapter
from ..models import EpisodeMeta, SourceCandidate
from ..utils.io import make_episode_id
from ..utils.media import probe_media_streams

log = logging.getLogger(__name__)

AUDIO_EXTS = (".mp3", ".m4a", ".wav", ".aac", ".ogg")


class PodcastRssSource(SourceAdapter):  # type: ignore[misc]
    def __init__(self, cfg: Settings, client: httpx.Client | None = None):
        self.cfg = cfg
        self._client = client

    # -- 探测 -----------------------------------------------------------
    @property
    def client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(
                timeout=self.cfg.ingest.http_timeout_sec,
                follow_redirects=True,
                headers={"User-Agent": self.cfg.ingest.user_agent},
            )
        return self._client

    def can_handle(self, uri: str) -> bool:
        if uri.startswith("rss+"):
            return True
        lowered = uri.lower()
        local = Path(uri).expanduser()
        if local.exists():
            # 本地 feed 文件按扩展名/内容判定，媒体文件交回 LocalSource
            return local.suffix.lower() in {".xml", ".rss", ".atom"}
        if ".xml" in lowered or "/feed" in lowered or "/rss" in lowered:
            return True
        if not lowered.startswith(("http://", "https://")):
            return False
        try:
            head = self.client.head(uri)
            ctype = (head.headers.get("content-type") or "").lower()
            if "xml" in ctype:
                return True
            body = self.client.get(uri, headers={"Range": "bytes=0-511"}).content[:512]
            return b"<rss" in body or b"<feed" in body
        except Exception:
            return False

    # -- 解析 -----------------------------------------------------------
    def _feed_bytes(self, uri: str) -> bytes:
        if uri.startswith("rss+"):
            uri = uri[4:]
        if Path(uri).expanduser().exists():
            return Path(uri).expanduser().read_bytes()
        resp = self.client.get(uri)
        resp.raise_for_status()
        return resp.content

    def discover(self, uri: str, latest: int = 1, match: str | None = None) -> list[SourceCandidate]:
        import feedparser

        parsed = feedparser.parse(self._feed_bytes(uri))
        feed = parsed.get("feed", {}) or {}
        channel = feed.get("title") or ""
        feed_cover = (feed.get("image", {}) or {}).get("href") or (feed.get("itunes_image", {}) or {}).get("href")
        feed_self = uri[4:] if uri.startswith("rss+") else uri

        entries = sorted(
            list(parsed.entries),
            key=lambda e: e.get("published_parsed") or e.get("updated_parsed") or (0, 0, 0),
            reverse=True,
        )
        out: list[SourceCandidate] = []
        for entry in entries:
            title = entry.get("title") or ""
            if match and match.lower() not in title.lower():
                continue
            audio_url = None
            for enc in entry.get("enclosures", []) or []:
                href = enc.get("href") or ""
                etype = (enc.get("type") or "").lower()
                if etype.startswith("audio/") or href.lower().endswith(AUDIO_EXTS):
                    audio_url = href
                    break
            if not audio_url:
                continue
            cover = (entry.get("image", {}) or {}).get("href") or feed_cover
            published = ""
            if entry.get("published_parsed"):
                tm = entry["published_parsed"]
                published = f"{tm[0]:04d}-{tm[1]:02d}-{tm[2]:02d}"
            out.append(
                SourceCandidate(
                    source_type="podcast_rss",
                    source_uri=audio_url,
                    feed_url=feed_self,
                    rss_item_guid=entry.get("id"),
                    title_en=title,
                    channel_name=channel,
                    upload_date=published or None,
                    description_en=re.sub(r"<[^>]+>", "", entry.get("description") or entry.get("summary") or ""),
                    cover_url=cover,
                )
            )
            if len(out) >= latest:
                break
        return out

    # -- 下载 -----------------------------------------------------------
    def fetch(
        self,
        candidate: SourceCandidate,
        output_dir: Path,
        force_no_video: bool = False,
    ) -> EpisodeMeta:
        output_dir.mkdir(parents=True, exist_ok=True)
        url = candidate.source_uri
        ext = Path(urlparse(url).path).suffix.lower() or ".mp3"
        media = output_dir / f"raw_media{ext}"
        if not media.exists():
            with self.client.stream("GET", url) as resp:
                resp.raise_for_status()
                with media.open("wb") as fh:
                    for chunk in resp.iter_bytes():
                        fh.write(chunk)

        cover = None
        if candidate.cover_url:
            cover = output_dir / "cover.jpg"
            if not cover.exists():
                try:
                    resp = self.client.get(candidate.cover_url)
                    resp.raise_for_status()
                    cover.write_bytes(resp.content)
                except Exception as exc:  # noqa: BLE001
                    log.warning("封面下载失败：%s", exc)
                    cover = None

        info = probe_media_streams(media)
        title = candidate.title_en or candidate.source_uri
        return EpisodeMeta(
            episode_id=make_episode_id(title, candidate.source_uri, candidate.upload_date),
            source_uri=candidate.source_uri,
            source_type="podcast_rss",
            feed_url=candidate.feed_url,
            rss_item_guid=candidate.rss_item_guid,
            title_en=title,
            channel_name=candidate.channel_name or "",
            upload_date=candidate.upload_date,
            duration_sec=float(candidate.duration_sec or info["duration_sec"]),
            description_en=candidate.description_en,
            # 纯音频播客恒无视频轨（SPEC §5.2）
            has_video=False,
            render_video=False,
            raw_media_path=str(media),
            cover_path=str(cover) if cover else None,
        )
