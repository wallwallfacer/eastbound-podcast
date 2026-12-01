"""yt-dlp 适配器：YouTube / Apple Podcasts 单集页 / 音频直链（SPEC §5.2 第 3 条）。"""

from __future__ import annotations

import logging
from pathlib import Path

from ..config import Settings
from ..interfaces.source import SourceAdapter
from ..models import Chapter, EpisodeMeta, SourceCandidate
from ..utils.io import make_episode_id
from ..utils.media import ffmpeg, ffmpeg_toolchain_dir, probe_media_streams

log = logging.getLogger(__name__)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def parse_section(section: str | None) -> list[dict] | None:
    """`"14-74"` / `"00:00:14-00:01:14"` -> yt-dlp download_ranges。"""
    if not section:
        return None
    parts = section.split("-")
    if len(parts) != 2:
        raise ValueError(f"非法 --section: {section}（应为 start-end，单位秒）")
    start, end = (float(p) for p in parts)
    if end <= start:
        raise ValueError(f"--section 结束时间必须大于开始时间: {section}")
    return [{"start_time": start, "end_time": end}]


class YtdlpSource(SourceAdapter):  # type: ignore[misc]
    def __init__(self, cfg: Settings):
        self.cfg = cfg

    def can_handle(self, uri: str) -> bool:
        return uri.lower().startswith(("http://", "https://")) and not uri.startswith("rss+")

    def discover(self, uri: str, latest: int = 1, match: str | None = None) -> list[SourceCandidate]:
        import yt_dlp

        with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "noplaylist": True}) as ydl:
            info = ydl.extract_info(uri, download=False)
        if info.get("_type") == "playlist":
            entries = [e for e in info.get("entries") or [] if e]
        else:
            entries = [info]
        out: list[SourceCandidate] = []
        for entry in entries[:latest]:
            title = entry.get("title") or entry.get("id") or uri
            if match and match.lower() not in title.lower():
                continue
            out.append(
                SourceCandidate(
                    source_type="url",
                    source_uri=entry.get("webpage_url") or uri,
                    title_en=title,
                    channel_name=entry.get("uploader") or entry.get("channel") or "",
                    upload_date=entry.get("upload_date"),
                    duration_sec=entry.get("duration"),
                    description_en=entry.get("description") or "",
                    cover_url=entry.get("thumbnail"),
                )
            )
        return out

    def fetch(
        self,
        candidate: SourceCandidate,
        output_dir: Path,
        force_no_video: bool = False,
    ) -> EpisodeMeta:
        import yt_dlp

        output_dir.mkdir(parents=True, exist_ok=True)
        opts = self.build_opts(output_dir, force_no_video)

        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(candidate.source_uri, download=True)

        media = self._find_media(output_dir)
        if media is None:
            raise RuntimeError(f"yt-dlp 未产出媒体文件：{output_dir}")

        probe = probe_media_streams(media)
        has_video = bool(probe["has_video"]) and not force_no_video

        cover = self._ensure_cover(output_dir)
        title = candidate.title_en or info.get("title") or media.stem
        upload_date = candidate.upload_date or info.get("upload_date")
        if upload_date and len(upload_date) == 8:
            upload_date = f"{upload_date[:4]}-{upload_date[4:6]}-{upload_date[6:]}"

        return EpisodeMeta(
            episode_id=make_episode_id(title, candidate.source_uri, upload_date),
            source_uri=candidate.source_uri,
            source_type="url",
            feed_url=candidate.feed_url,
            rss_item_guid=candidate.rss_item_guid,
            title_en=title,
            channel_name=candidate.channel_name or info.get("uploader") or "",
            upload_date=upload_date,
            duration_sec=float(probe["duration_sec"] or candidate.duration_sec or info.get("duration") or 0.0),
            description_en=candidate.description_en or info.get("description") or "",
            original_chapters=self._chapters(info),
            has_video=has_video,
            render_video=has_video and self.cfg.mastering.render_video,
            raw_media_path=str(media),
            cover_path=str(cover) if cover else None,
        )

    # -- helpers --------------------------------------------------------
    def build_opts(self, output_dir: Path, force_no_video: bool = False) -> dict:
        """构造 yt-dlp 参数（--no-video 时 format 降级，SPEC F10）。"""
        fmt = (
            self.cfg.ingest.ytdlp_format_audio_only
            if force_no_video
            else self.cfg.ingest.ytdlp_format
        )
        ranges = parse_section(self.cfg.ingest.section)
        opts: dict = {
            "format": fmt,
            "outtmpl": str(output_dir / "raw_media.%(ext)s"),
            "writethumbnail": True,
            "writeinfojson": True,
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
            "ffmpeg_location": str(
                ffmpeg_toolchain_dir(self.cfg.workspace_dir, self.cfg.tools.ffmpeg_path)
            ),
            "retries": 3,
            "http_headers": {"User-Agent": self.cfg.ingest.user_agent},
        }
        if ranges:
            opts["download_ranges"] = lambda info, ydl: ranges  # noqa: ARG005
            opts["force_keyframes_at_cuts"] = True
        return opts

    @staticmethod
    def _find_media(output_dir: Path) -> Path | None:
        candidates = [
            p
            for p in sorted(output_dir.glob("raw_media.*"))
            if p.suffix.lower() not in IMAGE_EXTS
            and not p.name.endswith(".info.json")
            and not p.name.endswith(".part")
            and p.suffix.lower() not in {".json", ".txt"}
        ]
        if not candidates:
            return None
        # 优先真实音视频后缀，其次体积最大者
        audio_video = [p for p in candidates if p.suffix.lower() in {".mp4", ".m4a", ".mkv", ".webm", ".mp3", ".wav"}]
        pool = audio_video or candidates
        return max(pool, key=lambda p: p.stat().st_size)

    def _ensure_cover(self, output_dir: Path) -> Path | None:
        for img in sorted(output_dir.glob("raw_media.*")):
            if img.suffix.lower() not in IMAGE_EXTS:
                continue
            cover = output_dir / "cover.jpg"
            if img.suffix.lower() in {".jpg", ".jpeg"}:
                if img != cover:
                    img.replace(cover)
            else:
                ffmpeg(["-i", str(img), "-frames:v", "1", str(cover)], ffmpeg_path=self.cfg.tools.ffmpeg_path)
                img.unlink(missing_ok=True)
            return cover
        return None

    @staticmethod
    def _chapters(info: dict) -> list[Chapter]:
        chapters = []
        for item in info.get("chapters") or []:
            try:
                chapters.append(
                    Chapter(
                        start_sec=float(item.get("start_time") or 0.0),
                        end_sec=float(item.get("end_time") or 0.0),
                        title=str(item.get("title") or ""),
                    )
                )
            except Exception:  # noqa: BLE001
                continue
        return chapters
