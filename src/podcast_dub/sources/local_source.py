"""本地文件输入适配器（SPEC §5.2 第 1 条）。"""

from __future__ import annotations

import shutil
from pathlib import Path

from ..config import Settings
from ..interfaces.source import SourceAdapter
from ..models import EpisodeMeta, SourceCandidate
from ..utils.io import make_episode_id
from ..utils.media import probe_media_streams

MEDIA_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4a", ".mp3", ".wav", ".flac", ".aac", ".ogg", ".opus"}
SIDECAR_SUFFIXES = (".json3", ".vtt", ".srt")


class LocalSource(SourceAdapter):  # type: ignore[misc]
    def __init__(self, cfg: Settings):
        self.cfg = cfg

    def can_handle(self, uri: str) -> bool:
        try:
            path = Path(uri).expanduser()
            if not path.exists() or path.is_dir():
                return False
            return path.suffix.lower() not in {".xml", ".rss", ".atom"}
        except OSError:
            return False

    def discover(self, uri: str, latest: int = 1, match: str | None = None) -> list[SourceCandidate]:
        path = Path(uri).expanduser().resolve()
        return [
            SourceCandidate(
                source_type="local",
                source_uri=str(path),
                title_en=path.stem,
            )
        ][:latest]

    def fetch(self, candidate: SourceCandidate, output_dir: Path) -> EpisodeMeta:
        src = Path(candidate.source_uri)
        output_dir.mkdir(parents=True, exist_ok=True)
        media = output_dir / f"raw_media{src.suffix.lower()}"
        if not media.exists() or media.stat().st_size != src.stat().st_size:
            shutil.copyfile(src, media)

        info = probe_media_streams(media)
        has_video = bool(info["has_video"])
        cover = None
        for name in ("cover.jpg", "cover.png", "cover.jpeg"):
            candidate_cover = src.parent / name
            if candidate_cover.exists():
                cover = output_dir / "cover.jpg"
                shutil.copyfile(candidate_cover, cover)
                break

        title = candidate.title_en or src.stem
        captions = self._sidecar_captions(src, output_dir)
        return EpisodeMeta(
            episode_id=make_episode_id(title, candidate.source_uri),
            source_uri=candidate.source_uri,
            source_type="local",
            feed_url=candidate.feed_url,
            rss_item_guid=candidate.rss_item_guid,
            title_en=title,
            channel_name=candidate.channel_name or "Local",
            duration_sec=float(info["duration_sec"]),
            description_en=candidate.description_en,
            has_video=has_video,
            raw_media_path=str(media),
            cover_path=str(cover) if cover else None,
            captions_path=str(captions) if captions else None,
            captions_kind="manual" if captions else None,
        )

    @staticmethod
    def _sidecar_captions(src: Path, output_dir: Path) -> Path | None:
        """同名 sidecar 字幕（`ep.mp4` + `ep.srt`）拷进 `work/captions/`，交给 S2 字幕通道。"""
        for suffix in SIDECAR_SUFFIXES:
            candidate = src.with_suffix(suffix)
            if not candidate.is_file():
                continue
            target = output_dir / "captions" / f"raw_media{suffix}"
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists() or target.stat().st_size != candidate.stat().st_size:
                shutil.copyfile(candidate, target)
            return target
        return None
