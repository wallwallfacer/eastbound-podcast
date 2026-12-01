"""本地归档发布器（调试/离线模式，SPEC §3）。"""

from __future__ import annotations

import logging
from pathlib import Path

from ..models import EpisodeMeta, TranslatedDocument

log = logging.getLogger(__name__)


class LocalPublisher:
    def publish(self, episode_dir: Path, meta: EpisodeMeta, translated: TranslatedDocument) -> dict:
        log.info("本地发布器：产物保留在 %s", episode_dir / "dist")
        produced = sorted(p.name for p in (episode_dir / "dist").glob("*") if p.is_file())
        return {"uploaded": [], "skipped": produced, "feed_url": ""}
