"""Stage 基类与统一上下文（SPEC §3 stages/base.py）。"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from ..config import Glossary, Settings
from ..db import Database
from ..models import EpisodeMeta
from ..utils.io import atomic_write_json, read_json

STAGE_NAMES = [
    "s1_ingest",
    "s2_asr_diarize",
    "s3_ref_mining",
    "s4_translate",
    "s5_tts",
    "s6_mastering",
    "s7_archive_pub",
]


@dataclass
class StageContext:
    cfg: Settings
    db: Database
    meta: EpisodeMeta
    episode_dir: Path
    glossary: Glossary
    log: logging.Logger
    extras: dict = field(default_factory=dict)

    @property
    def work(self) -> Path:
        return self.episode_dir / "work"

    @property
    def dist(self) -> Path:
        return self.episode_dir / "dist"

    @property
    def progress_path(self) -> Path:
        return self.work / "progress.json"

    def save_meta(self) -> None:
        atomic_write_json(self.episode_dir / "meta.json", self.meta)

    def load_json(self, name: str):
        return read_json(self.work / name)


class Stage:
    name: str = "base"

    def is_complete(self, ctx: StageContext) -> bool:
        raise NotImplementedError

    def run(self, ctx: StageContext) -> dict:
        raise NotImplementedError

    def __str__(self) -> str:  # pragma: no cover
        return self.name


STAGE_ARTIFACTS: dict[str, list[str]] = {
    "s1_ingest": ["work/audio_16k_mono.wav", "work/audio_44k_stereo.wav", "work/raw_media.*", "work/captions"],
    "s2_asr_diarize": ["work/diarized_en.json", "work/diarize_chunks", "work/captions_repaired.json"],
    "s3_ref_mining": ["work/speaker_refs.json", "work/speaker_refs"],
    "s4_translate": ["work/translated_zh.json"],
    "s5_tts": ["work/tts_manifest.jsonl", "work/tts_manifest.json", "work/tts"],
    "s6_mastering": ["work/alignment_plan.json", "work/voice_track.wav", "work/mix.wav", "work/stretch", "dist"],
    "s7_archive_pub": ["dist/transcript.md", "dist/shownotes.md"],
}


def clean_from(ctx: StageContext, stage_prefix: str) -> list[str]:
    """删除 stage_prefix 及其之后各阶段的产物，保证 retry 真正重跑（不再命中 is_complete）。"""
    import shutil

    if stage_prefix not in STAGE_ARTIFACTS:
        stage_prefix = next(n for n in STAGE_ARTIFACTS if n.startswith(stage_prefix))
    start = list(STAGE_ARTIFACTS).index(stage_prefix)
    removed: list[str] = []
    for name in list(STAGE_ARTIFACTS)[start:]:
        for pattern in STAGE_ARTIFACTS[name]:
            for path in ctx.episode_dir.glob(pattern) if "*" in pattern else [ctx.episode_dir / pattern]:
                if path.is_dir():
                    shutil.rmtree(path, ignore_errors=True)
                    removed.append(str(path))
                elif path.exists():
                    path.unlink(missing_ok=True)
                    removed.append(str(path))
    return removed


def load_meta(episode_dir: Path) -> EpisodeMeta:
    return EpisodeMeta.model_validate(read_json(episode_dir / "meta.json"))
