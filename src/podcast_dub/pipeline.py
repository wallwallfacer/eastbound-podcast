"""7 阶段串行编排器与状态推进（SPEC §3 pipeline.py）。"""

from __future__ import annotations

import logging
import time
from pathlib import Path

from .config import Settings, load_glossary
from .db import Database
from .models import EpisodeMeta
from .stages.base import STAGE_NAMES, Stage, StageContext
from .stages.s1_ingest import IngestStage
from .stages.s2_asr_diarize import AsrDiarizeStage
from .stages.s3_ref_mining import RefMiningStage
from .stages.s4_translate import TranslateStage
from .stages.s5_tts import TTSStage
from .stages.s6_mastering import MasteringStage
from .stages.s7_archive_pub import ArchivePublishStage
from .utils.memory import prevent_sleep

log = logging.getLogger(__name__)

STAGE_CLASSES: dict[str, type[Stage]] = {
    "s1_ingest": IngestStage,
    "s2_asr_diarize": AsrDiarizeStage,
    "s3_ref_mining": RefMiningStage,
    "s4_translate": TranslateStage,
    "s5_tts": TTSStage,
    "s6_mastering": MasteringStage,
    "s7_archive_pub": ArchivePublishStage,
}


def build_context(
    cfg: Settings,
    db: Database,
    meta: EpisodeMeta,
    workspace_path: str,
    log: logging.Logger,
) -> StageContext:
    episode_dir = cfg.episode_dir(workspace_path)
    episode_dir.mkdir(parents=True, exist_ok=True)
    glossary = load_glossary(cfg.glossary_path)
    return StageContext(
        cfg=cfg,
        db=db,
        meta=meta,
        episode_dir=episode_dir,
        glossary=glossary,
        log=log,
    )


def run_episode(
    cfg: Settings,
    db: Database,
    episode_id: str,
    until: str | None = None,
    caffeinate: bool = True,
    force_no_video: bool = False,
) -> dict:
    row = db.get_episode(episode_id)
    if row is None:
        raise KeyError(f"未知任务：{episode_id}")
    meta_file = cfg.episode_dir(row["workspace_path"]) / "meta.json"
    meta = (
        EpisodeMeta.model_validate_json(meta_file.read_text(encoding="utf-8"))
        if meta_file.exists()
        else EpisodeMeta(
            episode_id=row["episode_id"],
            source_uri=row["source_uri"],
            source_type=row["source_type"],
            title_en=row["title_en"] or row["source_uri"],
        )
    )
    logger = logging.getLogger(f"pipeline.{episode_id}")
    ctx = build_context(cfg, db, meta, row["workspace_path"], logger)

    stop_index = STAGE_NAMES.index(next(n for n in STAGE_NAMES if n.startswith(until))) if until else len(STAGE_NAMES)
    completed = db.completed_stages(episode_id)
    results: dict[str, dict] = {}

    with (prevent_sleep() if caffeinate else _nullcontext()):
        for name in STAGE_NAMES[: stop_index + 1]:
            if name in completed:
                log.info("跳过已完成阶段：%s", name)
                continue
            stage_cls = STAGE_CLASSES[name]
            if name == "s1_ingest":
                stage: Stage = IngestStage(force_no_video=force_no_video)
            else:
                stage = stage_cls()
            if stage.is_complete(ctx):
                log.info("阶段产物已存在，跳过：%s", name)
                continue
            run_id = db.start_stage(episode_id, name)
            log.info("=== %s 开始 ===", name)
            started = time.time()
            try:
                metrics = stage.run(ctx)
            except Exception as exc:  # noqa: BLE001
                db.finish_stage(run_id, "failed", error_message=str(exc)[:2000])
                db.mark_failed(episode_id, f"{name}: {exc}")
                log.error("=== %s 失败：%s ===", name, exc)
                raise
            db.finish_stage(run_id, "completed", metrics=metrics)
            results[name] = metrics
            log.info("=== %s 完成（%.1fs）===", name, time.time() - started)

    db.mark_completed(episode_id)
    return results


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *exc) -> None:
        return None
