from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np
import pytest
import yaml

os.environ.setdefault("PODCASTDUB_DISABLE_MP", "1")

from podcast_dub.config import Glossary, Settings, load_glossary
from podcast_dub.db import Database
from podcast_dub.models import EpisodeMeta
from podcast_dub.stages.base import StageContext
from podcast_dub.utils.media import write_wav


def build_settings(tmp_path: Path) -> Settings:
    raw = yaml.safe_load(open("config/settings.yaml"))
    raw["workspace_dir"] = str(tmp_path / "ws")
    raw["db_path"] = str(tmp_path / "db" / "jobs.sqlite")
    raw["glossary_path"] = "config/global_glossary.yaml"
    raw["prompts_dir"] = "prompts"
    cfg = Settings.model_validate(raw)
    cfg.workspace.mkdir(parents=True, exist_ok=True)
    Path(cfg.db_path).parent.mkdir(parents=True, exist_ok=True)
    return cfg


@pytest.fixture()
def cfg(tmp_path):
    return build_settings(tmp_path)


@pytest.fixture()
def db(cfg):
    database = Database(cfg.db_path)
    yield database
    database.close()


@pytest.fixture()
def glossary() -> Glossary:
    return load_glossary("config/global_glossary.yaml")


@pytest.fixture()
def make_ctx(cfg, db, glossary):
    def _make(episode_id: str = "20261201_test_abcdef", duration: float = 6.0) -> StageContext:
        meta = EpisodeMeta(
            episode_id=episode_id,
            source_uri=f"/tmp/{episode_id}.mp4",
            source_type="local",
            title_en="Test Interview",
            channel_name="Test Channel",
            duration_sec=duration,
            has_video=False,
            workspace_path=episode_id,
        )
        if db.get_episode(episode_id) is None:
            db.insert_episode(meta, episode_id)
        episode_dir = cfg.episode_dir(episode_id)
        (episode_dir / "work").mkdir(parents=True, exist_ok=True)
        (episode_dir / "dist").mkdir(parents=True, exist_ok=True)
        return StageContext(
            cfg=cfg,
            db=db,
            meta=meta,
            episode_dir=episode_dir,
            glossary=glossary,
            log=logging.getLogger("test"),
        )

    return _make


@pytest.fixture()
def ctx(make_ctx):
    return make_ctx()


@pytest.fixture()
def tone_wav(tmp_path):
    def _make(duration: float = 3.0, sr: int = 16000, freq: float = 220.0, path: Path | None = None) -> Path:
        out = path or (tmp_path / f"tone_{duration}_{sr}.wav")
        t = np.arange(int(duration * sr)) / sr
        write_wav(out, 0.2 * np.sin(2 * np.pi * freq * t), sr)
        return out

    return _make
