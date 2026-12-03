from __future__ import annotations

import sqlite3

import pytest

from podcast_dub.db import Database
from podcast_dub.models import EpisodeMeta


def make_meta(uri: str = "https://example.com/a.mp3", title: str = "Test") -> EpisodeMeta:
    return EpisodeMeta(
        episode_id="20260101_test_abc123",
        source_uri=uri,
        source_type="local",
        title_en=title,
        duration_sec=10.0,
    )


def test_schema_and_columns(tmp_path):
    db = Database(tmp_path / "jobs.sqlite")
    cols = db.existing_columns("episodes")
    for name in (
        "render_video",
        "publish_status",
        "diarize_device",
        "has_video",
        "rss_item_guid",
        "rss_guid",
    ):
        assert name in cols
    db.close()


def test_ensure_columns_idempotent(tmp_path):
    db = Database(tmp_path / "jobs.sqlite")
    assert db.ensure_columns("episodes", {"render_video": "INTEGER NOT NULL DEFAULT 1"}) == []
    assert db.ensure_columns("episodes", {"new_col": "TEXT"}) == ["new_col"]
    assert db.ensure_columns("episodes", {"new_col": "TEXT"}) == []
    db.close()


def test_migration_from_v01(tmp_path):
    path = tmp_path / "old.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE episodes (
            episode_id TEXT PRIMARY KEY, source_type TEXT NOT NULL, source_uri TEXT NOT NULL UNIQUE,
            feed_url TEXT, rss_item_guid TEXT, title_en TEXT, title_zh TEXT, channel_name TEXT,
            duration_sec REAL, has_video INTEGER NOT NULL DEFAULT 1, status TEXT NOT NULL DEFAULT 'pending',
            current_stage TEXT DEFAULT 'none', error_message TEXT, workspace_path TEXT NOT NULL,
            published_at TEXT, rss_guid TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
        );
        INSERT INTO episodes (episode_id, source_type, source_uri, title_en, workspace_path, created_at, updated_at)
        VALUES ('old','local','/tmp/a.mp4','old','old','2026-01-01','2026-01-01');
        """
    )
    conn.commit()
    conn.close()

    db = Database(path)
    row = db.get_episode("old")
    assert row["render_video"] == 0  # v0.3.0 遗留列恒 0
    assert row["publish_status"] == "none"
    assert row["diarize_device"] is None
    db.close()


def test_insert_conflict_returns_false(tmp_path):
    db = Database(tmp_path / "jobs.sqlite")
    meta = make_meta()
    assert db.insert_episode(meta, meta.episode_id) is True
    duplicate = make_meta(title="Other")
    duplicate.episode_id = "20260101_other_ffffff"
    assert db.insert_episode(duplicate, duplicate.episode_id) is False
    assert db.find_by_source_uri(meta.source_uri)["episode_id"] == meta.episode_id
    db.close()


def test_stage_runs_and_metrics_keys(tmp_path):
    db = Database(tmp_path / "jobs.sqlite")
    meta = make_meta()
    db.insert_episode(meta, meta.episode_id)
    run_id = db.start_stage(meta.episode_id, "s1_ingest")
    db.finish_stage(run_id, "completed", metrics={"elapsed_sec": 1.5, "turns": 3, "extra": "x"})
    runs = db.stage_runs(meta.episode_id)
    assert runs[0]["metrics_json"]
    import json

    metrics = json.loads(runs[0]["metrics_json"])
    for key in ("elapsed_sec", "retries", "turns", "words", "rtf_avg", "peak_mem_mb", "device", "length_ratio"):
        assert key in metrics
    assert metrics["turns"] == 3
    assert db.completed_stages(meta.episode_id) == {"s1_ingest"}

    db.reset_from_stage(meta.episode_id, "s1")
    assert db.completed_stages(meta.episode_id) == set()
    db.close()


def test_update_episode_bool_coercion(tmp_path):
    db = Database(tmp_path / "jobs.sqlite")
    meta = make_meta()
    db.insert_episode(meta, meta.episode_id)
    db.update_episode(meta.episode_id, render_video=False, publish_status="published")
    row = db.get_episode(meta.episode_id)
    assert row["render_video"] == 0
    assert row["publish_status"] == "published"
    # 未知列被忽略，不抛异常也不写入
    db.update_episode(meta.episode_id, nonexistent=1)
    db.close()
