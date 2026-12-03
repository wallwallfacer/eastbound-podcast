"""SQLite 状态层（SPEC §4.3）：建表、幂等列迁移、CRUD。"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Iterable

from .models import EpisodeMeta
from .utils.io import utcnow_iso

SCHEMA = """
CREATE TABLE IF NOT EXISTS episodes (
    episode_id TEXT PRIMARY KEY,
    source_type TEXT NOT NULL,
    source_uri TEXT NOT NULL UNIQUE,
    feed_url TEXT,
    rss_item_guid TEXT,
    title_en TEXT,
    title_zh TEXT,
    channel_name TEXT,
    duration_sec REAL,
    has_video INTEGER NOT NULL DEFAULT 1,
    render_video INTEGER NOT NULL DEFAULT 0,  -- v0.3.0 起遗留列，恒 0（不再产出 MP4）
    diarize_device TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    current_stage TEXT DEFAULT 'none',
    error_message TEXT,
    workspace_path TEXT NOT NULL,
    publish_status TEXT NOT NULL DEFAULT 'none',
    published_at TEXT,
    rss_guid TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS stage_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    episode_id TEXT NOT NULL,
    stage_name TEXT NOT NULL,
    status TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    metrics_json TEXT,
    error_message TEXT,
    FOREIGN KEY (episode_id) REFERENCES episodes(episode_id)
);

CREATE INDEX IF NOT EXISTS idx_episodes_status ON episodes(status);
CREATE INDEX IF NOT EXISTS idx_stage_runs_ep ON stage_runs(episode_id, stage_name);
"""

# v0.1 -> v0.2 增量列（幂等迁移）
MIGRATIONS: dict[str, dict[str, str]] = {
    "episodes": {
        "render_video": "INTEGER NOT NULL DEFAULT 0",
        "diarize_device": "TEXT",
        "publish_status": "TEXT NOT NULL DEFAULT 'none'",
        # v0.2.2：反爬凭证（None / browser:<spec> / file:<path>）
        "cookies_mode": "TEXT",
    },
    "stage_runs": {},
}

METRIC_KEYS = (
    "elapsed_sec",
    "retries",
    "turns",
    "words",
    "rtf_avg",
    "peak_mem_mb",
    "device",
    "length_ratio",
    "size_bytes",
    "download_elapsed_sec",
    "ytdlp_version",
    "cookies_mode",
)


class Database:
    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path))
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.init_schema()

    # -- schema ---------------------------------------------------------
    def init_schema(self) -> None:
        self.conn.executescript(SCHEMA)
        for table, columns in MIGRATIONS.items():
            self.ensure_columns(table, columns)
        self.conn.commit()

    def existing_columns(self, table: str) -> set[str]:
        rows = self.conn.execute(f"PRAGMA table_info({table})").fetchall()
        return {row["name"] for row in rows}

    def ensure_columns(self, table: str, columns: dict[str, str]) -> list[str]:
        existing = self.existing_columns(table)
        added: list[str] = []
        for name, ddl in columns.items():
            if name in existing:
                continue
            self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}")
            added.append(name)
        if added:
            self.conn.commit()
        return added

    # -- episodes -------------------------------------------------------
    def get_episode(self, episode_id: str) -> dict | None:
        row = self.conn.execute("SELECT * FROM episodes WHERE episode_id = ?", (episode_id,)).fetchone()
        return dict(row) if row else None

    def find_by_source_uri(self, source_uri: str) -> dict | None:
        row = self.conn.execute("SELECT * FROM episodes WHERE source_uri = ?", (source_uri,)).fetchone()
        return dict(row) if row else None

    def list_episodes(self, status: str | None = None) -> list[dict]:
        if status:
            rows = self.conn.execute(
                "SELECT * FROM episodes WHERE status = ? ORDER BY created_at ASC", (status,)
            ).fetchall()
        else:
            rows = self.conn.execute("SELECT * FROM episodes ORDER BY created_at ASC").fetchall()
        return [dict(r) for r in rows]

    def insert_episode(
        self, meta: EpisodeMeta, workspace_path: str, cookies_mode: str | None = None
    ) -> bool:
        """返回 True 表示新插入；False 表示 source_uri 已存在（不静默，调用方需打印既有 id）。"""
        now = utcnow_iso()
        try:
            self.conn.execute(
                """
                INSERT INTO episodes (
                    episode_id, source_type, source_uri, feed_url, rss_item_guid, title_en,
                    channel_name, duration_sec, has_video, render_video, status, current_stage,
                    workspace_path, publish_status, rss_guid, cookies_mode, created_at, updated_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    meta.episode_id,
                    meta.source_type,
                    meta.source_uri,
                    meta.feed_url,
                    meta.rss_item_guid,
                    meta.title_en,
                    meta.channel_name,
                    meta.duration_sec,
                    int(meta.has_video),
                    0,  # render_video 遗留列，v0.3.0 起恒 0
                    "pending",
                    "none",
                    workspace_path,
                    "none",
                    meta.episode_id,
                    cookies_mode,
                    now,
                    now,
                ),
            )
            self.conn.commit()
            return True
        except sqlite3.IntegrityError:
            self.conn.rollback()
            return False

    def update_episode(self, episode_id: str, **fields: Any) -> None:
        if not fields:
            return
        allowed = {
            "title_en",
            "title_zh",
            "channel_name",
            "duration_sec",
            "has_video",
            "render_video",
            "diarize_device",
            "status",
            "current_stage",
            "error_message",
            "workspace_path",
            "publish_status",
            "published_at",
            "feed_url",
            "rss_item_guid",
            "rss_guid",
            "cookies_mode",
        }
        sets = {k: v for k, v in fields.items() if k in allowed}
        if not sets:
            return
        sets["updated_at"] = utcnow_iso()
        clause = ", ".join(f"{k} = ?" for k in sets)
        self.conn.execute(
            f"UPDATE episodes SET {clause} WHERE episode_id = ?",
            (*[int(v) if isinstance(v, bool) else v for v in sets.values()], episode_id),
        )
        self.conn.commit()

    def delete_episode(self, episode_id: str) -> None:
        self.conn.execute("DELETE FROM stage_runs WHERE episode_id = ?", (episode_id,))
        self.conn.execute("DELETE FROM episodes WHERE episode_id = ?", (episode_id,))
        self.conn.commit()

    def reset_from_stage(self, episode_id: str, stage_prefix: str) -> None:
        """把 sN 及其之后的状态清掉（容器内按 stage 名排序）。"""
        order = ["s1", "s2", "s3", "s4", "s5", "s6", "s7"]
        idx = order.index(stage_prefix)
        keep = order[:idx]
        rows = self.conn.execute(
            "SELECT id, stage_name FROM stage_runs WHERE episode_id = ?", (episode_id,)
        ).fetchall()
        for row in rows:
            if not any(row["stage_name"].startswith(p + "_") for p in keep):
                self.conn.execute("DELETE FROM stage_runs WHERE id = ?", (row["id"],))
        self.conn.execute(
            "UPDATE episodes SET status='pending', current_stage=?, error_message=NULL WHERE episode_id=?",
            (keep[-1] if keep else "none", episode_id),
        )
        self.conn.commit()

    # -- stage runs -----------------------------------------------------
    def start_stage(self, episode_id: str, stage_name: str) -> int:
        cur = self.conn.execute(
            "INSERT INTO stage_runs (episode_id, stage_name, status, started_at) VALUES (?,?,?,?)",
            (episode_id, stage_name, "running", utcnow_iso()),
        )
        self.conn.execute(
            "UPDATE episodes SET status='running', current_stage=? WHERE episode_id=?",
            (stage_name.split("_")[0], episode_id),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def finish_stage(
        self,
        run_id: int,
        status: str,
        metrics: dict[str, Any] | None = None,
        error_message: str | None = None,
    ) -> None:
        payload = None
        if metrics is not None:
            normalized = {key: metrics.get(key) for key in METRIC_KEYS}
            normalized.update({k: v for k, v in metrics.items() if k not in METRIC_KEYS})
            payload = json.dumps(normalized, ensure_ascii=False)
        self.conn.execute(
            "UPDATE stage_runs SET status=?, finished_at=?, metrics_json=?, error_message=? WHERE id=?",
            (status, utcnow_iso(), payload, error_message, run_id),
        )
        self.conn.commit()

    def stage_runs(self, episode_id: str) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM stage_runs WHERE episode_id = ? ORDER BY id ASC", (episode_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    def completed_stages(self, episode_id: str) -> set[str]:
        rows = self.conn.execute(
            "SELECT stage_name FROM stage_runs WHERE episode_id = ? AND status='completed'",
            (episode_id,),
        ).fetchall()
        return {r["stage_name"] for r in rows}

    def mark_completed(self, episode_id: str) -> None:
        self.update_episode(episode_id, status="completed", current_stage="s7", error_message=None)

    def mark_failed(self, episode_id: str, message: str) -> None:
        self.update_episode(episode_id, status="failed", error_message=message)

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "Database":
        return self

    def __exit__(self, *exc: Iterable[Any]) -> None:
        self.close()
