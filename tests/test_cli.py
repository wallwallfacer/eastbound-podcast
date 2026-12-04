"""CLI 层测试：`dub rm` 与 `dub list --status`（离线，仅 SQLite + 文件系统）。"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from podcast_dub.cli import app
from podcast_dub.db import Database
from podcast_dub.models import EpisodeMeta

RUNNER = CliRunner()
# rich 在 80 列下会截断 episode_id，测试里放大终端宽度
WIDE = {"terminal_width": 200}
REPO = Path(__file__).resolve().parents[1]


@pytest.fixture()
def cli_settings(tmp_path, monkeypatch):
    """把 CLI 指向临时 workspace/db，避免碰真实数据。"""
    raw = yaml.safe_load((REPO / "config" / "settings.yaml").read_text(encoding="utf-8"))
    raw["workspace_dir"] = str(tmp_path / "ws")
    raw["db_path"] = str(tmp_path / "db" / "jobs.sqlite")
    raw["glossary_path"] = str(REPO / "config" / "global_glossary.yaml")
    raw["prompts_dir"] = str(REPO / "prompts")
    cfg_file = tmp_path / "settings.yaml"
    cfg_file.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    monkeypatch.setenv("PODCAST_DUB_SETTINGS", str(cfg_file))
    return raw


def _seed(raw: dict, episode_id: str, status: str = "pending", with_dir: bool = True) -> Path:
    """插入一行 episode（可带 workspace 目录与一个 stage_runs 行）。"""
    ws = Path(raw["workspace_dir"]) / episode_id
    (ws / "work").mkdir(parents=True, exist_ok=True)
    (ws / "work" / "audio_16k_mono.wav").write_bytes(b"RIFF0000")
    (ws / "dist").mkdir(exist_ok=True)
    (ws / "dist" / "episode_zh.mp3").write_bytes(b"ID3")

    db = Database(raw["db_path"])
    db.insert_episode(
        EpisodeMeta(
            episode_id=episode_id,
            source_uri=f"https://example.com/{episode_id}",
            source_type="local",
            title_en=episode_id,
            duration_sec=10.0,
        ),
        workspace_path=episode_id,
    )
    db.update_episode(episode_id, status=status)
    run_id = db.start_stage(episode_id, "s1_ingest")
    db.finish_stage(run_id, "completed", metrics={"elapsed_sec": 1.0})
    db.update_episode(episode_id, status=status)
    db.close()
    return ws


# --- dub list --status ---------------------------------------------------


def test_list_status_filters_rows(cli_settings):
    _seed(cli_settings, "20260101_done_aaaaaa", status="completed")
    _seed(cli_settings, "20260101_wait_bbbbbb", status="pending")

    out = RUNNER.invoke(app, ["list", "--status", "pending"], **WIDE)
    assert out.exit_code == 0, out.output
    assert "20260101_wait_bbbbbb" in out.output
    assert "20260101_done_aaaaaa" not in out.output


def test_list_status_rejects_unknown_value(cli_settings):
    out = RUNNER.invoke(app, ["list", "--status", "bogus"], **WIDE)
    assert out.exit_code == 2
    assert "bogus" in out.output


def test_list_without_status_shows_everything(cli_settings):
    _seed(cli_settings, "20260101_done_aaaaaa", status="completed")
    _seed(cli_settings, "20260101_wait_bbbbbb", status="pending")
    out = RUNNER.invoke(app, ["list"], **WIDE)
    assert out.exit_code == 0
    assert "20260101_done_aaaaaa" in out.output
    assert "20260101_wait_bbbbbb" in out.output


def test_list_json_honours_status_filter(cli_settings):
    import json

    _seed(cli_settings, "20260101_done_aaaaaa", status="completed")
    _seed(cli_settings, "20260101_fail_cccccc", status="failed")
    out = RUNNER.invoke(app, ["list", "--status", "failed", "--json"], **WIDE)
    assert out.exit_code == 0
    rows = json.loads(out.output)
    assert [r["episode_id"] for r in rows] == ["20260101_fail_cccccc"]


# --- dub rm --------------------------------------------------------------


def test_rm_deletes_row_and_workspace(cli_settings):
    ws = _seed(cli_settings, "20260101_done_aaaaaa", status="completed")

    out = RUNNER.invoke(app, ["rm", "20260101_done_aaaaaa", "--yes"])
    assert out.exit_code == 0, out.output
    assert not ws.exists()
    db = Database(cli_settings["db_path"])
    assert db.get_episode("20260101_done_aaaaaa") is None
    assert db.stage_runs("20260101_done_aaaaaa") == []
    db.close()


def test_rm_keep_files_keeps_workspace(cli_settings):
    ws = _seed(cli_settings, "20260101_done_aaaaaa", status="completed")
    out = RUNNER.invoke(app, ["rm", "20260101_done_aaaaaa", "--yes", "--keep-files"])
    assert out.exit_code == 0, out.output
    assert ws.exists()
    db = Database(cli_settings["db_path"])
    assert db.get_episode("20260101_done_aaaaaa") is None
    db.close()


def test_rm_unknown_episode_exits_1(cli_settings):
    out = RUNNER.invoke(app, ["rm", "nope", "--yes"])
    assert out.exit_code == 1
    assert "未知任务" in out.output


def test_rm_running_requires_force(cli_settings):
    _seed(cli_settings, "20260101_run_dddddd", status="running")
    blocked = RUNNER.invoke(app, ["rm", "20260101_run_dddddd", "--yes"])
    assert blocked.exit_code == 2
    assert "--force" in blocked.output

    db = Database(cli_settings["db_path"])
    assert db.get_episode("20260101_run_dddddd") is not None
    db.close()

    ok = RUNNER.invoke(app, ["rm", "20260101_run_dddddd", "--yes", "--force"])
    assert ok.exit_code == 0, ok.output


def test_rm_prompts_without_yes_and_aborts_on_no(cli_settings):
    ws = _seed(cli_settings, "20260101_done_aaaaaa", status="completed")
    out = RUNNER.invoke(app, ["rm", "20260101_done_aaaaaa"], input="n\n")
    assert out.exit_code == 1
    assert ws.exists()
    db = Database(cli_settings["db_path"])
    assert db.get_episode("20260101_done_aaaaaa") is not None
    db.close()


def test_rm_refuses_path_outside_workspace(cli_settings, tmp_path):
    """workspace_path 被篡改成 `../..` 时不得删除 workspace 之外的东西。"""
    outside = tmp_path / "precious"
    outside.mkdir()
    (outside / "keep.txt").write_text("x", encoding="utf-8")

    db = Database(cli_settings["db_path"])
    db.insert_episode(
        EpisodeMeta(
            episode_id="20260101_evil_eeeeee",
            source_uri="https://example.com/evil",
            source_type="local",
            title_en="evil",
        ),
        workspace_path="../precious",
    )
    db.close()

    out = RUNNER.invoke(app, ["rm", "20260101_evil_eeeeee", "--yes"])
    assert out.exit_code == 2
    assert "workspace" in out.output
    assert (outside / "keep.txt").exists()


# --- dub add --json ------------------------------------------------------


def _wav(tmp_path, name="sample.wav"):
    import numpy as np

    from podcast_dub.utils.media import write_wav

    audio = (0.05 * np.sin(np.arange(16000) * 0.05)).astype("float32")
    return write_wav(tmp_path / name, audio, 16000)


def test_add_returns_episode_id_as_json(cli_settings, tmp_path):
    import json

    wav = _wav(tmp_path)
    out = RUNNER.invoke(app, ["add", str(wav), "--json"], **WIDE)
    assert out.exit_code == 0, out.output
    rows = json.loads(out.output)
    assert len(rows) == 1
    episode_id = rows[0]["episode_id"]
    assert rows[0]["added"] is True
    assert rows[0]["status"] == "pending"

    # 拿到的 id 立刻能查进度：list 与 status 都认得它
    listed = json.loads(RUNNER.invoke(app, ["list", "--status", "pending", "--json"], **WIDE).output)
    assert [r["episode_id"] for r in listed] == [episode_id]
    assert RUNNER.invoke(app, ["status", episode_id], **WIDE).exit_code == 0


def test_add_json_reports_existing_id_on_duplicate(cli_settings, tmp_path):
    import json

    wav = _wav(tmp_path)
    first = json.loads(RUNNER.invoke(app, ["add", str(wav), "--json"], **WIDE).output)
    second = json.loads(RUNNER.invoke(app, ["add", str(wav), "--json"], **WIDE).output)
    assert second[0]["episode_id"] == first[0]["episode_id"]
    assert second[0]["added"] is False
    assert second[0]["reason"] == "duplicate"


# --- dub run --asr（v0.3.2 字幕通道逃生）--------------------------------


def test_run_asr_override_rejects_unknown_value(cli_settings):
    out = RUNNER.invoke(app, ["run", "--asr", "bogus"], **WIDE)
    assert out.exit_code == 2
    assert "--asr" in out.output


def test_run_asr_override_sets_source(cli_settings, monkeypatch):
    import podcast_dub.cli as cli

    captured: dict = {}

    def fake_pipeline_run_episode(cfg, db, episode_id, until=None, caffeinate=True):
        captured["source"] = cfg.asr.source
        return {}

    monkeypatch.setattr("podcast_dub.pipeline.run_episode", fake_pipeline_run_episode)
    _seed(cli_settings, "20260101_caps_aaaaaa", status="pending")
    out = RUNNER.invoke(app, ["run", "--id", "20260101_caps_aaaaaa", "--asr", "whisper"], **WIDE)
    assert out.exit_code == 0, out.output
    assert captured["source"] == "whisper"
    assert cli.ASR_SOURCES == ("auto", "captions", "whisper")


def test_retry_asr_override_sets_source(cli_settings, monkeypatch):
    captured: dict = {}

    def fake_pipeline_run_episode(cfg, db, episode_id, until=None, caffeinate=True):
        captured["source"] = cfg.asr.source
        return {}

    monkeypatch.setattr("podcast_dub.pipeline.run_episode", fake_pipeline_run_episode)
    _seed(cli_settings, "20260101_caps_bbbbbb", status="pending")
    out = RUNNER.invoke(
        app, ["retry", "20260101_caps_bbbbbb", "--from", "s2", "--asr", "captions"], **WIDE
    )
    assert out.exit_code == 0, out.output
    assert captured["source"] == "captions"


# --- dub clean-work ------------------------------------------------------


def test_clean_work_keeps_refs_and_probe(cli_settings):
    """clean-work 只删大体积中间 WAV，必须保留参考音与试听样音（否则 retry s5 / probe-tts 会崩）。"""
    eid = "20260101_clean_cccccc"
    ws = _seed(cli_settings, eid, status="completed")
    work = ws / "work"
    (work / "tts").mkdir()
    (work / "tts" / "1.wav").write_bytes(b"RIFF" + b"\0" * 64)
    (work / "speaker_refs").mkdir()
    (work / "speaker_refs" / "SPEAKER_00.wav").write_bytes(b"RIFFrefs")
    (work / "probe").mkdir()
    (work / "probe" / "SPEAKER_00_1.wav").write_bytes(b"RIFFprobe")
    (work / "tts_manifest.jsonl").write_text("{}", encoding="utf-8")

    out = RUNNER.invoke(app, ["clean-work", eid], **WIDE)
    assert out.exit_code == 0, out.output

    assert not (work / "tts" / "1.wav").exists()
    assert not (work / "audio_16k_mono.wav").exists()
    assert (work / "speaker_refs" / "SPEAKER_00.wav").exists()
    assert (work / "probe" / "SPEAKER_00_1.wav").exists()
    assert (work / "tts_manifest.jsonl").exists()


def test_clean_work_rejects_non_completed(cli_settings):
    eid = "20260101_clean_dddddd"
    _seed(cli_settings, eid, status="running")
    out = RUNNER.invoke(app, ["clean-work", eid], **WIDE)
    assert out.exit_code == 2


# --- dub probe-tts --modes ------------------------------------------------
def _write_meta(raw: dict, episode_id: str) -> Path:
    """probe-tts 需要 meta.json（load_meta）。"""
    import json

    from podcast_dub.models import EpisodeMeta

    ws = Path(raw["workspace_dir"]) / episode_id
    meta = EpisodeMeta(
        episode_id=episode_id,
        source_uri=f"https://example.com/{episode_id}",
        source_type="local",
        title_en=episode_id,
        duration_sec=10.0,
    )
    (ws / "meta.json").write_text(json.dumps(meta.model_dump(mode="json")), encoding="utf-8")
    return ws


def test_probe_tts_modes_passes_modes_through(cli_settings, monkeypatch):
    import podcast_dub.stages.s5_tts as s5

    _seed(cli_settings, "20260101_probe_aaaaaa", status="completed")
    _write_meta(cli_settings, "20260101_probe_aaaaaa")
    captured: dict = {}

    class FakeRun:
        def __init__(self, mode, files):
            self.mode = mode
            self.files = files
            self.elapsed_sec = 1.5
            self.load_sec = 0.5
            self.audio_sec = 2.0
            self.rtf_avg = 0.75

    def fake_probe_modes(ctx, modes, turns_per_speaker=3):
        captured["modes"] = list(modes)
        captured["turns"] = turns_per_speaker
        return [FakeRun(m, []) for m in modes]

    monkeypatch.setattr(s5, "probe_tts_modes", fake_probe_modes)
    out = RUNNER.invoke(
        app,
        ["probe-tts", "--id", "20260101_probe_aaaaaa", "--modes", "native,voxcpm2", "--turns-per-speaker", "2"],
        **WIDE,
    )
    assert out.exit_code == 0, out.output
    assert captured == {"modes": ["native", "voxcpm2"], "turns": 2}
    assert "native" in out.output and "voxcpm2" in out.output


def test_probe_tts_rejects_unknown_mode(cli_settings):
    _seed(cli_settings, "20260101_probe_bbbbbb", status="completed")
    _write_meta(cli_settings, "20260101_probe_bbbbbb")
    out = RUNNER.invoke(app, ["probe-tts", "--id", "20260101_probe_bbbbbb", "--modes", "bogus"], **WIDE)
    assert out.exit_code == 2
    assert "bogus" in out.output
