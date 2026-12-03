from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from podcast_dub.config import Settings, load_settings
from podcast_dub.doctor import (
    FAIL,
    PASS,
    SKIP,
    WARN,
    check_config,
    check_disk,
    check_env,
    check_platform,
    check_publisher,
    check_ytdlp,
    run_checks,
)


@pytest.fixture()
def cfg(tmp_path):
    import yaml

    raw = yaml.safe_load(open("config/settings.yaml"))
    raw["workspace_dir"] = str(tmp_path / "ws")
    settings = Settings.model_validate(raw)
    return settings


def test_platform_ok():
    result = check_platform()
    assert result.status in {PASS, WARN}


def test_env_missing_triggers_warn_or_fail(cfg, monkeypatch):
    for name in ("LLM_API_KEY", "HF_TOKEN", "OPENAI_API_KEY", "GRABGPT_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    cfg.llm.api_key = ""
    result = check_env(cfg)
    assert result.status == FAIL  # 缺 LLM key 一定失败
    monkeypatch.setenv("LLM_API_KEY", "x")
    cfg.llm.api_key = "x"
    result = check_env(cfg)
    assert result.status == WARN  # 仅缺 HF_TOKEN 时是 WARN（可回退声纹路径）


def test_config_validation(cfg):
    cfg.mastering.min_turn_gap_sec = -1.0
    assert check_config(cfg).status == FAIL
    cfg.mastering.min_turn_gap_sec = 0.2
    assert check_config(cfg).status == PASS
    cfg.diarization.num_speakers = 5
    assert check_config(cfg).status == FAIL


def test_publisher_skip_and_fail(cfg, monkeypatch):
    cfg.publisher.enabled = False
    assert check_publisher(cfg).status == SKIP
    cfg.publisher.enabled = True
    cfg.publisher.public_base_url = ""
    monkeypatch.delenv("S3_ACCESS_KEY_ID", raising=False)
    monkeypatch.delenv("S3_SECRET_ACCESS_KEY", raising=False)
    assert check_publisher(cfg).status == FAIL


def test_disk_check(cfg):
    cfg.doctor.min_free_disk_gb = 0
    assert check_disk(cfg).status == PASS
    cfg.doctor.min_free_disk_gb = 10**6
    assert check_disk(cfg).status == WARN


def test_ytdlp_module_available():
    assert check_ytdlp().status == PASS


def test_download_auth_three_states(cfg, tmp_path):
    from podcast_dub.doctor import check_download_auth

    cfg.ingest.cookies_from_browser = None
    cfg.ingest.cookies_file = None
    assert check_download_auth(cfg).status == WARN

    cfg.ingest.cookies_from_browser = "chrome"
    assert check_download_auth(cfg).status == PASS
    assert "browser:chrome" in check_download_auth(cfg).detail

    cfg.ingest.cookies_from_browser = None
    cfg.ingest.cookies_file = str(tmp_path / "missing.txt")
    assert check_download_auth(cfg).status == FAIL

    real = tmp_path / "cookies.txt"
    real.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")
    cfg.ingest.cookies_file = str(real)
    assert check_download_auth(cfg).status == PASS


def test_run_checks_shape(cfg):
    results = run_checks(cfg)
    assert len(results) == 10
    assert all(r.status in {PASS, WARN, FAIL, SKIP} for r in results)


def test_ffmpeg_check_reports_missing_filters(cfg, monkeypatch):
    from podcast_dub import doctor

    monkeypatch.setattr(doctor, "resolve_ffmpeg", lambda _x: "/bin/echo")
    monkeypatch.setattr(doctor, "_encoder_names", lambda _b: {"h264_videotoolbox"})
    monkeypatch.setattr(doctor, "_filter_names", lambda _b: {"loudnorm"})
    result = doctor.check_ffmpeg(cfg)
    assert result.status == FAIL
    assert "ass" in result.detail


def test_settings_forbid_unknown_keys(tmp_path):
    import yaml

    raw = yaml.safe_load(open("config/settings.yaml"))
    raw["llm"]["typo_key"] = 1
    with pytest.raises(Exception):
        Settings.model_validate(raw)


def test_load_settings_env_override(tmp_path, monkeypatch):
    import yaml

    path = tmp_path / "settings.yaml"
    raw = yaml.safe_load(open("config/settings.yaml"))
    raw["workspace_dir"] = str(tmp_path / "ws")
    path.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:1/v1")
    monkeypatch.setenv("LLM_API_KEY", "secret")
    cfg = load_settings(path)
    assert cfg.llm.base_url == "http://localhost:1/v1"
    assert cfg.llm.api_key == "secret"
    assert json.loads(cfg.model_dump_json(exclude={"llm": {"api_key"}}))["llm"].get("api_key") is None


def test_load_settings_anchors_relative_paths_to_project_root(tmp_path, monkeypatch):
    """相对路径锚定项目根：换个 cwd 跑 `dub` 不会另起一套 workspace/db。"""
    import os

    root = tmp_path / "proj"
    (root / "config").mkdir(parents=True)
    raw = yaml.safe_load(Path("config/settings.yaml").read_text(encoding="utf-8"))
    raw["workspace_dir"] = "./workspace"
    raw["db_path"] = "./db/jobs.sqlite"
    raw["glossary_path"] = "./config/global_glossary.yaml"
    raw["prompts_dir"] = "./prompts"
    cfg_file = root / "config" / "settings.yaml"
    cfg_file.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    monkeypatch.setenv("PODCAST_DUB_SETTINGS", str(cfg_file))
    cfg = load_settings()

    assert Path(cfg.db_path) == root / "db" / "jobs.sqlite"
    assert cfg.workspace == (root / "workspace").resolve()
    assert cfg.prompts == (root / "prompts").resolve()
    assert Path(cfg.glossary_path) == root / "config" / "global_glossary.yaml"


def test_settings_falls_back_to_source_tree_outside_project(monkeypatch, tmp_path):
    """不在项目根时，回退到源码树里的 config/settings.yaml（供 ~/.local/bin/dub 全局使用）。"""
    elsewhere = tmp_path / "nowhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    monkeypatch.delenv("PODCAST_DUB_SETTINGS", raising=False)
    cfg = load_settings()
    repo_root = Path(__file__).resolve().parents[1]
    assert Path(cfg.db_path) == repo_root / "db" / "jobs.sqlite"
