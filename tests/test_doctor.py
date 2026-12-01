from __future__ import annotations

import json

import pytest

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
    cfg.mastering.audio_only_video_fps = 0
    assert check_config(cfg).status == FAIL
    cfg.mastering.audio_only_video_fps = 5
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


def test_run_checks_shape(cfg):
    results = run_checks(cfg)
    assert len(results) == 9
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
