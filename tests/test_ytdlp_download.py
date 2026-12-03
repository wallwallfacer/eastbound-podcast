"""v0.2.2 下载加固：argv 构造、硬校验、溯源 sidecar、失败提示。全离线。"""

from __future__ import annotations

import json
import subprocess

import pytest
import yaml

from podcast_dub.config import Settings
from podcast_dub.sources import ytdlp_source
from podcast_dub.sources.ytdlp_source import (
    build_args,
    validate_download,
    write_download_meta,
    ytdlp_version,
)
from podcast_dub.utils.media import ffmpeg


@pytest.fixture()
def cfg(tmp_path):
    raw = yaml.safe_load(open("config/settings.yaml"))
    raw["workspace_dir"] = str(tmp_path / "ws")
    # 测试素材只有几千字节，默认下限调到 1；专门的体积用例会自己调高
    raw["ingest"]["min_media_bytes"] = 1
    return Settings.model_validate(raw)


def _arg(args: list[str], flag: str) -> str:
    return args[args.index(flag) + 1]


# --------------------------------------------------------------------------
# build_args
# --------------------------------------------------------------------------
def test_build_args_defaults(cfg, tmp_path):
    args = build_args(cfg, "https://x.com/a/status/1", tmp_path)
    assert _arg(args, "-f") == cfg.ingest.ytdlp_format
    assert _arg(args, "-o") == str(tmp_path / "raw_media.%(ext)s")
    for flag in ("--no-playlist", "--write-thumbnail", "--write-info-json", "--ffmpeg-location"):
        assert flag in args
    assert args[-1] == "https://x.com/a/status/1"
    # 默认不覆盖 UA、不传 cookie、不改变代理行为
    assert "--user-agent" not in args
    assert "--cookies" not in args
    assert "--cookies-from-browser" not in args
    assert "--proxy" not in args
    assert "--download-sections" not in args


def test_build_args_user_agent_override(cfg, tmp_path):
    cfg.ingest.user_agent = "CustomAgent/1.0"
    assert _arg(build_args(cfg, "u", tmp_path), "--user-agent") == "CustomAgent/1.0"


def test_build_args_cookies(cfg, tmp_path):
    cfg.ingest.cookies_from_browser = "chrome"
    args = build_args(cfg, "u", tmp_path)
    assert _arg(args, "--cookies-from-browser") == "chrome"

    cfg.ingest.cookies_from_browser = None
    cfg.ingest.cookies_file = "/tmp/cookies.txt"
    args = build_args(cfg, "u", tmp_path)
    assert _arg(args, "--cookies") == "/tmp/cookies.txt"


def test_build_args_proxy_off(cfg, tmp_path):
    cfg.ingest.use_system_proxy = False
    args = build_args(cfg, "u", tmp_path)
    assert "--proxy" in args
    assert _arg(args, "--proxy") == ""


def test_build_args_section_from_config_and_param(cfg, tmp_path):
    cfg.ingest.section = "14-74"
    args = build_args(cfg, "u", tmp_path)
    assert _arg(args, "--download-sections") == "*14.0-74.0"
    assert "--force-keyframes-at-cuts" in args

    assert _arg(build_args(cfg, "u", tmp_path, section="0-30"), "--download-sections") == "*0.0-30.0"


def test_build_args_socket_timeout(cfg, tmp_path):
    cfg.ingest.socket_timeout_sec = 11
    assert _arg(build_args(cfg, "u", tmp_path), "--socket-timeout") == "11"


# --------------------------------------------------------------------------
# validate_download
# --------------------------------------------------------------------------
def _make_audio(path, seconds=3.0):
    ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            f"anullsrc=r=44100:cl=mono",
            "-t",
            str(seconds),
            "-c:a",
            "aac",
            "-b:a",
            "96k",
            str(path),
        ]
    )
    return path


def _make_video_only(path, seconds=3.0):
    ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            f"color=c=black:s=160x120:d={seconds}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ]
    )
    return path


def test_validate_rejects_html_saved_as_media(cfg, tmp_path):
    fake = tmp_path / "raw_media.mp4"
    fake.write_text("<html>403 Forbidden</html>" * 100, encoding="utf-8")
    with pytest.raises(RuntimeError, match="下载不完整"):
        validate_download(fake, cfg)


def test_validate_accepts_real_audio(cfg, tmp_path):
    media = _make_audio(tmp_path / "raw_media.m4a")
    info = validate_download(media, cfg)
    assert info["has_audio"] is True
    assert info["duration_sec"] > 0
    assert info["size_bytes"] == media.stat().st_size


def test_validate_rejects_missing_audio(cfg, tmp_path):
    media = _make_video_only(tmp_path / "raw_media.mp4")
    with pytest.raises(RuntimeError, match="缺少音轨"):
        validate_download(media, cfg)


def test_validate_section_duration_coverage(cfg, tmp_path):
    media = _make_audio(tmp_path / "raw_media.m4a", seconds=3.0)
    cfg.ingest.section = "0-60"
    with pytest.raises(RuntimeError, match="片段下载时长不足"):
        validate_download(media, cfg)
    cfg.ingest.section = None
    assert validate_download(media, cfg)["duration_sec"] > 0


def test_validate_full_download_min_size(cfg, tmp_path):
    media = _make_audio(tmp_path / "raw_media.m4a", seconds=3.0)
    cfg.ingest.min_media_bytes = 10**9
    with pytest.raises(RuntimeError, match="下载文件过小"):
        validate_download(media, cfg)
    cfg.ingest.min_media_bytes = 1
    assert validate_download(media, cfg)


# --------------------------------------------------------------------------
# download_meta.json
# --------------------------------------------------------------------------
def test_write_download_meta(cfg, tmp_path):
    record = {
        "adapter": "ytdlp",
        "source_uri": "https://x.com/a/status/1",
        "section": None,
        "format": cfg.ingest.ytdlp_format,
        "cookies_mode": "none",
        "ytdlp_version": "2026.11.23",
        "size_bytes": 123,
        "duration_sec": 1.5,
        "has_audio": True,
        "has_video": False,
        "elapsed_sec": 0.42,
    }
    path = write_download_meta(tmp_path, record)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["created_at"]
    for key in record:
        assert payload[key] == record[key]


# --------------------------------------------------------------------------
# 失败路径与提示文案
# --------------------------------------------------------------------------
def test_fetch_failure_includes_actionable_hints(cfg, tmp_path, monkeypatch):
    class FakeProc:
        returncode = 1
        stdout = ""
        stderr = "ERROR: [youtube] Sign in to confirm you're not a bot"

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: FakeProc())
    source = ytdlp_source.YtdlpSource(cfg)
    candidate = ytdlp_source.SourceCandidate(
        source_type="url", source_uri="https://youtube.com/watch?v=x", title_en="t"
    )
    with pytest.raises(RuntimeError) as exc:
        source.fetch(candidate, tmp_path)
    text = str(exc.value)
    assert "Sign in to confirm" in text
    assert "--cookies-from-browser" in text
    assert "use_system_proxy" in text
    assert "video-download" in text


def test_fetch_timeout_cleans_partials(cfg, tmp_path, monkeypatch):
    part = tmp_path / "raw_media.mp4.part"
    part.write_bytes(b"x")

    def boom(*_a, **_k):
        raise subprocess.TimeoutExpired(cmd="yt-dlp", timeout=1)

    monkeypatch.setattr(subprocess, "run", boom)
    source = ytdlp_source.YtdlpSource(cfg)
    candidate = ytdlp_source.SourceCandidate(
        source_type="url", source_uri="https://x.com/a/status/1", title_en="t"
    )
    with pytest.raises(RuntimeError, match="下载超时"):
        source.fetch(candidate, tmp_path)
    assert not part.exists()


def test_ytdlp_version_reads_stdout(monkeypatch):
    class FakeProc:
        returncode = 0
        stdout = "2026.11.23\n"

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: FakeProc())
    assert ytdlp_version() == "2026.11.23"


def test_apply_cookies_mode_overrides_config(cfg):
    from podcast_dub.sources.ytdlp_source import apply_cookies_mode, cookies_mode_label

    apply_cookies_mode(cfg, "browser:chrome")
    assert cookies_mode_label(cfg) == "browser:chrome"
    apply_cookies_mode(cfg, "file:/tmp/c.txt")
    assert cfg.ingest.cookies_from_browser is None
    assert cookies_mode_label(cfg) == "file:/tmp/c.txt"
    apply_cookies_mode(cfg, None)
    assert cookies_mode_label(cfg) == "file:/tmp/c.txt"
