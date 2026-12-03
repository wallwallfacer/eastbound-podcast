from __future__ import annotations

import json

import pytest
import yaml

from podcast_dub.config import Settings
from podcast_dub.sources.podcast_rss_source import PodcastRssSource
from podcast_dub.sources.ytdlp_source import YtdlpSource, build_args, parse_section

RSS = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd">
<channel>
  <title>Deep Tech Show</title>
  <image><url>https://cdn.example.com/chan.jpg</url></image>
  <item>
    <title>Ep 12: Will DePue on OpenAI</title>
    <guid>ep-12</guid>
    <pubDate>Tue, 01 Dec 2026 10:00:00 +0000</pubDate>
    <description>&lt;p&gt;A deep interview&lt;/p&gt;</description>
    <enclosure url="https://cdn.example.com/ep12.mp3" type="audio/mpeg" length="1234"/>
  </item>
  <item>
    <title>Ep 11: Scaling laws</title>
    <guid>ep-11</guid>
    <pubDate>Mon, 24 Nov 2026 10:00:00 +0000</pubDate>
    <enclosure url="https://cdn.example.com/ep11.m4a" type="audio/mp4" length="999"/>
  </item>
</channel>
</rss>
"""


@pytest.fixture()
def cfg(tmp_path):
    raw = yaml.safe_load(open("config/settings.yaml"))
    raw["workspace_dir"] = str(tmp_path / "ws")
    return Settings.model_validate(raw)


def test_rss_discover_latest_and_guid(cfg, tmp_path):
    feed = tmp_path / "feed.xml"
    feed.write_text(RSS, encoding="utf-8")
    source = PodcastRssSource(cfg)
    candidates = source.discover(str(feed), latest=1)
    assert len(candidates) == 1
    assert candidates[0].source_uri == "https://cdn.example.com/ep12.mp3"
    assert candidates[0].rss_item_guid == "ep-12"
    assert candidates[0].channel_name == "Deep Tech Show"
    assert candidates[0].cover_url.startswith("https://cdn.example.com")


def test_rss_discover_match_filter(cfg, tmp_path):
    feed = tmp_path / "feed.xml"
    feed.write_text(RSS, encoding="utf-8")
    source = PodcastRssSource(cfg)
    candidates = source.discover(str(feed), latest=5, match="scaling")
    assert len(candidates) == 1
    assert "scaling" in candidates[0].title_en.lower()


def test_rss_can_handle_xml(cfg, tmp_path):
    feed = tmp_path / "feed.xml"
    feed.write_text(RSS, encoding="utf-8")
    assert PodcastRssSource(cfg).can_handle(str(feed)) is True
    assert PodcastRssSource(cfg).can_handle("https://example.com") is False


def test_ytdlp_format_switch(cfg, tmp_path):
    source = YtdlpSource(cfg)
    assert source.can_handle("https://x.com/a/status/1") is True
    assert source.can_handle("/local/file.mp4") is False
    args = build_args(cfg, "https://x.com/a/status/1", tmp_path)
    # v0.3.0：恒取音轨，不再下载视频流
    assert "-f" in args
    assert args[args.index("-f") + 1] == cfg.ingest.ytdlp_format
    assert "bestaudio" in cfg.ingest.ytdlp_format
    assert "--download-sections" not in args


def test_ytdlp_section(cfg, tmp_path):
    cfg.ingest.section = "14-74"
    args = build_args(cfg, "https://x.com/a/status/1", tmp_path)
    assert args[args.index("--download-sections") + 1] == "*14.0-74.0"
    assert "--force-keyframes-at-cuts" in args
    assert parse_section(None) is None
    assert parse_section("00:00:14-00:01:14") == (14.0, 74.0)
    with pytest.raises(ValueError):
        parse_section("20-10")


def test_probe_media_streams_detects_id3_cover(monkeypatch, tmp_path):
    from podcast_dub.utils import media

    fake = {
        "format": {"duration": "3.0"},
        "streams": [
            {
                "codec_type": "video",
                "codec_name": "mjpeg",
                "avg_frame_rate": "0/0",
                "disposition": {"attached_pic": 1},
            },
            {"codec_type": "audio", "codec_name": "mp3"},
        ],
    }
    monkeypatch.setattr(media, "probe", lambda _p: fake)
    info = media.probe_media_streams(tmp_path / "a.mp3")
    assert info["has_video"] is False
    assert info["has_audio"] is True

    fake_video = {
        "format": {"duration": "5.0"},
        "streams": [{"codec_type": "video", "codec_name": "h264", "avg_frame_rate": "30/1", "width": 1280, "height": 720}],
    }
    monkeypatch.setattr(media, "probe", lambda _p: fake_video)
    info = media.probe_media_streams(tmp_path / "a.mp4")
    assert info["has_video"] is True
    assert info["width"] == 1280
