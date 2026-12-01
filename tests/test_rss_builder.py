from __future__ import annotations

import json
from email.utils import parsedate_to_datetime

import pytest

from podcast_dub.models import EpisodeMeta, TranslatedDocument
from podcast_dub.publishers.s3_rss_publisher import S3RssPublisher, build_feed_xml


@pytest.fixture()
def publisher_cfg(cfg):
    cfg.publisher.enabled = True
    cfg.publisher.bucket_name = "bucket"
    cfg.publisher.public_base_url = "https://pod.example.com"
    cfg.publisher.podcast_cover_url = "https://pod.example.com/cover.jpg"
    cfg.publisher.podcast_title = "中文译制播客"
    cfg.publisher.podcast_author = "PodcastDub"
    cfg.publisher.podcast_email = "a@example.com"
    cfg.publisher.disclaimer_footer = "免责声明"
    return cfg


def test_feed_fields(publisher_cfg):
    items = [
        {
            "episode_id": "20261201_demo_abc123",
            "title_zh": "标题",
            "description": "简介",
            "link": "https://pod.example.com",
            "pub_date": "2026-12-01T10:00:00+00:00",
            "duration_sec": 3725,
            "enclosure_url": "https://pod.example.com/e.mp3",
            "size": 12345,
            "cover_url": "https://pod.example.com/c.jpg",
        }
    ]
    xml = build_feed_xml(items, publisher_cfg)
    for needle in (
        'xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd"',
        "<itunes:owner>",
        "<itunes:email>a@example.com</itunes:email>",
        '<itunes:image href="https://pod.example.com/c.jpg"/>',
        '<itunes:category text="Technology"/>',
        "<itunes:explicit>false</itunes:explicit>",
        '<guid isPermaLink="false">20261201_demo_abc123</guid>',
        "<itunes:duration>01:02:05</itunes:duration>",
        'length="12345"',
        'type="audio/mpeg"',
        'rel="self"',
    ):
        assert needle in xml, needle

    pub = xml.split("<pubDate>")[1].split("</pubDate>")[0]
    assert parsedate_to_datetime(pub).year == 2026
    # RFC 2822 必须带时区名/偏移
    assert ("+" in pub) or ("GMT" in pub)


class FakeS3:
    def __init__(self):
        self.uploads: list[tuple[str, str]] = []

    def upload_file(self, path, bucket, key, ExtraArgs=None):  # noqa: N803
        self.uploads.append((bucket, key))


def test_publisher_idempotent_skips(publisher_cfg, make_ctx):
    ctx = make_ctx()
    mp3 = ctx.dist / "episode_zh.mp3"
    mp3.write_bytes(b"fake-mp3-bytes")
    client = FakeS3()
    publisher = S3RssPublisher(publisher_cfg, client=client)
    doc = TranslatedDocument(title_zh="标题", summary_zh="摘要")
    meta = ctx.meta
    first = publisher.publish(ctx.episode_dir, meta, doc)
    assert "feed.xml" in first["uploaded"]
    assert any(k.endswith(".mp3") for k in first["uploaded"])
    assert first["feed_url"] == "https://pod.example.com/feed.xml"

    second = publisher.publish(ctx.episode_dir, meta, doc)
    assert second["uploaded"] == ["feed.xml"] or second["uploaded"] == []
    assert any(k.endswith(".mp3") for k in second["skipped"])

    state = json.loads((ctx.work / "s3_state.json").read_text())
    assert any(k.endswith(".mp3") for k in state)
