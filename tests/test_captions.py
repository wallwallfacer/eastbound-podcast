"""v0.3.2 源码字幕通道：解析、去重、时间轴归一、门槛与再切分。全离线。"""

from __future__ import annotations

import json

from podcast_dub.utils.captions import (
    Word,
    caption_lang,
    caption_stats,
    captions_usable,
    find_caption_file,
    load_words,
    resplit_on_punctuation,
    words_to_segments,
)


def _json3(events: list[dict]) -> str:
    return json.dumps({"events": events})


def _event(start_ms: int, duration_ms: int, segs: list[tuple[str, int]]) -> dict:
    return {
        "tStartMs": start_ms,
        "dDurationMs": duration_ms,
        "segs": [{"utf8": text, "tOffsetMs": offset} for text, offset in segs],
    }


# --------------------------------------------------------------------------
# 解析与去重
# --------------------------------------------------------------------------
def test_json3_rolling_events_dedupe(tmp_path):
    path = tmp_path / "raw_media.en.json3"
    path.write_text(
        _json3(
            [
                _event(14000, 2500, [("so ", 0), ("the ", 300), ("thing ", 600), ("is", 900)]),
                # 下一 event 重复上一整句（绝对时间一致）再加新词
                _event(14000, 5000, [("so ", 0), ("the ", 300), ("thing ", 600), ("is ", 900), ("pricing ", 2000), ("never", 2400)]),
            ]
        ),
        encoding="utf-8",
    )
    words = load_words(path)
    assert [w.text.strip() for w in words] == ["so", "the", "thing", "is", "pricing", "never"]
    starts = [w.start for w in words]
    assert starts == sorted(starts)


def test_vtt_prefix_overlap_only_keeps_delta(tmp_path):
    path = tmp_path / "raw_media.en.vtt"
    path.write_text(
        "WEBVTT\n\n"
        "00:00:00.000 --> 00:00:02.000\nhello\n\n"
        "00:00:02.000 --> 00:00:04.000\nhello world\n",
        encoding="utf-8",
    )
    words = load_words(path)
    assert [w.text for w in words] == ["hello", "world"]


def test_vtt_inline_word_timings(tmp_path):
    path = tmp_path / "raw_media.en.vtt"
    path.write_text(
        "WEBVTT\n\n"
        "00:00:10.000 --> 00:00:13.000\n"
        "so the thing<00:00:10.000><c> so</c><00:00:11.000><c> the</c><00:00:12.000><c> thing</c>\n",
        encoding="utf-8",
    )
    words = load_words(path)
    assert [w.text for w in words] == ["so", "the", "thing"]
    assert [round(w.start, 2) for w in words] == [10.0, 11.0, 12.0]


def test_srt_without_markers_distributes_proportionally(tmp_path):
    path = tmp_path / "raw_media.en.srt"
    path.write_text(
        "1\n00:00:00,000 --> 00:00:04,000\none two three four\n",
        encoding="utf-8",
    )
    words = load_words(path)
    assert len(words) == 4
    assert round(words[0].start, 2) == 0.0
    assert round(words[-1].end, 2) == 4.0


def test_find_caption_file_prefers_json3_and_english(tmp_path):
    caption_dir = tmp_path / "captions"
    caption_dir.mkdir()
    (caption_dir / "raw_media.de.vtt").write_text("WEBVTT\n", encoding="utf-8")
    (caption_dir / "raw_media.en.srt").write_text("", encoding="utf-8")
    (caption_dir / "raw_media.en.vtt").write_text("WEBVTT\n", encoding="utf-8")
    assert find_caption_file(tmp_path).name == "raw_media.en.vtt"
    (caption_dir / "raw_media.en.json3").write_text('{"events": []}', encoding="utf-8")
    assert find_caption_file(tmp_path).name == "raw_media.en.json3"
    assert caption_lang(caption_dir / "raw_media.en.json3") == "en"
    assert find_caption_file(tmp_path / "empty") is None


# --------------------------------------------------------------------------
# 时间轴归一
# --------------------------------------------------------------------------
def _words(spec: list[tuple[float, float, str]]) -> list[Word]:
    return [Word(start, end, text) for start, end, text in spec]


def test_words_to_segments_applies_section_offset(cfg):
    words = _words(
        [
            (13.9, 14.0, "before"),  # 早于片段起点 -> 丢弃
            (14.2, 14.5, "so"),
            (14.5, 14.9, "then"),
            (75.0, 75.4, "beyond"),  # 超出媒体时长 -> 丢弃
        ]
    )
    segments = words_to_segments(words, cfg, offset_sec=14.0, media_duration=60.0)
    assert [s["text"] for s in segments] == ["so then"]
    assert round(segments[0]["start"], 2) == 0.2


def test_words_to_segments_splits_on_length(cfg):
    words = _words([(i * 0.5, i * 0.5 + 0.5, f"w{i}") for i in range(60)])
    segments = words_to_segments(words, cfg, media_duration=30.0)
    assert len(segments) >= 2
    assert all(s["end"] - s["start"] <= cfg.segmenting.hard_max_turn_sec + 1e-6 for s in segments)


def test_words_to_segments_splits_after_sentence(cfg):
    words = _words(
        [
            (0.0, 0.6, "Hello."),
            (0.6, 1.2, "there."),
            (1.4, 1.9, "Next"),
            (1.9, 2.4, "part."),
        ]
    )
    segments = words_to_segments(words, cfg, media_duration=3.0)
    assert [s["text"] for s in segments] == ["Hello. there.", "Next part."]


def test_resplit_on_punctuation_keeps_total_span():
    segments = [
        {"start": 0.0, "end": 20.0, "text": "First sentence goes here. Second one follows. Third closes it."}
    ]
    out = resplit_on_punctuation(segments, max_sec=10.0)
    assert len(out) == 3
    assert round(out[0]["start"], 3) == 0.0
    assert round(out[-1]["end"], 3) == 20.0
    assert out[0]["text"] == "First sentence goes here."


def test_resplit_keeps_short_segments():
    segments = [{"start": 0.0, "end": 3.0, "text": "Short one."}]
    assert resplit_on_punctuation(segments, max_sec=10.0) == segments


# --------------------------------------------------------------------------
# 统计与门槛
# --------------------------------------------------------------------------
def test_gate_rejects_low_coverage(cfg):
    segments = [{"start": 0.0, "end": 1.0, "text": "hi there friend"}]
    stats = caption_stats(segments, 100.0)
    ok, reasons = captions_usable(stats, cfg)
    assert not ok
    assert any("覆盖率" in reason for reason in reasons)


def test_gate_rejects_non_english(cfg):
    segments = [{"start": 0.0, "end": 50.0, "text": "这是一段中文字幕，根本没有英文内容"}]
    stats = caption_stats(segments, 55.0)
    ok, reasons = captions_usable(stats, cfg)
    assert not ok
    assert any("拉丁字母" in reason for reason in reasons)


def test_gate_accepts_unpunctuated_but_dense_captions(cfg):
    text = " ".join(["pricing"] * 100)
    segments = [{"start": 0.0, "end": 60.0, "text": text}]
    stats = caption_stats(segments, 65.0)
    assert stats["punct_ratio"] == 0.0
    ok, reasons = captions_usable(stats, cfg)
    assert ok, reasons


def test_caption_stats_shape(cfg):
    words = _words([(i * 0.4, i * 0.4 + 0.4, "word.") for i in range(50)])
    segments = words_to_segments(words, cfg, media_duration=25.0)
    stats = caption_stats(segments, 25.0)
    assert stats["words"] == 50
    assert stats["segments"] == len(segments)
    assert stats["coverage_ratio"] > 0.5
    assert stats["latin_ratio"] == 1.0
    assert stats["punct_ratio"] > 0
