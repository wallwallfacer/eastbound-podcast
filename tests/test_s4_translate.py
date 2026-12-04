from __future__ import annotations

import json

import pytest

from podcast_dub.engines.llm_client import LLMError, strip_json_fence
from podcast_dub.models import RawSegment
from podcast_dub.stages.s4_translate import (
    MergedTurn,
    max_zh_chars_for,
    merge_segments,
    sample_turns,
    sanitize_chapters,
    translate_turn_with_budget,
)
from podcast_dub.utils.text_budget import count_zh_budget


class FakeLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls: list[str] = []

    def chat_json(self, system, user):
        self.calls.append(user)
        if not self.responses:
            raise AssertionError("unexpected extra call")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def turn(index=1, text="hello world this is english", duration=4.0) -> MergedTurn:
    return MergedTurn(index=index, speaker="SPEAKER_00", start=0.0, end=duration, text=text, segment_ids=[0])


def test_merge_segments_rules(cfg):
    cfg.segmenting.split_gap_sec = 0.8
    cfg.segmenting.max_turn_sec = 6.0
    cfg.segmenting.hard_max_turn_sec = 8.0
    segments = [
        RawSegment(id=0, start=0.0, end=2.0, speaker="A", text="one."),
        RawSegment(id=1, start=2.2, end=4.0, speaker="A", text="two."),
        RawSegment(id=2, start=5.5, end=6.5, speaker="A", text="three."),  # gap > 0.8 -> 切
        RawSegment(id=3, start=6.5, end=7.0, speaker="B", text="four"),  # 说话人切换 -> 切
    ]
    merged = merge_segments(segments, cfg)
    assert len(merged) == 3
    assert merged[0].text == "one. two."
    assert merged[1].segment_ids == [2]
    assert merged[2].speaker == "B"


def test_max_zh_chars(cfg):
    cfg.llm.zh_chars_per_sec = 4.4
    cfg.llm.min_zh_chars = 4
    assert max_zh_chars_for(10.0, cfg) == 44
    assert max_zh_chars_for(0.1, cfg) == 4  # 显式放宽下限时仍是 4

    # v0.4.0 默认：短句不再压到 4 字（否则译文会变成电报体）
    cfg.llm.zh_chars_per_sec = 5.5
    cfg.llm.min_zh_chars = 14
    assert max_zh_chars_for(1.28, cfg) == 14
    assert max_zh_chars_for(10.0, cfg) == 55


def test_sample_turns_limits(cfg):
    cfg.llm.pass1_sample_max_turns = 10
    cfg.llm.pass1_sample_max_chars = 12000
    turns = [turn(index=i, text="x" * 20, duration=2.0) for i in range(100)]
    samples = sample_turns(turns, cfg)
    assert len(samples) <= 10
    assert samples[0].index == 0
    assert [s.index for s in samples] == sorted(s.index for s in samples)

    cfg.llm.pass1_sample_max_chars = 60
    fewer = sample_turns(turns, cfg)
    assert len(" ".join(t.text for t in fewer)) <= 60 or len(fewer) <= 3


def test_sanitize_chapters_monotonic():
    raw = [
        {"start_sec": 0, "end_sec": 10, "title": "开场"},
        {"start_sec": 5, "end_sec": 20, "title": "重复起点"},
        {"start_sec": 30, "end_sec": 0, "title": "收尾"},
    ]
    chapters = sanitize_chapters(raw, duration=100.0)
    # 起点严格单调递增 -> 三条都保留，重叠的 end_sec 被裁剪到下一章起点
    assert [c.title for c in chapters] == ["开场", "重复起点", "收尾"]
    assert chapters[0].end_sec == 5
    assert chapters[-1].end_sec == 100.0

    # 非单调起点被丢弃
    bad = [
        {"start_sec": 10, "end_sec": 20, "title": "A"},
        {"start_sec": 5, "end_sec": 9, "title": "B"},
    ]
    assert [c.title for c in sanitize_chapters(bad, 100.0)] == ["A"]


def test_budget_closure_direct_pass(cfg):
    llm = FakeLLM([{"translations": [{"turn_id": 1, "text_zh": "短译文"}]}])
    text, flags = translate_turn_with_budget(llm, "sys", turn(), 20, "g", [], cfg)
    assert text == "短译文"
    assert flags == []


def test_budget_closure_retry_then_ok(cfg):
    over = "这是一段明显超过预算的很长很长的中文译文内容需要被压缩掉一些字数才行啊"
    ok = "压缩后的短译文"
    llm = FakeLLM(
        [
            {"translations": [{"turn_id": 1, "text_zh": over}]},
            {"translations": [{"turn_id": 1, "text_zh": ok}]},
        ]
    )
    text, flags = translate_turn_with_budget(llm, "sys", turn(), 12, "g", [], cfg)
    assert text == ok
    assert "budget_retried" in flags
    assert "trimmed" not in flags
    # 反馈里必须带差额文案
    assert "budget_feedback" in llm.calls[1]


def test_budget_closure_trim_fallback(cfg):
    cfg.llm.budget_mode = "strict"  # strict 保持 v0.3.x 的硬压榨行为
    over = "这是一段明显超过预算的很长很长的中文译文内容，需要被压缩掉一些字数才行啊，还得再删一些。"
    llm = FakeLLM(
        [
            {"translations": [{"turn_id": 1, "text_zh": over}]},
            {"translations": [{"turn_id": 1, "text_zh": over}]},
        ]
    )
    text, flags = translate_turn_with_budget(llm, "sys", turn(), 10, "g", [], cfg)
    assert "trimmed" in flags
    assert count_zh_budget(text, cfg.llm.chars_per_zh_han, cfg.llm.chars_per_zh_en_word) <= 10


def test_budget_closure_llm_missing(cfg):
    llm = FakeLLM([LLMError("boom")])
    text, flags = translate_turn_with_budget(llm, "sys", turn(), 20, "g", [], cfg)
    assert flags == ["llm_missing"]
    assert text


def test_strip_json_fence():
    assert strip_json_fence('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert strip_json_fence('prefix {"a": 1} suffix') == '{"a": 1}'


# ------------------- v0.4.0：软字数预算（消灭电报体） -------------------
def test_soft_budget_short_turn_keeps_natural_length(cfg):
    """1.28s 的短句预算不再从 4 字起，而是 min_zh_chars=14；14 字的自然译文直接放行。"""
    cfg.llm.budget_mode = "soft"
    cfg.llm.min_zh_chars = 14
    max_chars = max_zh_chars_for(1.28, cfg)
    assert max_chars == 14

    natural = "人类时代确实终结了。"  # 10 字，旧版会被压成 5 字电报体
    llm = FakeLLM([{"translations": [{"turn_id": 1, "text_zh": natural}]}])
    text, flags = translate_turn_with_budget(llm, "sys", turn(duration=1.28), max_chars, "g", [], cfg)
    assert text == natural
    assert flags == []
    assert len(llm.calls) == 1  # 不触发重写


def test_soft_budget_allows_slight_overflow(cfg):
    """超出预算 1.35 倍以内视为正常口译冗余：直接放行，不重写、不裁剪。"""
    cfg.llm.budget_mode = "soft"
    text_16 = "这是一个十六字的自然中文译文内容"
    max_chars = 14
    assert count_zh_budget(text_16) == 16
    assert max_chars < 16 <= max_chars * cfg.llm.budget_soft_factor
    llm = FakeLLM([{"translations": [{"turn_id": 1, "text_zh": text_16}]}])
    out, flags = translate_turn_with_budget(llm, "sys", turn(), max_chars, "g", [], cfg)
    assert out == text_16
    assert flags == []
    assert len(llm.calls) == 1


def test_soft_budget_trims_only_extreme_overflow(cfg):
    """超过 2.0 倍才算失控：先重写，仍失控才裁到 2.0 倍（而不是裁到原始预算）。"""
    cfg.llm.budget_mode = "soft"
    over = "这是一段明显超过预算的很长很长的中文译文内容需要被压缩掉一些字数才行啊"  # ~35 字
    llm = FakeLLM(
        [
            {"translations": [{"turn_id": 1, "text_zh": over}]},
            {"translations": [{"turn_id": 1, "text_zh": over}]},
        ]
    )
    max_chars = 10
    out, flags = translate_turn_with_budget(llm, "sys", turn(), max_chars, "g", [], cfg)
    assert "budget_retried" in flags
    assert "trimmed" in flags
    budget = count_zh_budget(out, cfg.llm.chars_per_zh_han, cfg.llm.chars_per_zh_en_word)
    hard = max_chars * cfg.llm.budget_hard_factor
    assert budget <= hard
    assert budget > max_chars * cfg.llm.budget_soft_factor  # 不是裁到原预算


def test_soft_budget_moderate_overflow_after_retry_is_kept(cfg):
    """重写后落在 soft 与 hard 之间：保留自然译文，不裁剪。"""
    cfg.llm.budget_mode = "soft"
    first = "这是一段明显超过预算的很长很长的中文译文内容需要被压缩掉一些字数才行啊"
    second = "这是一段稍微超预算但自然流畅的口语译文"  # 18 字，soft=16.2 hard=24
    llm = FakeLLM(
        [
            {"translations": [{"turn_id": 1, "text_zh": first}]},
            {"translations": [{"turn_id": 1, "text_zh": second}]},
        ]
    )
    out, flags = translate_turn_with_budget(llm, "sys", turn(), 12, "g", [], cfg)
    assert out == second
    assert "budget_retried" in flags
    assert "trimmed" not in flags


def test_translate_stage_uses_configured_spell_out(make_ctx, monkeypatch):
    """s4 必须读 tts.spell_out_acronyms，而不是硬编码 False。"""
    import podcast_dub.stages.s4_translate as s4
    from podcast_dub.models import DiarizedTranscript

    ctx = make_ctx(duration=20.0)
    transcript = DiarizedTranscript(
        speakers=["SPEAKER_00"],
        segments=[
            RawSegment(
                id=0,
                start=0.0,
                end=4.0,
                speaker="SPEAKER_00",
                text="We run the LLM in production.",
            )
        ],
    )
    (ctx.work / "diarized_en.json").write_text(transcript.model_dump_json(), encoding="utf-8")

    class FakeChat:
        def __init__(self, cfg):
            pass

        def chat_json(self, system, user):
            return {
                "title_zh": "标题",
                "translations": [{"turn_id": 0, "text_zh": "我们在生产环境里跑 LLM。"}],
            }

    monkeypatch.setattr(s4, "LLMClient", FakeChat)

    ctx.cfg.tts.spell_out_acronyms = True
    s4.TranslateStage().run(ctx)
    doc = json.loads((ctx.work / "translated_zh.json").read_text())
    assert "L L M" in doc["turns"][0]["tts_text"]

    (ctx.work / "translated_zh.json").unlink()
    ctx.cfg.tts.spell_out_acronyms = False
    s4.TranslateStage().run(ctx)
    doc = json.loads((ctx.work / "translated_zh.json").read_text())
    assert "LLM" in doc["turns"][0]["tts_text"]
    assert "L L M" not in doc["turns"][0]["tts_text"]
