"""v0.3.0 时间轴派生工具：章节重映射 / transcript 时间戳 / 去掉 LLM 自造时间戳。"""

from __future__ import annotations

from podcast_dub.models import AlignmentItem, AlignmentPlan, Chapter, TranslatedTurn
from podcast_dub.utils.timeline import remap_chapters, remap_turn_starts, strip_llm_timestamps


def T(i, start, end):
    return TranslatedTurn(
        turn_id=i,
        speaker="SPEAKER_00",
        start=start,
        end=end,
        target_duration=end - start,
        max_zh_chars=20,
        text_en="hi",
        text_zh="你好",
        tts_text="你好",
    )


def build_plan(durations):
    items, cursor = [], 0.0
    for turn_id, dur in durations.items():
        items.append(AlignmentItem(turn_id=turn_id, place_start=cursor, place_end=cursor + dur))
        cursor += dur
    return AlignmentPlan(items=items, total_duration=cursor, english_span_sec=60.0, length_ratio=cursor / 60.0)


def test_remap_chapters_monotonic_and_mapped():
    turns = [T(1, 0.0, 20.0), T(2, 20.0, 40.0), T(3, 40.0, 60.0)]
    plan = build_plan({1: 10.0, 2: 12.0, 3: 8.0})  # 0-10, 10-22, 22-30
    chapters = [
        Chapter(start_sec=0.0, end_sec=20.0, title="A"),
        Chapter(start_sec=20.0, end_sec=40.0, title="B"),
        Chapter(start_sec=40.0, end_sec=60.0, title="C"),
    ]
    out = remap_chapters(chapters, turns, plan, plan.total_duration)
    assert [c.title for c in out] == ["A", "B", "C"]
    assert out[0].start_sec == 0.0
    assert out[1].start_sec == 10.0
    assert out[2].start_sec == 22.0
    assert out[-1].end_sec == plan.total_duration
    starts = [c.start_sec for c in out]
    assert starts == sorted(starts) and len(set(starts)) == 3
    # 每章不越过音频总长
    assert all(c.end_sec <= plan.total_duration + 1e-6 for c in out)


def test_remap_chapters_handles_out_of_range():
    turns = [T(1, 0.0, 20.0)]
    plan = build_plan({1: 10.0})
    chapters = [Chapter(start_sec=0.0, end_sec=5.0, title="A"), Chapter(start_sec=999.0, end_sec=1000.0, title="B")]
    out = remap_chapters(chapters, turns, plan, plan.total_duration)
    assert out[0].start_sec == 0.0
    assert out[1].start_sec >= out[0].start_sec
    assert out[-1].end_sec == plan.total_duration


def test_remap_chapters_empty_inputs():
    plan = build_plan({1: 10.0})
    assert remap_chapters([], [T(1, 0.0, 20.0)], plan, plan.total_duration) == []
    assert remap_chapters([Chapter(start_sec=0, end_sec=1, title="A")], [], plan, 10.0) == []


def test_remap_turn_starts():
    plan = build_plan({7: 3.0, 8: 4.0})
    assert remap_turn_starts(plan) == {7: 0.0, 8: 3.0}


def test_strip_llm_timestamps_section_and_lines():
    md = "\n".join(
        [
            "本期介绍。",
            "",
            "**章节时间戳**",
            "",
            "00:00:00 AI研究文化",
            "00:02:00 人类时代终结",
            "",
            "**核心观点**",
            "- 00:05:50 带前缀的时间戳行应删除",
            "- 正常的一条观点",
        ]
    )
    out = strip_llm_timestamps(md)
    assert "00:00:00" not in out
    assert "00:02:00" not in out
    assert "章节时间戳" not in out
    assert "本期介绍。" in out
    assert "正常的一条观点" in out


def test_strip_llm_timestamps_keeps_plain_text():
    md = "第一段。\n\n第二段。"
    assert strip_llm_timestamps(md) == md
