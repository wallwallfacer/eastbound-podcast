"""v0.3.0 中文独立时间轴（SPEC §5 Stage 6）：紧凑拼接、只保留原英文停顿。"""

from __future__ import annotations

import pytest

from podcast_dub.models import TranslatedTurn
from podcast_dub.stages.s6_mastering import compute_alignment_plan


def T(i, start, end, duration=None):
    dur = duration if duration is not None else end - start
    return TranslatedTurn(
        turn_id=i,
        speaker="SPEAKER_00",
        start=start,
        end=end,
        target_duration=dur,
        max_zh_chars=max(4, int(dur * 4.4)),
        text_en="hello",
        text_zh="你好",
        tts_text="你好",
    )


def test_compact_no_padding(cfg):
    """英文句 10s，中文只有 5s：下一句紧接着来，不许补静音。"""
    turns = [T(0, 0.0, 10.0), T(1, 10.0, 20.0)]
    plan = compute_alignment_plan(turns, {0: 5.0, 1: 5.0}, cfg)
    first, second = plan.items
    assert first.place_start == 0.0
    assert first.place_end == pytest.approx(5.0)
    assert second.place_start == pytest.approx(5.0 + cfg.mastering.min_turn_gap_sec)
    assert second.place_start < 10.0  # 关键：不再锚定英文起点


def test_original_pause_preserved(cfg):
    """原英文两句之间有 0.6s 停顿 -> 中文轴保留 0.6s。"""
    turns = [T(0, 0.0, 4.0), T(1, 4.6, 9.0)]
    plan = compute_alignment_plan(turns, {0: 3.0, 1: 3.0}, cfg)
    assert plan.items[1].place_start == pytest.approx(3.0 + 0.6)


def test_pause_capped(cfg):
    """原英文长空档 3.6s -> 压到 max_turn_gap_sec。"""
    turns = [T(0, 0.0, 4.0), T(1, 7.6, 12.0)]
    plan = compute_alignment_plan(turns, {0: 3.0, 1: 3.0}, cfg)
    assert plan.items[1].place_start == pytest.approx(3.0 + cfg.mastering.max_turn_gap_sec)


def test_pause_floored(cfg):
    """英文两句紧贴（0 间隔）-> 至少留 min_turn_gap_sec 的呼吸。"""
    turns = [T(0, 0.0, 4.0), T(1, 4.0, 8.0)]
    plan = compute_alignment_plan(turns, {0: 3.0, 1: 3.0}, cfg)
    assert plan.items[1].place_start == pytest.approx(3.0 + cfg.mastering.min_turn_gap_sec)


def test_total_duration_and_length_ratio(cfg):
    turns = [T(0, 0.0, 10.0), T(1, 10.0, 20.0)]
    plan = compute_alignment_plan(turns, {0: 5.0, 1: 5.0}, cfg)
    expected = 5.0 + cfg.mastering.min_turn_gap_sec + 5.0 + cfg.mastering.tail_pad_sec
    assert plan.total_duration == pytest.approx(expected, abs=1e-3)
    assert plan.english_span_sec == pytest.approx(20.0)
    assert plan.length_ratio == pytest.approx(expected / 20.0, abs=1e-3)
    assert plan.items[-1].place_end == pytest.approx(5.0 + cfg.mastering.min_turn_gap_sec + 5.0)


def test_speech_density_is_high(cfg):
    """回归测试：中文远短于英文时，语音占比必须接近 1（旧实现只有 0.62）。"""
    turns = [T(i, i * 8.0, i * 8.0 + 8.0) for i in range(10)]
    durations = {t.turn_id: 8.0 for t in turns}
    plan = compute_alignment_plan(turns, durations, cfg)
    speech = sum(durations.values())
    assert speech / plan.total_duration > 0.95


def test_plan_empty():
    from podcast_dub.config import Settings

    assert compute_alignment_plan([], {}, Settings.model_construct()).items == []
