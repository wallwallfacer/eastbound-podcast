"""v0.3.0 中文独立时间轴（SPEC §5 Stage 6）：紧凑拼接、只保留原英文停顿。"""

from __future__ import annotations

import pytest

from podcast_dub.models import TranslatedTurn
from podcast_dub.stages.s6_mastering import compute_alignment_plan


def T(i, start, end, duration=None, speaker="SPEAKER_00"):
    dur = duration if duration is not None else end - start
    return TranslatedTurn(
        turn_id=i,
        speaker=speaker,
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
    # 同一说话人连续分块：用更短的 same_speaker_* 区间
    assert second.place_start == pytest.approx(5.0 + cfg.mastering.same_speaker_min_gap_sec)
    assert second.place_start < 10.0  # 关键：不再锚定英文起点


def test_original_pause_preserved(cfg):
    """原英文两句之间有 0.6s 停顿 -> 中文轴保留 0.6s。"""
    turns = [T(0, 0.0, 4.0), T(1, 4.6, 9.0)]
    plan = compute_alignment_plan(turns, {0: 3.0, 1: 3.0}, cfg)
    assert plan.items[1].place_start == pytest.approx(3.0 + 0.6)


def test_pause_capped(cfg):
    """原英文长空档 3.6s -> 同一说话人压到 same_speaker_max_gap_sec。"""
    turns = [T(0, 0.0, 4.0), T(1, 7.6, 12.0)]
    plan = compute_alignment_plan(turns, {0: 3.0, 1: 3.0}, cfg)
    assert plan.items[1].place_start == pytest.approx(3.0 + cfg.mastering.same_speaker_max_gap_sec)


def test_pause_floored(cfg):
    """英文两句紧贴（0 间隔）-> 至少留 same_speaker_min_gap_sec 的呼吸。"""
    turns = [T(0, 0.0, 4.0), T(1, 4.0, 8.0)]
    plan = compute_alignment_plan(turns, {0: 3.0, 1: 3.0}, cfg)
    assert plan.items[1].place_start == pytest.approx(3.0 + cfg.mastering.same_speaker_min_gap_sec)


def test_total_duration_and_length_ratio(cfg):
    turns = [T(0, 0.0, 10.0), T(1, 10.0, 20.0)]
    plan = compute_alignment_plan(turns, {0: 5.0, 1: 5.0}, cfg)
    expected = 5.0 + cfg.mastering.same_speaker_min_gap_sec + 5.0 + cfg.mastering.tail_pad_sec
    assert plan.total_duration == pytest.approx(expected, abs=1e-3)
    assert plan.english_span_sec == pytest.approx(20.0)
    assert plan.length_ratio == pytest.approx(expected / 20.0, abs=1e-3)
    assert plan.items[-1].place_end == pytest.approx(5.0 + cfg.mastering.same_speaker_min_gap_sec + 5.0)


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


# ------------------- v0.4.0：换人停顿 vs 同人衔接 -------------------
def test_speaker_change_uses_turn_gap_range(cfg):
    """换人时停顿更长（对话呼吸感），同人衔接更短。"""
    turns = [
        T(0, 0.0, 4.0, speaker="SPEAKER_00"),
        T(1, 4.05, 8.0, speaker="SPEAKER_01"),  # 换人 + 原间隔极小
        T(2, 8.1, 12.0, speaker="SPEAKER_01"),  # 同人
        T(3, 12.2, 16.0, speaker="SPEAKER_00"),  # 换人
    ]
    plan = compute_alignment_plan(turns, {0: 3.0, 1: 3.0, 2: 3.0, 3: 3.0}, cfg)
    gap_after_0 = plan.items[1].place_start - plan.items[0].place_end
    gap_after_1 = plan.items[2].place_start - plan.items[1].place_end
    gap_after_2 = plan.items[3].place_start - plan.items[2].place_end
    assert gap_after_0 == pytest.approx(cfg.mastering.min_turn_gap_sec)
    assert gap_after_1 == pytest.approx(cfg.mastering.same_speaker_min_gap_sec)
    assert gap_after_2 == pytest.approx(cfg.mastering.min_turn_gap_sec)
    assert cfg.mastering.min_turn_gap_sec > cfg.mastering.same_speaker_min_gap_sec


def test_speaker_change_gap_capped(cfg):
    turns = [
        T(0, 0.0, 4.0, speaker="SPEAKER_00"),
        T(1, 9.5, 12.0, speaker="SPEAKER_01"),
    ]
    plan = compute_alignment_plan(turns, {0: 3.0, 1: 3.0}, cfg)
    assert plan.items[1].place_start == pytest.approx(3.0 + cfg.mastering.max_turn_gap_sec)


# ------------------- v0.4.0：播客级母带工艺 -------------------
def _turn(i, speaker, start, end):
    return T(i, start, end, duration=None, speaker=speaker)


def _write_turn_wav(path, seconds, amp, sr=24000, pad=0.0):
    import numpy as np

    from podcast_dub.utils.media import write_wav

    n = int(seconds * sr)
    t = np.arange(n) / sr
    audio = (amp * np.sin(2 * np.pi * 220 * t)).astype("float32")
    if pad:
        audio = np.concatenate([np.zeros(int(pad * sr), dtype="float32"), audio, np.zeros(int(pad * sr), dtype="float32")])
    write_wav(path, audio, sr)
    return path


def make_doc(pairs):
    from podcast_dub.models import TranslatedDocument

    return TranslatedDocument(
        turns=[_turn(i, spk, i * 4.0, i * 4.0 + 3.0) for i, spk in enumerate(pairs)]
    )


def test_measure_voice_stats_trims_and_levels(make_ctx):
    from podcast_dub.stages.s6_mastering import measure_voice_stats

    ctx = make_ctx()
    (ctx.work / "tts").mkdir(parents=True, exist_ok=True)
    _write_turn_wav(ctx.work / "tts" / "0.wav", 1.0, 0.5, pad=0.4)  # 响
    _write_turn_wav(ctx.work / "tts" / "1.wav", 1.0, 0.05, pad=0.4)  # 轻 10 倍
    doc = make_doc(["SPEAKER_00", "SPEAKER_01"])

    durations, gains = measure_voice_stats(ctx, doc)

    assert durations[0] == pytest.approx(1.06, abs=0.08)  # 0.4s 尾静音被裁掉
    assert gains["SPEAKER_00"] < 0  # 响的往下压
    assert gains["SPEAKER_01"] > 0  # 轻的往上提
    for value in gains.values():
        assert abs(value) <= ctx.cfg.mastering.speaker_level_max_gain_db + 1e-6


def test_voice_track_levels_speakers_and_fades(make_ctx):
    from podcast_dub.stages.s6_mastering import _build_voice_track, compute_alignment_plan
    from podcast_dub.utils.media import active_rms_db, read_wav_mono

    ctx = make_ctx()
    (ctx.work / "tts").mkdir(parents=True, exist_ok=True)
    _write_turn_wav(ctx.work / "tts" / "0.wav", 1.0, 0.5, pad=0.3)
    _write_turn_wav(ctx.work / "tts" / "1.wav", 1.0, 0.158, pad=0.3)  # 相差 10dB
    doc = make_doc(["SPEAKER_00", "SPEAKER_01"])

    from podcast_dub.stages.s6_mastering import measure_voice_stats

    durations, gains = measure_voice_stats(ctx, doc)
    plan = compute_alignment_plan(doc.turns, durations, ctx.cfg)
    out = _build_voice_track(ctx, doc, durations, plan, gains)

    audio, sr = read_wav_mono(out)
    assert sr == 44100
    seg0 = audio[int(plan.items[0].place_start * sr) : int(plan.items[0].place_end * sr)]
    seg1 = audio[int(plan.items[1].place_start * sr) : int(plan.items[1].place_end * sr)]
    lvl0 = active_rms_db(seg0, sr)
    lvl1 = active_rms_db(seg1, sr)
    # 原始音量差 10dB，经均衡后应收敛到 1dB 内
    assert abs(lvl0 - lvl1) < 1.0
    # 每个段落首尾都已淡入淡出（无咔嗒声）
    start = int(plan.items[0].place_start * sr)
    assert abs(float(audio[start])) < 1e-3


def test_mix_background_skipped_when_bg_is_residue(make_ctx):
    from podcast_dub.stages.s6_mastering import _mix_background
    from podcast_dub.utils import media as media_mod

    ctx = make_ctx()
    voice = _write_turn_wav(ctx.work / "voice_track.wav", 1.0, 0.5, sr=44100)
    _write_turn_wav(ctx.work / "audio_bg.wav", 1.0, 0.0005, sr=44100)  # 极低能量串音残影

    def no_ffmpeg(*args, **kwargs):  # pragma: no cover - 不该被调用
        raise AssertionError("低能量背景不应该混音")

    original = media_mod.ffmpeg
    media_mod.ffmpeg = no_ffmpeg
    try:
        out = _mix_background(ctx, voice)
    finally:
        media_mod.ffmpeg = original
    assert out == voice


def test_mix_background_used_when_loud(make_ctx):
    from podcast_dub.stages.s6_mastering import _mix_background

    ctx = make_ctx()
    voice = _write_turn_wav(ctx.work / "voice_track.wav", 1.0, 0.3, sr=44100)
    _write_turn_wav(ctx.work / "audio_bg.wav", 1.0, 0.1, sr=44100)
    out = _mix_background(ctx, voice)
    assert out.name == "mix.wav"
    assert out.exists()
