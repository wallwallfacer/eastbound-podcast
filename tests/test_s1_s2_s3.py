from __future__ import annotations

import json
import subprocess

import numpy as np
import pytest

from podcast_dub.models import Chapter, EpisodeMeta, RawSegment, SpeakerRef, SpeakerRefs
from podcast_dub.stages.base import StageContext, load_meta
from podcast_dub.stages.s1_ingest import IngestStage
from podcast_dub.stages.s3_ref_mining import RefMiningStage, select_reference
from podcast_dub.stages.s2_asr_diarize import (
    AsrDiarizeStage,
    Turn,
    assign_speakers_to_segments,
    build_initial_prompt,
    chunk_bounds,
    cluster_global_labels,
)


# --------------------------- Stage 1 ---------------------------
def synth_media(path, duration=3, video=True):
    args = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    if video:
        args += ["-f", "lavfi", "-i", f"testsrc=size=320x240:rate=15:duration={duration}"]
    args += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={duration}"]
    if video:
        args += ["-c:v", "libx264", "-pix_fmt", "yuv420p"]
    args += ["-c:a", "aac", "-shortest", str(path)]
    subprocess.run(args, check=True)
    return path


@pytest.mark.parametrize("video", [True, False])
def test_stage1_local_ingest_and_skip(make_ctx, tmp_path, video):
    media = synth_media(tmp_path / ("clip.mp4" if video else "clip.m4a"), 3, video)
    ctx = make_ctx(duration=3.0)
    ctx.meta.source_uri = str(media)
    ctx.meta.source_type = "local"
    ctx.meta.has_video = video

    stage = IngestStage()
    metrics = stage.run(ctx)
    assert metrics["elapsed_sec"] >= 0
    meta = load_meta(ctx.episode_dir)
    assert meta.episode_id == ctx.meta.episode_id
    assert (ctx.work / "audio_16k_mono.wav").exists()
    assert (ctx.work / "audio_44k_stereo.wav").exists()
    assert meta.has_video is video
    assert stage.is_complete(ctx) is True

    # 二次运行：跳过（不重复下载/抽取）
    mtime = (ctx.work / "audio_16k_mono.wav").stat().st_mtime_ns
    import time

    time.sleep(0.01)
    assert stage.is_complete(ctx)
    assert (ctx.work / "audio_16k_mono.wav").stat().st_mtime_ns == mtime


# --------------------------- Stage 2 纯函数 ---------------------------
def test_assign_speakers_max_intersection():
    segments = [
        {"start": 0.0, "end": 2.0, "text": "a"},
        {"start": 2.0, "end": 4.0, "text": "b"},
        {"start": 4.0, "end": 6.0, "text": "c"},
    ]
    turns = [
        Turn(0.0, 3.0, "S0"),
        Turn(3.0, 4.5, "S1"),
    ]
    out = assign_speakers_to_segments(segments, turns, 0.3)
    assert [s.speaker for s in out] == ["S0", "S0", "S1"]


def test_assign_speakers_inherits_previous_when_no_overlap():
    segments = [
        {"start": 0.0, "end": 1.0, "text": "a"},
        {"start": 10.0, "end": 11.0, "text": "b"},
    ]
    turns = [Turn(0.0, 1.0, "S0"), Turn(12.0, 13.0, "S1")]
    out = assign_speakers_to_segments(segments, turns, 0.3)
    assert out[0].speaker == "S0"
    assert out[1].speaker == "S0"  # 无交集 -> 继承前句


def test_assign_speakers_first_segment_inherits_successor():
    segments = [{"start": 0.0, "end": 0.5, "text": "a"}]
    turns = [Turn(1.0, 2.0, "S1")]
    out = assign_speakers_to_segments(segments, turns, 0.3)
    assert out[0].speaker == "S1"


def test_assign_speakers_drops_short_turns():
    segments = [{"start": 0.0, "end": 2.0, "text": "a"}]
    turns = [Turn(0.0, 0.2, "S0"), Turn(0.5, 2.0, "S1")]
    out = assign_speakers_to_segments(segments, turns, 0.3)
    assert out[0].speaker == "S1"


def test_chunk_bounds():
    assert chunk_bounds(100, 0, 30) == [(0.0, 100.0)]
    assert chunk_bounds(30, 600, 30) == [(0.0, 30.0)]
    bounds = chunk_bounds(100, 60, 10)
    assert bounds[0] == (0.0, 60.0)
    assert bounds[1][0] == 50.0
    assert bounds[-1][1] == 100.0


def test_cluster_segment_labels_refines_outliers():
    from podcast_dub.stages.s2_asr_diarize import cluster_segment_labels

    a = np.array([1.0, 0.0, 0.0])
    b = np.array([0.0, 1.0, 0.0])
    embeddings = [a, b] * 6 + [a * 0.99]  # 13 条，含 1 条近 A 的样本
    labels = cluster_segment_labels(embeddings, 2)
    assert len(labels) == 13
    assert set(labels) == {"SPEAKER_00", "SPEAKER_01"}
    assert labels[0] == "SPEAKER_00"
    assert labels[1] == "SPEAKER_01"
    assert labels[12] == labels[0]
    assert cluster_segment_labels([a, a], 2) == ["SPEAKER_00", "SPEAKER_00"]


def test_cluster_global_labels_alignment():
    emb = {
        (0, "LOCAL_00"): np.array([1.0, 0.0, 0.0]),
        (0, "LOCAL_01"): np.array([0.0, 1.0, 0.0]),
        (1, "LOCAL_00"): np.array([0.0, 1.0, 0.0]),
        (1, "LOCAL_01"): np.array([1.0, 0.0, 0.0]),
    }
    first = {(0, "LOCAL_00"): 0.0, (0, "LOCAL_01"): 5.0, (1, "LOCAL_00"): 60.0, (1, "LOCAL_01"): 65.0}
    mapping = cluster_global_labels(emb, first, 2)
    # 同一说话人在不同块内被归到同一全局标签
    assert mapping[(0, "LOCAL_00")] == mapping[(1, "LOCAL_01")]
    assert mapping[(0, "LOCAL_01")] == mapping[(1, "LOCAL_00")]
    assert mapping[(0, "LOCAL_00")] == "SPEAKER_00"


def test_build_initial_prompt(cfg, glossary):
    prompt = build_initial_prompt(cfg, glossary)
    assert prompt and "LLM" in prompt
    cfg.asr.initial_prompt_mode = "off"
    assert build_initial_prompt(cfg, glossary) is None


def test_diarize_chunk_cache_resume(make_ctx, monkeypatch, tone_wav):
    """块缓存续跑：删掉一个块的缓存后只重算该块。"""
    ctx = make_ctx(duration=12.0)
    src = tone_wav(12.0, 16000)
    import shutil

    shutil.copyfile(src, ctx.work / "audio_16k_mono.wav")
    ctx.cfg.separation.enabled = False
    ctx.cfg.diarization.chunk_sec = 4
    ctx.cfg.diarization.chunk_overlap_sec = 1
    ctx.cfg.diarization.global_cluster_min_chunks = 2

    segments = [{"start": float(i), "end": float(i) + 1.0, "text": f"seg {i}"} for i in range(11)]
    ctx.extras["segments"] = segments

    calls: list[int] = []

    class FakeEmbedder:
        def __init__(self, cfg):
            pass

        def embed(self, audio, sr):
            calls.append(len(audio))
            return np.array([1.0, 0.0]) if len(audio) % 2 else np.array([0.0, 1.0])

        def unload(self):
            pass

    monkeypatch.setattr("podcast_dub.stages.s2_asr_diarize.EmbeddingDiarizer", FakeEmbedder)
    stage = AsrDiarizeStage()
    turns, _device = stage._diarize(ctx)
    first_calls = len(calls)
    assert first_calls > 0
    assert turns

    cache_files = sorted((ctx.work / "diarize_chunks").glob("*.json"))
    assert len(cache_files) >= 2
    cache_files[0].unlink()

    calls.clear()
    stage2 = AsrDiarizeStage()
    stage2._diarize(ctx)
    assert 0 < len(calls) < first_calls


# --------------------------- Stage 3 ---------------------------
def test_ref_mining_picks_clean_segment_and_fallback(cfg):
    sr = 16000
    duration = 40.0
    audio = np.zeros(int(duration * sr), dtype=np.float32)
    # 0-12s: 静音（不合格）；12-24s: 干净语音能量段（黄金）；24-40s: 短噪声段
    t = np.arange(int(12 * sr)) / sr
    audio[12 * sr : 24 * sr] = 0.3 * np.sin(2 * np.pi * 200 * t)
    audio[24 * sr :] = 0.02 * np.random.RandomState(0).randn(len(audio) - 24 * sr)

    segments = [
        RawSegment(id=0, start=0.0, end=6.0, speaker="SPEAKER_00", text="silence"),
        RawSegment(
            id=1,
            start=12.0,
            end=18.0,
            speaker="SPEAKER_00",
            text="this is the golden reference audio with plenty of clear words to score well",
        ),
        RawSegment(
            id=2,
            start=18.0,
            end=24.0,
            speaker="SPEAKER_00",
            text="and it continues to be clean speech with more words for the density metric",
        ),
        RawSegment(id=3, start=24.0, end=26.0, speaker="SPEAKER_01", text="short"),
    ]
    picked = select_reference([s for s in segments if s.speaker == "SPEAKER_00"], audio, sr, cfg)
    assert picked is not None
    group, score, flag = picked
    assert flag == ""
    assert abs(group[0].start - 12.0) < 0.01
    assert score != 0.0

    # 兜底链：2s 段（< fallback_min 5s）无合格候选 -> 取最长可用片段并标记 ref_fallback
    short_only = select_reference([segments[3]], audio, sr, cfg)
    assert short_only is not None
    assert short_only[2] == "ref_fallback"

    # 完全不可用（< 1.0s）时返回 None
    too_short = [RawSegment(id=9, start=0.0, end=0.5, speaker="SPEAKER_02", text="noise")]
    assert select_reference(too_short, audio, sr, cfg) is None


def test_ref_mining_stage_writes_refs(make_ctx, tone_wav):
    from podcast_dub.models import DiarizedTranscript

    ctx = make_ctx(duration=30.0)
    audio_path = ctx.work / "audio_16k_mono.wav"
    sr = 16000
    t = np.arange(int(30 * sr)) / sr
    from podcast_dub.utils.media import write_wav

    write_wav(audio_path, 0.3 * np.sin(2 * np.pi * 180 * t), sr)
    segments = []
    for i in range(6):
        segments.append(
            RawSegment(
                id=i,
                start=float(i * 5),
                end=float(i * 5 + 4.5),
                speaker="SPEAKER_00" if i % 2 == 0 else "SPEAKER_01",
                text=" ".join(["word"] * 22),
            )
        )
    transcript = DiarizedTranscript(speakers=["SPEAKER_00", "SPEAKER_01"], segments=segments)
    (ctx.work / "diarized_en.json").write_text(transcript.model_dump_json(), encoding="utf-8")

    metrics = RefMiningStage().run(ctx)
    assert metrics["turns"] == 2
    refs = SpeakerRefs.model_validate(json.loads((ctx.work / "speaker_refs.json").read_text()))
    for speaker, ref in refs.refs.items():
        assert ref.ref_text
        assert ref.ref_segment_ids
        assert (ctx.work / "speaker_refs" / f"{speaker}.wav").exists()
        assert ref.duration_sec > 1.0


# --------------------------- v0.4.0：S2 分离门控 ---------------------------
def _clean_podcast_wav(path, sr=16000, seconds=12.0, noise_amp=0.0):
    """纯人声：一段正弦 + 首尾静音（底噪极低）；noise_amp > 0 时加持续背景噪声。"""
    from podcast_dub.utils.media import write_wav

    audio = np.zeros(int(seconds * sr), dtype=np.float32)
    tone = 0.3 * np.sin(2 * np.pi * 180 * np.arange(int((seconds - 2) * sr)) / sr)
    audio[int(1 * sr) : int(1 * sr) + len(tone)] = tone
    if noise_amp:
        audio += (noise_amp * np.random.RandomState(0).randn(len(audio))).astype(np.float32)
    write_wav(path, audio, sr)
    return path


def test_separation_gate_skips_demucs_on_clean_podcast(make_ctx, monkeypatch):
    import podcast_dub.stages.s2_asr_diarize as s2
    from podcast_dub.utils.media import write_wav

    ctx = make_ctx()
    _clean_podcast_wav(ctx.work / "audio_16k_mono.wav")
    src = np.zeros((16000 * 3, 2), dtype=np.float32) + 0.05
    write_wav(ctx.work / "audio_44k_stereo.wav", src.mean(axis=1), 44100)

    def boom(*args, **kwargs):  # pragma: no cover - 不该被调用
        raise AssertionError("干净人声不应该跑 Demucs")

    monkeypatch.setattr(s2, "run_demucs", boom)
    metrics = s2.prepare_vocals(ctx.cfg, ctx.work)

    assert metrics["separation_skipped"] is True
    assert metrics["separation_mode"] == "auto"
    assert metrics["noise_floor_db"] < ctx.cfg.separation.clean_floor_db
    assert (ctx.work / "audio_vocals.wav").exists()  # 无损下混原件，供 S3 挖参考音
    assert not (ctx.work / "audio_bg.wav").exists()


def test_separation_gate_runs_demucs_on_noisy_audio(make_ctx, monkeypatch):
    import podcast_dub.stages.s2_asr_diarize as s2
    from podcast_dub.utils.media import write_wav

    ctx = make_ctx()
    _clean_podcast_wav(ctx.work / "audio_16k_mono.wav", noise_amp=0.03)
    write_wav(ctx.work / "audio_44k_stereo.wav", np.zeros(44100 * 3, dtype=np.float32) + 0.05, 44100)

    def fake_demucs(cfg, src_wav, out_dir, progress=None):
        out_dir.mkdir(parents=True, exist_ok=True)
        vocals = out_dir / "vocals.wav"
        bg = out_dir / "no_vocals.wav"
        write_wav(vocals, np.zeros(44100 * 2, dtype=np.float32) + 0.1, 44100)
        write_wav(bg, np.zeros(44100 * 2, dtype=np.float32) + 0.02, 44100)
        return vocals, bg

    monkeypatch.setattr(s2, "run_demucs", fake_demucs)
    metrics = s2.prepare_vocals(ctx.cfg, ctx.work)

    assert metrics["separation_skipped"] is False
    assert metrics["noise_floor_db"] >= ctx.cfg.separation.clean_floor_db
    assert (ctx.work / "audio_vocals.wav").exists()
    assert (ctx.work / "audio_bg.wav").exists()


def test_separation_mode_off_and_always(make_ctx, monkeypatch):
    import podcast_dub.stages.s2_asr_diarize as s2
    from podcast_dub.utils.media import write_wav

    ctx = make_ctx()
    _clean_podcast_wav(ctx.work / "audio_16k_mono.wav")
    write_wav(ctx.work / "audio_44k_stereo.wav", np.zeros(44100, dtype=np.float32), 44100)

    # 旧配置兼容：enabled=false 等价 mode=off
    ctx.cfg.separation.enabled = False
    assert ctx.cfg.separation.effective_mode == "off"
    monkeypatch.setattr(s2, "run_demucs", lambda *a, **k: (_ for _ in ()).throw(AssertionError("off 不该跑")))
    metrics = s2.prepare_vocals(ctx.cfg, ctx.work)
    assert metrics["separation_mode"] == "off"
    assert metrics["separation_skipped"] is True
    assert not (ctx.work / "audio_vocals.wav").exists()

    # mode=always 即使底噪很低也必须分离
    ctx.cfg.separation.enabled = True
    ctx.cfg.separation.mode = "always"
    calls: list[int] = []

    def fake_demucs(cfg, src_wav, out_dir, progress=None):
        calls.append(1)
        out_dir.mkdir(parents=True, exist_ok=True)
        vocals = out_dir / "vocals.wav"
        write_wav(vocals, np.zeros(44100, dtype=np.float32) + 0.1, 44100)
        return vocals, None

    monkeypatch.setattr(s2, "run_demucs", fake_demucs)
    metrics = s2.prepare_vocals(ctx.cfg, ctx.work)
    assert calls and metrics["separation_skipped"] is False


def test_asr_input_prefers_vocals_when_present(make_ctx):
    from podcast_dub.stages.s2_asr_diarize import AsrDiarizeStage

    ctx = make_ctx()
    (ctx.work / "audio_16k_mono.wav").write_bytes(b"RIFF")
    stage = AsrDiarizeStage()
    assert stage._asr_input(ctx).name == "audio_16k_mono.wav"
    (ctx.work / "audio_vocals_16k.wav").write_bytes(b"RIFF")
    assert stage._asr_input(ctx).name == "audio_vocals_16k.wav"


# --------------------------- v0.4.0：S3 参考音清洗与声学画像 ---------------------------
def _ref_audio(sr=16000, seconds=40.0, freq=200.0, silent_until=0.0):
    audio = np.zeros(int(seconds * sr), dtype=np.float32)
    start = int(silent_until * sr)
    tone = 0.3 * np.sin(2 * np.pi * freq * np.arange(len(audio) - start) / sr)
    audio[start:] = tone
    return audio


def test_select_reference_prefers_complete_sentence_and_penalizes_disfluency(cfg):
    from podcast_dub.stages.s3_ref_mining import disfluency_ratio, select_reference

    sr = 16000
    audio = _ref_audio(sr=sr, seconds=40.0)
    messy = "um so like this is um you know kind of the thing we talk about here today"
    clean = "This is a complete sentence about scaling laws. And here is another clean one."
    segments = [
        RawSegment(id=0, start=0.0, end=8.0, speaker="S", text=messy),
        RawSegment(id=1, start=10.0, end=18.0, speaker="S", text=clean),
    ]
    assert disfluency_ratio(messy) > 0.2
    assert disfluency_ratio(clean) < 0.05

    picked = select_reference(segments, audio, sr, cfg)
    assert picked is not None
    group, score, flag = picked
    assert flag == ""
    assert group[0].id == 1  # 完整句 + 无口癖的候选胜出
    assert score > 0.0

    # 半句截断 + 高口癖：惩罚后分数明显低于同长度的干净候选
    from podcast_dub.stages.s3_ref_mining import score_group

    clean_score = score_group(8.0, 20, -12.0, -2.0, cfg, disfluency=0.0, starts_clean=True, ends_clean=True)
    messy_score = score_group(8.0, 20, -12.0, -2.0, cfg, disfluency=0.45, starts_clean=False, ends_clean=False)
    assert clean_score is not None and messy_score is not None
    assert messy_score < clean_score - 0.5


def test_ref_mining_gender_and_f0(make_ctx):
    from podcast_dub.models import DiarizedTranscript
    from podcast_dub.utils.media import write_wav

    ctx = make_ctx(duration=40.0)
    sr = 16000
    t = np.arange(int(40 * sr)) / sr
    male = 0.3 * np.sin(2 * np.pi * 120 * t)
    female = 0.3 * np.sin(2 * np.pi * 210 * t)
    audio = np.where((np.arange(len(t)) // int(4.5 * sr)) % 2 == 0, male, female).astype(np.float32)
    write_wav((ctx.work / "audio_16k_mono.wav"), audio, sr)

    segments = [
        RawSegment(
            id=i,
            start=float(i * 5),
            end=float(i * 5 + 4.5),
            speaker="SPEAKER_00" if i % 2 == 0 else "SPEAKER_01",
            text=" ".join(["word"] * 14),
        )
        for i in range(8)
    ]
    transcript = DiarizedTranscript(speakers=["SPEAKER_00", "SPEAKER_01"], segments=segments)
    (ctx.work / "diarized_en.json").write_text(transcript.model_dump_json(), encoding="utf-8")

    RefMiningStage().run(ctx)
    refs = SpeakerRefs.model_validate(json.loads((ctx.work / "speaker_refs.json").read_text())).refs
    assert refs["SPEAKER_00"].gender_guess == "male"
    assert refs["SPEAKER_01"].gender_guess == "female"
    assert refs["SPEAKER_00"].f0_median_hz == pytest.approx(120.0, abs=10.0)
    assert refs["SPEAKER_01"].f0_median_hz == pytest.approx(210.0, abs=10.0)


def test_ref_mining_resamples_with_antialiasing(make_ctx):
    """参考音必须走 resample_audio（44.1k 源），不再线性插值下采样。"""
    import podcast_dub.stages.s3_ref_mining as s3
    from podcast_dub.models import DiarizedTranscript
    from podcast_dub.utils.media import write_wav

    ctx = make_ctx(duration=20.0)
    sr = 44100
    caller = {}
    real = s3.resample_audio

    def spy(x, sr_in, sr_out):
        caller["args"] = (sr_in, sr_out)
        return real(x, sr_in, sr_out)

    s3.resample_audio = spy
    try:
        t = np.arange(int(20 * sr)) / sr
        write_wav(ctx.work / "audio_16k_mono.wav", 0.3 * np.sin(2 * np.pi * 150 * t), sr)
        segments = [
            RawSegment(
                id=i,
                start=float(i * 5),
                end=float(i * 5 + 4.5),
                speaker="SPEAKER_00",
                text=" ".join(["word"] * 14),
            )
            for i in range(4)
        ]
        transcript = DiarizedTranscript(speakers=["SPEAKER_00"], segments=segments)
        (ctx.work / "diarized_en.json").write_text(transcript.model_dump_json(), encoding="utf-8")
        RefMiningStage().run(ctx)
    finally:
        s3.resample_audio = real

    assert caller["args"] == (44100, 24000)
