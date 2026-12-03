"""v0.3.2 字幕优先通道的 S2 分支：命中、门槛回退、语义否决、强制模式。全离线。"""

from __future__ import annotations

import json
import shutil

import numpy as np
import pytest

from podcast_dub.stages.s2_asr_diarize import AsrDiarizeStage, validate_repair


# --------------------------------------------------------------------------
# 夹具
# --------------------------------------------------------------------------
class FakeEmbedder:
    def __init__(self, cfg):
        pass

    def embed(self, audio, sr):
        return np.array([1.0, 0.0]) if len(audio) % 2 else np.array([0.0, 1.0])

    def unload(self):
        pass


class FakeLLM:
    calls = 0
    mode = "ok"

    def __init__(self, cfg):
        self.cfg = cfg

    def chat_json(self, system, user):
        FakeLLM.calls += 1
        payload = json.loads(user)
        items = payload["segments"]
        if FakeLLM.mode == "mismatch":
            return {"segments": [], "quality": {"ok": True, "problems": []}}
        if FakeLLM.mode == "flaky_mismatch" and FakeLLM.calls == 1:
            return {"segments": [], "quality": {"ok": True, "problems": []}}
        if FakeLLM.mode == "veto":
            return {
                "segments": [{"i": it["i"], "text": it["text"] + "."} for it in items],
                "quality": {"ok": False, "problems": "不是本集内容"},
            }
        return {
            "segments": [{"i": it["i"], "text": it["text"][:1].upper() + it["text"][1:] + "."} for it in items],
            "quality": {"ok": True, "problems": []},
        }


def _write_captions(work, seconds: int = 10, words_per_sec: int = 4) -> None:
    caption_dir = work / "captions"
    caption_dir.mkdir(parents=True, exist_ok=True)
    events = []
    for second in range(seconds):
        step = 1000 // words_per_sec
        events.append(
            {
                "tStartMs": second * 1000,
                "dDurationMs": 1000,
                "segs": [
                    {"utf8": f"w{second}x{index} ", "tOffsetMs": index * step}
                    for index in range(words_per_sec)
                ],
            }
        )
    (caption_dir / "raw_media.en.json3").write_text(json.dumps({"events": events}), encoding="utf-8")


@pytest.fixture()
def caption_ctx(make_ctx, monkeypatch, tone_wav):
    def _make(duration: float = 12.0, caption_seconds: int = 10):
        monkeypatch.setattr("podcast_dub.stages.s2_asr_diarize.EmbeddingDiarizer", FakeEmbedder)
        monkeypatch.setattr("podcast_dub.engines.llm_client.LLMClient", FakeLLM)
        FakeLLM.calls = 0
        FakeLLM.mode = "ok"
        ctx = make_ctx(duration=duration)
        shutil.copyfile(tone_wav(duration, 16000), ctx.work / "audio_16k_mono.wav")
        ctx.cfg.separation.enabled = False
        ctx.cfg.diarization.chunk_sec = 0
        if caption_seconds:
            _write_captions(ctx.work, seconds=caption_seconds)
        return ctx

    return _make


def _transcript(ctx):
    return json.loads((ctx.work / "diarized_en.json").read_text(encoding="utf-8"))


# --------------------------------------------------------------------------
# 命中字幕
# --------------------------------------------------------------------------
def test_captions_hit_skips_whisper_and_repairs(caption_ctx, monkeypatch):
    ctx = caption_ctx()
    whisper_calls = []
    monkeypatch.setattr(
        "podcast_dub.stages.s2_asr_diarize.AsrDiarizeStage._whisper_run",
        lambda self, _ctx: whisper_calls.append(1) or [],
    )
    metrics = AsrDiarizeStage().run(ctx)

    assert whisper_calls == []
    assert metrics["asr_source"] == "captions"
    assert metrics["captions"]["coverage_ratio"] > 0.5
    assert metrics["captions_repair_failed"] == 0
    assert metrics["captions_llm_veto"] == 0
    transcript = _transcript(ctx)
    assert transcript["segments"]
    # LLM 补出的标点必须落到 diarized_en.json
    assert all(seg["text"].endswith(".") for seg in transcript["segments"])
    assert all(seg["speaker"].startswith("SPEAKER_") for seg in transcript["segments"])
    assert (ctx.work / "captions_repaired.json").exists()


def test_repair_cache_is_reused(caption_ctx, monkeypatch):
    ctx = caption_ctx()
    stage = AsrDiarizeStage()
    stage.run(ctx)
    first_calls = FakeLLM.calls
    assert first_calls > 0
    cached = json.loads((ctx.work / "captions_repaired.json").read_text(encoding="utf-8"))
    assert cached["fingerprint"]
    # 直接重跑修复步骤：命中缓存，不再请求 LLM
    segments, stats = stage._segments_from_captions(ctx)
    repaired, _metrics = stage._repair_captions(ctx, segments, stats)
    assert FakeLLM.calls == first_calls
    assert repaired


# --------------------------------------------------------------------------
# 回退路径
# --------------------------------------------------------------------------
def test_gate_failure_falls_back_without_llm(caption_ctx, monkeypatch):
    ctx = caption_ctx(caption_seconds=0)
    # 只有 0.4s 字幕覆盖 12s 媒体 -> 覆盖率门槛不过
    caption_dir = ctx.work / "captions"
    caption_dir.mkdir(parents=True, exist_ok=True)
    (caption_dir / "raw_media.en.json3").write_text(
        json.dumps(
            {
                "events": [
                    {
                        "tStartMs": 0,
                        "dDurationMs": 400,
                        "segs": [{"utf8": "hi there ", "tOffsetMs": 0}],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "podcast_dub.stages.s2_asr_diarize.AsrDiarizeStage._whisper_run",
        lambda self, _ctx: [{"start": 0.0, "end": 1.0, "text": "hi there"}],
    )
    metrics = AsrDiarizeStage().run(ctx)
    assert metrics["asr_source"] == "whisper"
    assert FakeLLM.calls == 0
    assert _transcript(ctx)["segments"]


def test_majority_veto_falls_back_to_whisper(caption_ctx, monkeypatch):
    ctx = caption_ctx()
    FakeLLM.mode = "veto"
    monkeypatch.setattr(
        "podcast_dub.stages.s2_asr_diarize.AsrDiarizeStage._whisper_run",
        lambda self, _ctx: [{"start": 0.0, "end": 1.0, "text": "fallback"}],
    )
    metrics = AsrDiarizeStage().run(ctx)
    assert metrics["asr_source"] == "whisper"
    assert metrics["captions_llm_veto"] >= 1
    assert not (ctx.work / "captions_repaired.json").exists()


def test_repair_mismatch_keeps_original_text(caption_ctx):
    ctx = caption_ctx()
    ctx.cfg.asr.captions_repair_batch = 1
    FakeLLM.mode = "flaky_mismatch"
    stage = AsrDiarizeStage()
    segments = [
        {"start": 0.0, "end": 2.0, "text": "first batch words here"},
        {"start": 2.0, "end": 4.0, "text": "second batch words here"},
        {"start": 4.0, "end": 6.0, "text": "third batch words here"},
    ]
    repaired, metrics = stage._repair_captions(ctx, segments, {"path": "raw_media.en.json3"})
    assert metrics["captions_repair_batches"] == 3
    assert metrics["captions_repair_failed"] == 1
    # 失败那一批保留原文，其余批次拿到补好的标点
    assert repaired[0]["text"] == segments[0]["text"]
    assert repaired[1]["text"].endswith(".")


def test_repair_all_batches_failed_without_punctuation_falls_back(caption_ctx):
    ctx = caption_ctx()
    FakeLLM.mode = "mismatch"
    stage = AsrDiarizeStage()
    segments, stats = stage._segments_from_captions(ctx)
    repaired, metrics = stage._repair_captions(ctx, segments, stats)
    assert repaired is None
    assert metrics["captions_repair_failed"] >= 1


def test_combined_captions_ocean_of_nothing(caption_ctx):
    """字幕命中 + Demucs 缺席时 S3/S6 的降级路径由既有代码保证，这里只锁 S2 产出契约。"""
    ctx = caption_ctx()
    AsrDiarizeStage().run(ctx)
    transcript = _transcript(ctx)
    assert set(transcript) >= {"language", "speakers", "segments"}
    for segment in transcript["segments"]:
        assert {"id", "start", "end", "speaker", "text"} <= set(segment)


def test_captions_forced_mode_raises_without_captions(make_ctx, monkeypatch, tone_wav):
    monkeypatch.setattr("podcast_dub.stages.s2_asr_diarize.EmbeddingDiarizer", FakeEmbedder)
    ctx = make_ctx(duration=6.0)
    shutil.copyfile(tone_wav(6.0, 16000), ctx.work / "audio_16k_mono.wav")
    ctx.cfg.separation.enabled = False
    ctx.cfg.asr.source = "captions"
    with pytest.raises(RuntimeError) as exc:
        AsrDiarizeStage().run(ctx)
    assert "--asr whisper" in str(exc.value)


def test_whisper_mode_ignores_captions(caption_ctx, monkeypatch):
    ctx = caption_ctx()
    ctx.cfg.asr.source = "whisper"
    calls = []
    monkeypatch.setattr(
        "podcast_dub.stages.s2_asr_diarize.AsrDiarizeStage._whisper_run",
        lambda self, _ctx: calls.append(1) or [{"start": 0.0, "end": 1.0, "text": "whisper text"}],
    )
    metrics = AsrDiarizeStage().run(ctx)
    assert calls == [1]
    assert metrics["asr_source"] == "whisper"
    assert FakeLLM.calls == 0


# --------------------------------------------------------------------------
# 批量修复结果校验
# --------------------------------------------------------------------------
def _batch(*texts: str) -> list[dict]:
    return [{"start": float(i), "end": float(i) + 1.0, "text": text} for i, text in enumerate(texts)]


def test_validate_repair_accepts_matching_payload():
    texts, ok = validate_repair({"segments": [{"i": 0, "text": "Hello there."}]}, _batch("hello there"))
    assert ok and texts == ["Hello there."]


def test_validate_repair_rejects_count_mismatch():
    assert validate_repair({"segments": [{"i": 0, "text": "a."}]}, _batch("a", "b")) == ([], False)


def test_validate_repair_rejects_index_mismatch():
    data = {"segments": [{"i": 1, "text": "a."}, {"i": 0, "text": "b."}]}
    assert validate_repair(data, _batch("a", "b")) == ([], False)


def test_validate_repair_rejects_empty_text():
    data = {"segments": [{"i": 0, "text": "   "}]}
    assert validate_repair(data, _batch("a")) == ([], False)


def test_validate_repair_falls_back_per_segment_on_rewrite():
    original = "one two three four five six seven eight nine ten"
    rewritten = "one two three."
    data = {"segments": [{"i": 0, "text": rewritten}]}
    # 单段超预算 -> 该段回退原文，整批只有一段时整批不采纳
    assert validate_repair(data, _batch(original)) == ([original], False)


def test_validate_repair_keeps_good_segments_in_mixed_batch():
    data = {
        "segments": [
            {"i": 0, "text": "One two three four five six seven eight nine ten."},
            {"i": 1, "text": "too short."},
            {"i": 2, "text": "Third short one."},
        ]
    }
    batch = _batch(
        "one two three four five six seven eight nine ten",
        "second original words here now",
        "third short one",
    )
    texts, ok = validate_repair(data, batch)
    assert ok  # 3 段里只有 1 段超预算 -> 过半规则放过
    assert texts[0].startswith("One two")
    assert texts[1] == "second original words here now"  # 该段回退原文
    assert texts[2] == "Third short one."


def test_validate_repair_short_segments_skip_word_budget():
    data = {"segments": [{"i": 0, "text": "Yeah, right."}]}
    texts, ok = validate_repair(data, _batch("um yeah right"))
    assert ok and texts == ["Yeah, right."]


def test_validate_repair_allows_light_edit():
    original = "the the pricing never really worked"
    data = {"segments": [{"i": 0, "text": "The pricing never really worked."}]}
    texts, ok = validate_repair(data, _batch(original))
    assert ok and texts == ["The pricing never really worked."]


def test_s1_sidecar_captions_reach_s2(make_ctx, monkeypatch, tone_wav, tmp_path):
    """端到端：本地文件 + 同名 srt 经 S1 落库后，S2 走字幕通道。"""
    from podcast_dub.stages.s1_ingest import IngestStage

    monkeypatch.setattr("podcast_dub.stages.s2_asr_diarize.EmbeddingDiarizer", FakeEmbedder)
    monkeypatch.setattr("podcast_dub.engines.llm_client.LLMClient", FakeLLM)
    FakeLLM.calls = 0
    FakeLLM.mode = "ok"

    media = tone_wav(12.0, 16000, path=tmp_path / "episode.wav")
    cues = []
    for index in range(5):
        start = index * 2
        cues.append(
            f"{index + 1}\n00:00:{start:02d},000 --> 00:00:{start + 2:02d},000\n"
            f"alpha{index} bravo{index} charlie{index} delta{index}\n"
        )
    (tmp_path / "episode.srt").write_text("\n".join(cues), encoding="utf-8")

    ctx = make_ctx(duration=12.0)
    ctx.meta.source_uri = str(media)
    ctx.cfg.separation.enabled = False
    IngestStage().run(ctx)
    assert ctx.meta.captions_kind == "manual"
    assert ctx.meta.captions_path and ctx.meta.captions_path.endswith("raw_media.srt")

    metrics = AsrDiarizeStage().run(ctx)
    assert metrics["asr_source"] == "captions"
    assert metrics["captions"]["coverage_ratio"] > 0.5
    assert _transcript(ctx)["segments"]
