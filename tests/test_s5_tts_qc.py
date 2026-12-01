from __future__ import annotations

import json

import numpy as np
import pytest
import soundfile as sf

from podcast_dub.models import (
    DiarizedTranscript,
    RawSegment,
    SpeakerRef,
    SpeakerRefs,
    TranslatedDocument,
    TranslatedTurn,
    TTSChunkResult,
)
from podcast_dub.stages.s5_tts import TTSStage, probe_tts, read_manifest_jsonl, qc_check
from podcast_dub.utils.media import write_wav


class MockEngine:
    sample_rate = 24000

    def __init__(self, seconds_per_char=0.06):
        self.calls: list[dict] = []
        self.seconds_per_char = seconds_per_char
        self.unloaded = False

    def load(self):
        pass

    def synthesize(self, text, ref_audio_path, ref_text, out_wav_path, target_duration, seed=42):
        duration = max(0.3, len(text) * self.seconds_per_char)
        t = np.arange(int(duration * 24000)) / 24000
        write_wav(out_wav_path, 0.2 * np.sin(2 * np.pi * 220 * t), 24000)
        self.calls.append({"text": text, "seed": seed, "target_duration": target_duration})
        return TTSChunkResult(
            turn_id=-1,
            speaker="",
            wav_path=str(out_wav_path),
            actual_duration=duration,
            target_duration=target_duration,
            sample_rate=24000,
            rtf=0.4,
            peak_memory_mb=128.0,
            token_count=32,
        )

    def unload(self):
        self.unloaded = True


class FakeLLM:
    def __init__(self, responses=None):
        self.responses = list(responses or [])

    def chat_json(self, system, user):
        if self.responses:
            return self.responses.pop(0)
        return {"text_zh": "短句版本"}


def make_env(ctx, texts=("第一句话内容", "第二句话内容"), duration=4.0):
    turns = []
    for i, text in enumerate(texts):
        turns.append(
            TranslatedTurn(
                turn_id=i,
                speaker="SPEAKER_00" if i % 2 == 0 else "SPEAKER_01",
                start=i * duration,
                end=(i + 1) * duration,
                target_duration=duration,
                max_zh_chars=max(4, int(duration * 4.4)),
                text_en=f"english {i}",
                text_zh=text,
                tts_text=text,
            )
        )
    doc = TranslatedDocument(turns=turns, title_zh="测试标题", summary_zh="摘要")
    (ctx.work / "translated_zh.json").write_text(doc.model_dump_json(), encoding="utf-8")

    ref_path = ctx.work / "speaker_refs" / "SPEAKER_00.wav"
    t = np.arange(int(3 * 16000)) / 16000
    write_wav(ref_path, 0.3 * np.sin(2 * np.pi * 200 * t), 16000)
    refs = SpeakerRefs(
        refs={
            "SPEAKER_00": SpeakerRef(
                speaker_id="SPEAKER_00",
                ref_audio_path=str(ref_path),
                ref_text="reference text",
                duration_sec=3.0,
            )
        }
    )
    (ctx.work / "speaker_refs.json").write_text(refs.model_dump_json(), encoding="utf-8")
    return doc


# --------------------------- Qwen3 engine ---------------------------
def test_qwen3_engine_kwargs_and_wav(cfg, tmp_path):
    from podcast_dub.engines.qwen3_mlx_tts import Qwen3MlxTTSEngine

    class FakeResult:
        audio = np.zeros(4800, dtype=np.float32) + 0.1
        sample_rate = 24000
        real_time_factor = 0.5
        peak_memory_usage = 1024 * 1024 * 10
        token_count = 12

    class FakeModel:
        sample_rate = 22050

        def __init__(self):
            self.kwargs = None

        def generate(self, **kwargs):
            self.kwargs = kwargs
            yield FakeResult()

    engine = Qwen3MlxTTSEngine(cfg)
    engine.model = FakeModel()
    out = tmp_path / "a.wav"
    result = engine.synthesize("你好世界", tmp_path / "ref.wav", "ref text", out, 2.0)
    kwargs = engine.model.kwargs
    assert kwargs["lang_code"] == "Chinese"
    assert "speed" not in kwargs
    assert "voice" not in kwargs
    data, sr = sf.read(str(out))
    assert sr == 24000
    assert abs(result.actual_duration - 0.2) < 0.01
    assert result.sample_rate == 24000
    assert result.rtf == 0.5
    assert round(result.peak_memory_mb or 0) == 10


def test_qwen3_split_guard(cfg, tmp_path):
    from podcast_dub.engines.qwen3_mlx_tts import Qwen3MlxTTSEngine

    engine = Qwen3MlxTTSEngine(cfg)
    engine.model = object()
    with pytest.raises(ValueError):
        engine.synthesize("第一行\n第二行", tmp_path / "r.wav", "x", tmp_path / "o.wav", 1.0)


# --------------------------- QC ---------------------------
def test_qc_check_flags(cfg, tmp_path):
    ok = tmp_path / "ok.wav"
    t = np.arange(int(2 * 24000)) / 24000
    write_wav(ok, 0.3 * np.sin(2 * np.pi * 200 * t), 24000)
    passed, flags = qc_check(ok, cfg)
    assert passed and not flags

    silent = tmp_path / "silent.wav"
    write_wav(silent, np.zeros(int(2 * 24000), dtype=np.float32), 24000)
    passed, flags = qc_check(silent, cfg)
    assert not passed
    assert "silent" in flags


# --------------------------- Stage ---------------------------
def test_stage5_synthesizes_and_resumes(make_ctx, monkeypatch):
    ctx = make_ctx()
    make_env(ctx)
    engine = MockEngine()
    monkeypatch.setattr("podcast_dub.stages.s5_tts.LLMClient", lambda cfg: FakeLLM())

    metrics = TTSStage(engine=engine).run(ctx)
    assert metrics["turns"] == 2
    assert len(engine.calls) == 2
    lines = (ctx.work / "tts_manifest.jsonl").read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 2
    manifest = json.loads((ctx.work / "tts_manifest.json").read_text())
    assert len(manifest["items"]) == 2
    data, sr = sf.read(str(ctx.work / "tts" / "0.wav"))
    assert sr == 24000

    # 断点续跑：第二次不再重新合成
    calls_before = len(engine.calls)
    TTSStage(engine=engine).run(ctx)
    assert len(engine.calls) == calls_before


def test_stage5_jsonl_partial_line_and_skip(make_ctx, monkeypatch):
    ctx = make_ctx()
    make_env(ctx)
    engine = MockEngine()
    monkeypatch.setattr("podcast_dub.stages.s5_tts.LLMClient", lambda cfg: FakeLLM())
    TTSStage(engine=engine).run(ctx)

    jsonl = ctx.work / "tts_manifest.jsonl"
    # 追加一条半行（模拟断电）与一条重复旧记录
    with jsonl.open("a", encoding="utf-8") as fh:
        fh.write('{"turn_id": 99, "speaker": "SPEAKER_00", "wav_path": "/nope"')
    done = read_manifest_jsonl(jsonl)
    assert set(done) == {0, 1}


def test_stage5_compress_path(make_ctx, monkeypatch):
    ctx = make_ctx()
    # 目标时长极小 -> 对齐预演判定 needs_compress -> 触发压缩重跑
    doc = make_env(ctx, texts=("这是一句明显太长会超出时间窗需要压缩的中文译文",), duration=1.0)
    engine = MockEngine(seconds_per_char=0.5)
    monkeypatch.setattr("podcast_dub.stages.s5_tts.LLMClient", lambda cfg: FakeLLM())
    metrics = TTSStage(engine=engine).run(ctx)
    manifest = json.loads((ctx.work / "tts_manifest.json").read_text())
    item = manifest["items"][0]
    assert item["compressed_by_llm"] is True
    assert item["qc_status"] == "compressed"
    assert metrics["retries"] >= 1
    updated = TranslatedDocument.model_validate(json.loads((ctx.work / "translated_zh.json").read_text()))
    assert updated.turns[0].text_zh == "短句版本"


def test_probe_tts_does_not_touch_manifest(make_ctx):
    ctx = make_ctx()
    make_env(ctx)
    engine = MockEngine()
    produced = probe_tts(ctx, turns_per_speaker=2, engine=engine)
    assert produced
    assert not (ctx.work / "tts_manifest.jsonl").exists()
    for path in produced:
        assert path.exists()
