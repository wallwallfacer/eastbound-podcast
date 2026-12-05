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

    cfg.tts.voice_mode = "clone"  # 本用例验证 xvector 分支，不依赖配置默认值
    engine = Qwen3MlxTTSEngine(cfg)
    engine.model = FakeModel()
    out = tmp_path / "a.wav"
    result = engine.synthesize("你好世界", tmp_path / "ref.wav", "ref text", out, 2.0)
    kwargs = engine.model.kwargs
    assert kwargs["lang_code"] == "Chinese"
    assert "speed" not in kwargs
    # clone+xvector：只给声纹，ref_text 必须显式 None（避开 ICL 分支）
    assert kwargs["ref_audio"].endswith("ref.wav")
    assert kwargs["ref_text"] is None
    assert "voice" not in kwargs
    data, sr = sf.read(str(out))
    assert sr == 24000
    assert abs(result.actual_duration - 0.2) < 0.01
    assert result.sample_rate == 24000
    assert result.rtf == 0.5
    assert round(result.peak_memory_mb or 0) == 10


def test_group_by_speaker_warns_on_missing_ref(caplog):
    """有参考音但缺某个说话人时，借用第一个说话人音色并留 warning（不能静默换音色）。"""
    from podcast_dub.models import TranslatedTurn
    from podcast_dub.stages.s5_tts import group_by_speaker

    def turn(i, spk):
        return TranslatedTurn(
            turn_id=i, speaker=spk, start=float(i), end=float(i) + 1, target_duration=1.0,
            max_zh_chars=8, text_en="x", text_zh="你好世界", tts_text="你好世界",
        )

    refs = {"SPEAKER_00": object(), "SPEAKER_01": object()}
    refs["SPEAKER_00"] = type("R", (), {"speaker_id": "SPEAKER_00"})()
    refs["SPEAKER_01"] = type("R", (), {"speaker_id": "SPEAKER_01"})()
    with caplog.at_level("WARNING"):
        groups = group_by_speaker([turn(0, "SPEAKER_00"), turn(1, "SPEAKER_07")], refs)
    assert set(groups) == {"SPEAKER_00"}
    assert len(groups["SPEAKER_00"]) == 2
    assert any("SPEAKER_07" in r.message for r in caplog.records)


def test_effective_voice_mode_falls_back_without_refs(cfg):
    """clone 但没有任何参考音时退回 native，避免 Base 模型无 ref 空跑。"""
    from podcast_dub.stages.s5_tts import effective_voice_mode

    cfg.tts.voice_mode = "clone"
    assert effective_voice_mode(cfg, {}) == "native"
    cfg.tts.voice_mode = "native"
    assert effective_voice_mode(cfg, {}) == "native"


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
    TTSStage(engine=engine).run(ctx)

    jsonl = ctx.work / "tts_manifest.jsonl"
    # 追加一条半行（模拟断电）与一条重复旧记录
    with jsonl.open("a", encoding="utf-8") as fh:
        fh.write('{"turn_id": 99, "speaker": "SPEAKER_00", "wav_path": "/nope"')
    done = read_manifest_jsonl(jsonl)
    assert set(done) == {0, 1}


def test_probe_tts_does_not_touch_manifest(make_ctx):
    ctx = make_ctx()
    make_env(ctx)
    engine = MockEngine()
    produced = probe_tts(ctx, turns_per_speaker=2, engine=engine)
    assert produced
    assert not (ctx.work / "tts_manifest.jsonl").exists()
    for path in produced:
        assert path.exists()


# ================= v0.4.0：多引擎 / 多模式 TTS =================
import pytest


class FakeGenResult:
    def __init__(self, samples=4800, sr=24000, token_count=12, seq=0):
        self.audio = np.zeros(samples, dtype=np.float32) + 0.1
        self.sample_rate = sr
        self.real_time_factor = 0.5
        self.peak_memory_usage = 1024 * 1024 * 10
        self.token_count = token_count
        self.sequence_idx = seq


class FakeQwenModel:
    """记录 generate / batch_generate 的入参，可注入「批内截断」。"""

    sample_rate = 24000

    def __init__(self, batch_token_count=None):
        self.single: list[dict] = []
        self.batch: list[dict] = []
        self.batch_token_count = batch_token_count

    def generate(self, **kwargs):
        self.single.append(kwargs)
        yield FakeGenResult()

    def batch_generate(self, **kwargs):
        self.batch.append(kwargs)
        for idx in range(len(kwargs["texts"])):
            yield FakeGenResult(seq=idx, token_count=self.batch_token_count or 12)


def _engine(cfg, mode, clone_mode="xvector", model=None, work=None):
    from podcast_dub.engines.qwen3_mlx_tts import Qwen3MlxTTSEngine

    engine = Qwen3MlxTTSEngine(cfg, voice_mode=mode, clone_mode=clone_mode)
    engine.model = model if model is not None else FakeQwenModel()
    return engine


def test_native_mode_uses_custom_voice_and_explicit_sampling(cfg, tmp_path):
    engine = _engine(cfg, "native")
    out = tmp_path / "a.wav"
    engine.synthesize(
        "你好世界", tmp_path / "ref.wav", "ref text", out, 2.0, voice="Uncle_Fu", instruct="沉稳清晰"
    )
    kwargs = engine.model.single[-1]
    assert kwargs["voice"] == "Uncle_Fu"
    assert kwargs["instruct"] == "沉稳清晰"
    assert "ref_audio" not in kwargs
    assert "ref_text" not in kwargs
    # 显式采样参数：不再依赖模型 generation_config（默认 0.9/50）
    assert kwargs["temperature"] == cfg.tts.temperature
    assert kwargs["top_k"] == cfg.tts.top_k
    assert kwargs["top_p"] == cfg.tts.top_p
    assert kwargs["repetition_penalty"] == pytest.approx(1.05)
    assert engine.supports_batch is True


def test_clone_xvector_passes_ref_without_text(cfg, tmp_path):
    """xvector：只给声纹、不给参考文本 —— 避开 ICL 英文韵律与库内 1.5 惩罚。"""
    engine = _engine(cfg, "clone", "xvector")
    ref = tmp_path / "ref.wav"
    engine.synthesize("你好世界", ref, "ref text", tmp_path / "a.wav", 2.0, voice="Serena")
    kwargs = engine.model.single[-1]
    assert kwargs["ref_audio"] == str(ref)
    assert kwargs["ref_text"] is None
    assert "voice" not in kwargs
    assert "instruct" not in kwargs
    assert engine.supports_batch is False
    # CustomVoice 模型没有 xvector 克隆路径 → 必须自动切 Base 模型
    assert engine.model_id == cfg.tts.clone_model_id


def test_clone_icl_passes_ref_text_and_batches(cfg, tmp_path):
    engine = _engine(cfg, "clone", "icl")
    ref = tmp_path / "ref.wav"
    engine.synthesize("你好世界", ref, "ref text", tmp_path / "a.wav", 2.0)
    kwargs = engine.model.single[-1]
    assert kwargs["ref_audio"] == str(ref)
    assert kwargs["ref_text"] == "ref text"
    assert engine.supports_batch is True


def test_native_batch_passes_voices_and_instructs(cfg, tmp_path):
    from podcast_dub.interfaces.tts import TTSItem

    engine = _engine(cfg, "native")
    items = [
        TTSItem(
            turn_id=i,
            text=f"第{i}句",
            out_wav_path=tmp_path / f"{i}.wav",
            target_duration=2.0,
            voice="Uncle_Fu",
            instruct="沉稳清晰",
        )
        for i in range(2)
    ]
    results = engine.synthesize_batch(items)
    batch = engine.model.batch[-1]
    assert batch["texts"] == ["第0句", "第1句"]
    assert batch["voices"] == ["Uncle_Fu", "Uncle_Fu"]
    assert batch["instructs"] == ["沉稳清晰", "沉稳清晰"]
    assert batch["repetition_penalty"] == pytest.approx(1.05)
    assert "ref_audio" not in batch
    assert [r.turn_id for r in results] == [-1, -1]
    assert all((tmp_path / f"{i}.wav").exists() for i in range(2))


def test_clone_xvector_batch_falls_back_to_singles(cfg, tmp_path):
    from podcast_dub.interfaces.tts import TTSItem

    engine = _engine(cfg, "clone", "xvector")
    ref = tmp_path / "ref.wav"
    items = [
        TTSItem(
            turn_id=i,
            text=f"第{i}句",
            ref_audio_path=ref,
            ref_text="ref text",
            out_wav_path=tmp_path / f"{i}.wav",
            target_duration=2.0,
        )
        for i in range(2)
    ]
    results = engine.synthesize_batch(items)
    assert engine.model.batch == []  # 库内不允许 ref_audio 无 ref_text 的批处理
    assert len(engine.model.single) == 2
    assert len(results) == 2


def test_clone_icl_batch_truncation_falls_back_to_singles(cfg, tmp_path):
    from podcast_dub.interfaces.tts import TTSItem

    # max_tokens 由目标时长决定：命中 token 上限即视为被截断
    model = FakeQwenModel(batch_token_count=10_000)
    engine = _engine(cfg, "clone", "icl", model=model)
    ref = tmp_path / "ref.wav"
    items = [
        TTSItem(
            turn_id=i,
            text=f"第{i}句",
            ref_audio_path=ref,
            ref_text="ref text",
            out_wav_path=tmp_path / f"{i}.wav",
            target_duration=2.0,
        )
        for i in range(2)
    ]
    results = engine.synthesize_batch(items)
    assert len(model.batch) == 1  # 先试批处理
    assert len(model.single) == 2  # 发现截断 → 逐句重跑
    assert len(results) == 2
    assert all((tmp_path / f"{i}.wav").exists() for i in range(2))


# ------------------- VoxCPM2 -------------------
class FakeVoxModel:
    sample_rate = 48000

    def __init__(self):
        self.calls: list[dict] = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        yield FakeGenResult(samples=4800, sr=48000)


def test_voxcpm2_native_designs_anchor_then_locks_voice(cfg, tmp_path):
    from podcast_dub.engines.voxcpm2_mlx_tts import VoxCPM2MlxTTSEngine

    cfg.tts.engine = "voxcpm2"
    cfg.tts.voice_mode = "native"
    engine = VoxCPM2MlxTTSEngine(cfg, work_dir=tmp_path)
    model = FakeVoxModel()
    engine.model = model

    kwargs = dict(
        ref_audio_path=tmp_path / "ref.wav",
        ref_text="ref text",
        target_duration=2.0,
        voice="male_1",
    )
    engine.synthesize("第一句", out_wav_path=tmp_path / "1.wav", **kwargs)
    # 首次：用 instruct 合成锚点音
    anchor = tmp_path / "speaker_refs" / "male_1_anchor_zh.wav"
    assert anchor.exists()
    assert model.calls[0]["instruct"] == cfg.tts.voxcpm2_voice_descriptions["male_1"]
    assert model.calls[0]["text"] == cfg.tts.voxcpm2_anchor_text
    # 第二次调用同一说话人：锚点复用（不再生成）
    engine.synthesize("第二句", out_wav_path=tmp_path / "2.wav", **kwargs)
    assert len(model.calls) == 3
    assert model.calls[1]["ref_audio"] == str(anchor)
    assert model.calls[1]["text"] == "第一句"
    assert "instruct" not in model.calls[1]
    assert model.calls[2]["ref_audio"] == str(anchor)

    data, sr = sf.read(str(tmp_path / "1.wav"))
    assert sr == 48000


def test_voxcpm2_clone_uses_s3_reference(cfg, tmp_path):
    from podcast_dub.engines.voxcpm2_mlx_tts import VoxCPM2MlxTTSEngine

    cfg.tts.engine = "voxcpm2"
    cfg.tts.voice_mode = "clone"
    engine = VoxCPM2MlxTTSEngine(cfg, work_dir=tmp_path)
    model = FakeVoxModel()
    engine.model = model
    ref = tmp_path / "ref.wav"
    engine.synthesize("一句话", ref, "ref text", tmp_path / "1.wav", 2.0)
    assert model.calls[0]["ref_audio"] == str(ref)
    assert "instruct" not in model.calls[0]
    assert not (tmp_path / "speaker_refs").exists()


def test_create_tts_engine_routes_by_engine(cfg, tmp_path):
    from podcast_dub.engines import create_tts_engine
    from podcast_dub.engines.qwen3_mlx_tts import Qwen3MlxTTSEngine
    from podcast_dub.engines.voxcpm2_mlx_tts import VoxCPM2MlxTTSEngine

    cfg.tts.engine = "qwen3_mlx"
    assert isinstance(create_tts_engine(cfg, work_dir=tmp_path), Qwen3MlxTTSEngine)
    cfg.tts.engine = "voxcpm2"
    assert isinstance(create_tts_engine(cfg, work_dir=tmp_path), VoxCPM2MlxTTSEngine)


def test_call_synthesize_skips_unsupported_kwargs(tmp_path):
    """旧引擎（不声明 voice/instruct）不能被新参数打崩。"""
    from podcast_dub.engines.tts_batch_runner import call_synthesize

    class OldEngine:
        def __init__(self):
            self.kwargs = None

        def synthesize(self, text, ref_audio_path, ref_text, out_wav_path, target_duration, seed=42):
            self.kwargs = {"text": text}
            from podcast_dub.models import TTSChunkResult

            return TTSChunkResult(
                turn_id=-1, speaker="", wav_path=str(out_wav_path), actual_duration=1.0,
                target_duration=target_duration, sample_rate=24000,
            )

    engine = OldEngine()
    call_synthesize(
        engine,
        text="你好",
        ref_audio_path=tmp_path / "r.wav",
        ref_text="x",
        out_wav_path=tmp_path / "o.wav",
        target_duration=1.0,
        voice="Uncle_Fu",
        instruct="沉稳",
    )
    assert engine.kwargs == {"text": "你好"}
