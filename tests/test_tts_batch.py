"""S5 批处理 / 并行 / 清单合并 单元测试（全离线，绝不加载真模型）。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from podcast_dub.engines.tts_batch_runner import TurnJob, chunked, synthesize_group, wav_path_for
from podcast_dub.interfaces.tts import TTSItem
from podcast_dub.models import (
    SpeakerRef,
    SpeakerRefs,
    TTSChunkResult,
    TranslatedDocument,
    TranslatedTurn,
)
from podcast_dub.stages.s5_tts import TTSStage, read_manifest_all, read_manifest_jsonl
from podcast_dub.utils.media import write_wav


class MockEngine:
    """记录调用；可配置成「灰度失败」（首次生成静音）。"""

    sample_rate = 24000

    def __init__(self, silent_first: int = 0):
        self.single_calls: list[dict] = []
        self.batch_calls: list[list[str]] = []
        self.silent_left = silent_first
        self.unloaded = False

    def load(self) -> None:
        pass

    def _write(self, text: str, out: Path, amp: float) -> float:
        duration = max(0.4, len(text) * 0.08)
        t = np.arange(int(duration * 24000)) / 24000
        write_wav(out, amp * np.sin(2 * np.pi * 220 * t), 24000)
        return duration

    def synthesize(self, text, ref_audio_path, ref_text, out_wav_path, target_duration, seed=42):
        self.single_calls.append({"text": text, "seed": seed})
        amp = 0.0 if self.silent_left > 0 else 0.2
        if self.silent_left > 0:
            self.silent_left -= 1
        duration = self._write(text, Path(out_wav_path), amp)
        return TTSChunkResult(
            turn_id=-1,
            speaker="",
            wav_path=str(out_wav_path),
            actual_duration=duration,
            target_duration=target_duration,
            sample_rate=24000,
            rtf=0.3,
        )

    def unload(self) -> None:
        self.unloaded = True


class BatchMockEngine(MockEngine):
    def __init__(self, fail_batch: bool = False, **kw):
        super().__init__(**kw)
        self.fail_batch = fail_batch

    def synthesize_batch(self, items: list[TTSItem]) -> list[TTSChunkResult]:
        self.batch_calls.append([item.text for item in items])
        if self.fail_batch:
            raise RuntimeError("batch exploded")
        out = []
        for item in items:
            duration = self._write(item.text, item.out_wav_path, 0.2)
            out.append(
                TTSChunkResult(
                    turn_id=-1,
                    speaker="",
                    wav_path=str(item.out_wav_path),
                    actual_duration=duration,
                    target_duration=item.target_duration,
                    sample_rate=24000,
                    rtf=0.1,
                )
            )
        return out


def make_episode(ctx, texts, speakers=None, duration=4.0) -> TranslatedDocument:
    ctx.cfg.tts.quality.enabled = False  # 单元测试不加载声纹模型
    speakers = speakers or ["SPEAKER_00"] * len(texts)
    turns = [
        TranslatedTurn(
            turn_id=i,
            speaker=speakers[i],
            start=i * duration,
            end=(i + 1) * duration,
            target_duration=duration,
            max_zh_chars=int(duration * 4.4),
            text_en=f"english {i}",
            text_zh=text,
            tts_text=text,
        )
        for i, text in enumerate(texts)
    ]
    doc = TranslatedDocument(turns=turns, title_zh="标题", summary_zh="摘要")
    (ctx.work / "translated_zh.json").write_text(doc.model_dump_json(), encoding="utf-8")

    refs = {}
    for speaker in sorted(set(speakers)):
        path = ctx.work / "speaker_refs" / f"{speaker}.wav"
        path.parent.mkdir(parents=True, exist_ok=True)
        t = np.arange(int(3 * 24000)) / 24000
        write_wav(path, 0.3 * np.sin(2 * np.pi * 200 * t), 24000)
        refs[speaker] = SpeakerRef(
            speaker_id=speaker,
            ref_audio_path=str(path),
            ref_text="reference text",
            duration_sec=3.0,
        )
    (ctx.work / "speaker_refs.json").write_text(SpeakerRefs(refs=refs).model_dump_json(), encoding="utf-8")
    return doc


def test_chunked_splits_evenly():
    jobs = [TurnJob(turn_id=i, text="x" * i, target_duration=1.0) for i in range(5)]
    assert [[j.turn_id for j in batch] for batch in chunked(jobs, 2)] == [[0, 1], [2, 3], [4]]


def test_synthesize_group_batches_same_speaker(cfg, tmp_path):
    cfg.tts.batch_size = 2
    engine = BatchMockEngine()
    ref = tmp_path / "ref.wav"
    write_wav(ref, np.zeros(2400, dtype=np.float32) + 0.1, 24000)
    jobs = [TurnJob(turn_id=i, text="句" * (i + 2), target_duration=2.0) for i in range(5)]
    collected: list[TTSChunkResult] = []

    written = synthesize_group(
        cfg, engine, tmp_path, "SPEAKER_00", ref, "ref text", jobs, collected.append
    )

    assert written == 5
    # 尾批只有 1 句时走单句路径（避免单元素批的 RNG 语义差异）
    assert [len(b) for b in engine.batch_calls] == [2, 2]
    assert len(engine.single_calls) == 1
    assert [r.turn_id for r in collected] == [0, 1, 2, 3, 4]
    assert all(r.qc_status == "pass" for r in collected)
    assert all(Path(r.wav_path).exists() for r in collected)


def test_batch_failure_falls_back_to_single(cfg, tmp_path):
    cfg.tts.batch_size = 2
    engine = BatchMockEngine(fail_batch=True)
    ref = tmp_path / "ref.wav"
    write_wav(ref, np.zeros(2400, dtype=np.float32) + 0.1, 24000)
    jobs = [TurnJob(turn_id=i, text="句子" * 2, target_duration=2.0) for i in range(4)]
    collected: list[TTSChunkResult] = []

    written = synthesize_group(cfg, engine, tmp_path, "SPEAKER_00", ref, "ref text", jobs, collected.append)

    assert written == 4
    assert len(engine.batch_calls) == 2  # 两批都试过批处理
    assert len(engine.single_calls) == 4  # 全部退化逐句完成
    assert all(r.qc_status == "pass" for r in collected)


def test_qc_failure_retries_only_that_turn(cfg, tmp_path):
    cfg.tts.batch_size = 1
    engine = MockEngine(silent_first=1)
    ref = tmp_path / "ref.wav"
    write_wav(ref, np.zeros(2400, dtype=np.float32) + 0.1, 24000)
    jobs = [TurnJob(turn_id=i, text="句子内容", target_duration=2.0) for i in range(3)]
    collected: list[TTSChunkResult] = []

    synthesize_group(cfg, engine, tmp_path, "SPEAKER_00", ref, "ref text", jobs, collected.append)

    assert len(engine.single_calls) == 4  # 3 句 + 1 次重试
    attempts = {r.turn_id: r.attempts for r in collected}
    assert attempts[0] == 2
    assert attempts[1] == 1 and attempts[2] == 1


def test_batch_size_one_never_calls_batch(cfg, ctx):
    cfg.tts.batch_size = 1
    make_episode(ctx, ["一句话", "两句话"])
    engine = BatchMockEngine()
    TTSStage(engine=engine).run(ctx)
    assert engine.batch_calls == []
    assert len(engine.single_calls) == 2


def test_stage5_uses_batch_for_multi_turn_speaker(cfg, ctx):
    cfg.tts.batch_size = 3
    make_episode(ctx, ["句一", "句二", "句三", "句四"])
    engine = BatchMockEngine()
    metrics = TTSStage(engine=engine).run(ctx)

    assert [len(b) for b in engine.batch_calls] == [3]
    assert len(engine.single_calls) == 1
    assert metrics["turns"] == 4
    assert metrics["batch_size"] == 3
    manifest = read_manifest_jsonl(ctx.work / "tts_manifest.jsonl")
    assert len(manifest) == 4


def test_stage5_resumes_without_resynthesis(cfg, ctx):
    cfg.tts.batch_size = 2
    make_episode(ctx, ["句一", "句二", "句三", "句四"])
    first = TTSStage(engine=BatchMockEngine()).run(ctx)
    assert first["turns"] == 4

    engine2 = BatchMockEngine()
    metrics = TTSStage(engine=engine2).run(ctx)
    assert engine2.batch_calls == [] and engine2.single_calls == []
    assert metrics["turns"] == 4


def test_stage5_empty_when_all_done(cfg, ctx):
    cfg.tts.batch_size = 2
    make_episode(ctx, ["只有一句"])
    TTSStage(engine=BatchMockEngine()).run(ctx)
    metrics = TTSStage(engine=BatchMockEngine()).run(ctx)
    assert metrics["turns"] == 1


def test_manifest_merge_dedupes_and_drops_shards(cfg, ctx, monkeypatch):
    """并行分支：worker 写 shard → 父进程合并去重，shard 目录清空。"""
    import podcast_dub.stages.s5_tts as s5

    cfg.tts.batch_size = 2
    cfg.tts.parallel_workers = 2
    make_episode(ctx, ["甲", "乙", "丙", "丁"], speakers=["SPEAKER_00", "SPEAKER_01"] * 2)
    parent_engine = BatchMockEngine()

    class FakeProc:
        def __init__(self, payload):
            self.payload = payload
            self.pid = 1
            self.exitcode = 0
            self._alive = True

        def start(self):
            # 同步执行 worker 逻辑：只完成前一半句子（模拟部分进度）
            jobs = [TurnJob.from_dict(j) for j in self.payload["jobs"]]
            engine = BatchMockEngine()
            shard = Path(self.payload["shard"])
            with shard.open("a", encoding="utf-8") as fh:
                synthesize_group(
                    cfg,
                    engine,
                    Path(self.payload["work"]),
                    self.payload["speaker"],
                    Path(self.payload["ref_audio_path"]),
                    self.payload["ref_text"],
                    jobs[:1],
                    lambda r: fh.write(json.dumps(r.model_dump(mode="json"), ensure_ascii=False) + "\n"),
                )
            if len(self.payload["jobs"]) > 1:
                self.exitcode = 1  # 模拟 worker 中途挂掉
            self._alive = False

        def is_alive(self):
            return self._alive

        def join(self, timeout=None):
            return None

        def terminate(self):
            self._alive = False

    class FakeCtx:
        def Process(self, target, args, daemon=False):  # noqa: N802
            return FakeProc(args[0])

    monkeypatch.setattr(s5.mp, "get_context", lambda method: FakeCtx())

    stage = TTSStage(engine=parent_engine)
    stage._engine = None  # 强制走并行分支（parent_engine 用于补跑时手动注入）
    stage._engine = parent_engine  # 但注入引擎会禁用并行 → 见下
    # 注入引擎会禁用多进程（测试保护），所以这里直接调到 _run_parallel + 合并逻辑
    payload_groups = s5.group_by_speaker(
        TranslatedDocument.model_validate(
            json.loads((ctx.work / "translated_zh.json").read_text())
        ).turns,
        SpeakerRefs.model_validate(
            json.loads((ctx.work / "speaker_refs.json").read_text())
        ).refs,
    )
    refs = SpeakerRefs.model_validate(json.loads((ctx.work / "speaker_refs.json").read_text())).refs
    progress = s5.ProgressWriter(ctx.progress_path, "s5", total=4, interval=999)
    completed, leftover = stage._run_parallel(ctx, payload_groups, refs, progress)

    assert completed == 2  # 每个 worker 完成 1 句
    assert sum(len(v) for v in leftover.values()) == 2  # 每个 worker 剩 1 句待补跑

    shard_paths = [ctx.work / "tts_shards" / f"{spk}.jsonl" for spk in payload_groups]
    jsonl = ctx.work / "tts_manifest.jsonl"
    jsonl.touch()
    stage._merge_manifest(ctx, {}, jsonl, shard_paths)
    merged = read_manifest_all(jsonl)
    assert len(merged) == 2
    assert not (ctx.work / "tts_shards").exists()


def test_merge_keeps_last_write_for_duplicate_turn(cfg, ctx):
    stage = TTSStage(engine=MockEngine())
    jsonl = ctx.work / "tts_manifest.jsonl"
    first = TTSChunkResult(
        turn_id=7,
        speaker="S",
        wav_path=str(ctx.work / "tts/7.wav"),
        actual_duration=1.0,
        target_duration=1.0,
        sample_rate=24000,
        qc_status="failed",
        attempts=3,
    )
    second = first.model_copy(update={"qc_status": "pass", "attempts": 1})
    jsonl.write_text(
        "\n".join(json.dumps(r.model_dump(mode="json"), ensure_ascii=False) for r in (first, second)) + "\n"
    )
    merged = read_manifest_all(jsonl)
    assert merged[7].qc_status == "pass"


def test_stage5_survives_quality_disabled(cfg, ctx):
    cfg.tts.batch_size = 2
    cfg.tts.quality.enabled = False
    make_episode(ctx, ["甲", "乙"])
    metrics = TTSStage(engine=BatchMockEngine()).run(ctx)
    assert metrics["turns"] == 2
    assert "quality" not in metrics
    assert not (ctx.work / "tts_quality.json").exists()


# ================== v0.4.0：自动配音决策 / 多模式 probe ==================
def _refs_for(genders: dict[str, str], f0: dict[str, float] | None = None) -> SpeakerRefs:
    from podcast_dub.models import SpeakerRef as SR

    f0 = f0 or {}
    refs = {}
    for speaker, gender in genders.items():
        refs[speaker] = SR(
            speaker_id=speaker,
            ref_audio_path=f"/tmp/{speaker}.wav",
            ref_text="ref",
            duration_sec=8.0,
            gender_guess=gender,
            f0_median_hz=f0.get(speaker),
        )
    return SpeakerRefs(refs=refs)


def test_resolve_speaker_cast_assigns_distinct_voices_by_gender(cfg):
    from podcast_dub.stages.s5_tts import resolve_speaker_cast

    refs = _refs_for(
        {"SPEAKER_00": "male", "SPEAKER_01": "male", "SPEAKER_02": "female"}
    ).refs
    cast = resolve_speaker_cast(cfg, refs)

    assert cast["SPEAKER_00"].voice == cfg.tts.native_male_voices[0]
    assert cast["SPEAKER_01"].voice == cfg.tts.native_male_voices[1]
    assert cast["SPEAKER_01"].voice != cast["SPEAKER_00"].voice
    assert cast["SPEAKER_02"].voice in cfg.tts.native_female_voices
    # 每个说话人也同时拿到 VoxCPM2 的音色槽位与描述（换引擎无需重新决策）
    slots = {c.voxcpm2_slot for c in cast.values()}
    assert len(slots) == 3
    assert cast["SPEAKER_00"].voxcpm2_description
    assert cast["SPEAKER_00"].instruct == cfg.tts.speaker_instruct
    assert cast["SPEAKER_00"].source == "auto"


def test_resolve_speaker_cast_respects_manual_override(cfg):
    from podcast_dub.stages.s5_tts import resolve_speaker_cast

    cfg.tts.speaker_voices = {"SPEAKER_00": "Vivian"}
    cfg.tts.speaker_instruct_overrides = {"SPEAKER_00": "主持人语气"}
    refs = _refs_for({"SPEAKER_00": "male", "SPEAKER_01": "male"}).refs
    cast = resolve_speaker_cast(cfg, refs)

    assert cast["SPEAKER_00"].voice == "Vivian"
    assert cast["SPEAKER_00"].source == "manual"
    assert cast["SPEAKER_00"].instruct == "主持人语气"
    assert cast["SPEAKER_01"].voice != "Vivian"  # 手动占用的音色不再分配给他人


def test_resolve_speaker_cast_unknown_gender_still_distinct(cfg):
    from podcast_dub.stages.s5_tts import resolve_speaker_cast

    refs = _refs_for({"A": "unknown", "B": "unknown"}).refs
    cast = resolve_speaker_cast(cfg, refs)
    assert cast["A"].voice != cast["B"].voice
    assert {cast["A"].voice, cast["B"].voice} <= set(
        cfg.tts.native_male_voices + cfg.tts.native_female_voices
    )


def test_cast_for_engine_picks_engine_specific_fields(cfg):
    from podcast_dub.stages.s5_tts import cast_for_engine, resolve_speaker_cast

    refs = _refs_for({"A": "male"}).refs
    casting = resolve_speaker_cast(cfg, refs)["A"]

    cfg.tts.engine = "qwen3_mlx"
    cfg.tts.voice_mode = "native"
    voice, instruct = cast_for_engine(cfg, casting)
    assert voice == casting.voice
    assert instruct == casting.instruct

    cfg.tts.engine = "voxcpm2"
    voice, instruct = cast_for_engine(cfg, casting)
    assert voice == casting.voxcpm2_slot
    assert instruct == casting.voxcpm2_description

    cfg.tts.voice_mode = "clone"
    assert cast_for_engine(cfg, casting) == (None, None)


def test_stage5_persists_voice_cast_and_reuses_it(cfg, ctx):
    make_episode(ctx, ["甲", "乙"], speakers=["SPEAKER_00", "SPEAKER_01"])
    stage = TTSStage(engine=BatchMockEngine())
    stage.run(ctx)
    cast_path = ctx.work / "voice_cast.json"
    assert cast_path.exists()
    first = cast_path.read_text(encoding="utf-8")

    # 续跑：即使 S3 的性别变了也不重新分配音色（保证同一集音色一致）
    refs = SpeakerRefs.model_validate(json.loads((ctx.work / "speaker_refs.json").read_text()))
    refs.refs["SPEAKER_00"].gender_guess = "female"
    (ctx.work / "speaker_refs.json").write_text(refs.model_dump_json(), encoding="utf-8")

    for path in (ctx.work / "tts").glob("*.wav"):
        path.unlink()
    (ctx.work / "tts_manifest.jsonl").unlink(missing_ok=True)
    TTSStage(engine=BatchMockEngine()).run(ctx)
    assert cast_path.read_text(encoding="utf-8") == first


def test_probe_tts_modes_renders_each_route(cfg, ctx, monkeypatch):
    from podcast_dub.stages import s5_tts

    make_episode(ctx, ["甲", "乙"], speakers=["SPEAKER_00", "SPEAKER_01"])
    created: list[str] = []

    def factory(mode):
        created.append(mode)
        return MockEngine()

    runs = s5_tts.probe_tts_modes(
        ctx, modes=["native", "xvector"], turns_per_speaker=1, engine_factory=factory
    )
    assert created == ["native", "xvector"]
    assert [r.mode for r in runs] == ["native", "xvector"]
    for run in runs:
        assert run.files
        for path in run.files:
            assert path.exists()
            assert path.parent.name == run.mode
        assert run.elapsed_sec >= 0.0
