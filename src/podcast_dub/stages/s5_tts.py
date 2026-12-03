"""Stage 5：本地克隆合成 + 质检自愈 + JSONL 清单双写（SPEC Stage 5）。"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np

from ..config import Settings
from ..engines.qwen3_mlx_tts import Qwen3MlxTTSEngine
from ..interfaces.tts import TTSEngine
from ..models import SpeakerRefs, TTSChunkResult, TranslatedDocument, TranslatedTurn
from ..utils.io import atomic_write_json
from ..utils.media import (
    effective_speech_sec,
    longest_internal_silence_sec,
    read_wav_mono,
    rms_db,
)
from ..utils.memory import release_memory
from ..utils.progress import ProgressWriter
from .base import Stage, StageContext

log = logging.getLogger(__name__)


def qc_check(wav_path: Path, cfg: Settings) -> tuple[bool, list[str]]:
    audio, sr = read_wav_mono(wav_path)
    flags: list[str] = []
    if rms_db(audio) < cfg.tts.silence_rms_db:
        flags.append("silent")
    if effective_speech_sec(audio, sr, cfg.tts.silence_rms_db) < cfg.tts.min_effective_speech_sec:
        flags.append("too_short")
    if longest_internal_silence_sec(audio, sr, cfg.tts.silence_rms_db) > cfg.tts.max_internal_silence_sec:
        flags.append("long_silence")
    return (not flags), flags


def read_manifest_jsonl(path: Path) -> dict[int, TTSChunkResult]:
    """读取追加式清单；末尾半行丢弃（SPEC F9）。"""
    done: dict[int, TTSChunkResult] = {}
    if not path.exists():
        return done
    text = path.read_text(encoding="utf-8")
    lines = text.split("\n")
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            item = TTSChunkResult.model_validate(json.loads(line))
        except Exception:  # noqa: BLE001
            continue
        if item.qc_status in {"pass", "compressed"} and Path(item.wav_path).exists():
            done[item.turn_id] = item
    return done


class TTSStage(Stage):
    name = "s5_tts"

    def __init__(self, engine: TTSEngine | None = None):
        self._engine = engine

    def is_complete(self, ctx: StageContext) -> bool:
        manifest = ctx.work / "tts_manifest.json"
        return manifest.exists() and manifest.stat().st_size > 2

    # -- engine --------------------------------------------------------
    def engine(self, ctx: StageContext) -> TTSEngine:
        if self._engine is None:
            self._engine = Qwen3MlxTTSEngine(ctx.cfg)
        return self._engine

    # -- 单句闭环 ------------------------------------------------------
    def _synthesize_turn(
        self,
        ctx: StageContext,
        engine: TTSEngine,
        turn: TranslatedTurn,
        ref,
        attempts_offset: int = 0,
    ) -> TTSChunkResult:
        cfg = ctx.cfg
        out = ctx.work / "tts" / f"{turn.turn_id}.wav"
        out.parent.mkdir(parents=True, exist_ok=True)
        attempts = 0
        flags: list[str] = []
        last_result: TTSChunkResult | None = None
        while attempts <= cfg.tts.max_retries_per_segment:
            seed = cfg.tts.seed + attempts
            attempts += 1
            result = engine.synthesize(
                text=turn.tts_text,
                ref_audio_path=Path(ref.ref_audio_path),
                ref_text=ref.ref_text,
                out_wav_path=out,
                target_duration=turn.target_duration,
                seed=seed,
            )
            result.turn_id = turn.turn_id
            result.speaker = turn.speaker
            result.attempts = attempts + attempts_offset
            ok, qc_flags = qc_check(out, cfg)
            result.qc_flags = flags + qc_flags
            last_result = result
            if ok:
                result.qc_status = "pass" if attempts == 1 else "regen"
                return result
            flags = sorted(set(flags + ["speed_retry"]))
            log.warning("turn %d 质检失败 %s，换 seed 重试", turn.turn_id, qc_flags)
        if last_result is not None:
            last_result.qc_status = "failed"
            return last_result
        raise RuntimeError(f"turn {turn.turn_id} 合成失败")

    # -- run -----------------------------------------------------------
    def run(self, ctx: StageContext) -> dict:
        started = time.time()
        cfg = ctx.cfg
        doc = TranslatedDocument.model_validate(
            json.loads((ctx.work / "translated_zh.json").read_text(encoding="utf-8"))
        )
        refs = SpeakerRefs.model_validate(
            json.loads((ctx.work / "speaker_refs.json").read_text(encoding="utf-8"))
        ).refs
        jsonl = ctx.work / "tts_manifest.jsonl"
        done = read_manifest_jsonl(jsonl)
        engine = self.engine(ctx)
        progress = ProgressWriter(ctx.progress_path, "s5", total=len(doc.turns), interval=cfg.pipeline.heartbeat_sec)
        progress.done = len(done)
        if done:
            log.info("断点续跑：已完成 %d/%d 句", len(done), len(doc.turns))

        results: dict[int, TTSChunkResult] = dict(done)
        jsonl.parent.mkdir(parents=True, exist_ok=True)
        written = 0
        retries = 0
        with jsonl.open("a", encoding="utf-8") as fh:
            for turn in doc.turns:
                if turn.turn_id in results:
                    continue
                ref = refs.get(turn.speaker) or next(iter(refs.values()))
                result = self._synthesize_turn(ctx, engine, turn, ref)
                result.wav_path = str(ctx.work / "tts" / f"{turn.turn_id}.wav")
                results[turn.turn_id] = result
                retries += max(0, result.attempts - 1)
                fh.write(json.dumps(result.model_dump(mode="json"), ensure_ascii=False) + "\n")
                fh.flush()
                written += 1
                progress.tick(1, note=f"tts {turn.turn_id} {result.actual_duration:.2f}s")
                if len(results) % 25 == 0:
                    self._snapshot(ctx, results)
                if written % max(1, cfg.tts.cache_clear_interval) == 0:
                    release_memory()

        if hasattr(engine, "unload"):
            engine.unload()
        self._snapshot(ctx, results)
        rtf_values = [r.rtf for r in results.values() if r.rtf is not None]
        peaks = [r.peak_memory_mb for r in results.values() if r.peak_memory_mb is not None]
        words = sum(len(t.text_zh) for t in doc.turns)
        log.info("Stage5 完成：%d 句合成（新增 %d）", len(results), written)
        return {
            "elapsed_sec": round(time.time() - started, 2),
            "turns": len(results),
            "words": words,
            "retries": retries,
            "rtf_avg": round(sum(rtf_values) / len(rtf_values), 3) if rtf_values else None,
            "peak_mem_mb": round(max(peaks), 1) if peaks else None,
        }

    @staticmethod
    def _snapshot(ctx: StageContext, results: dict[int, TTSChunkResult]) -> None:
        from ..models import TTSManifest

        ordered = [results[k] for k in sorted(results)]
        atomic_write_json(ctx.work / "tts_manifest.json", TTSManifest(items=ordered))


def probe_tts(ctx: StageContext, turns_per_speaker: int = 3, engine: TTSEngine | None = None) -> list[Path]:
    """`dub probe-tts`：每位说话人渲染试听样音，不写清单、不做质检门禁（SPEC Stage 5 5.6）。"""
    doc = TranslatedDocument.model_validate(
        json.loads((ctx.work / "translated_zh.json").read_text(encoding="utf-8"))
    )
    refs = SpeakerRefs.model_validate(
        json.loads((ctx.work / "speaker_refs.json").read_text(encoding="utf-8"))
    ).refs
    out_dir = ctx.work / "probe"
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = engine or Qwen3MlxTTSEngine(ctx.cfg)
    produced: list[Path] = []
    for speaker, ref in refs.items():
        turns = sorted(
            [t for t in doc.turns if t.speaker == speaker], key=lambda t: len(t.text_zh), reverse=True
        )[:turns_per_speaker]
        for turn in turns:
            out = out_dir / f"{speaker}_{turn.turn_id}.wav"
            result = engine.synthesize(
                text=turn.tts_text,
                ref_audio_path=Path(ref.ref_audio_path),
                ref_text=ref.ref_text,
                out_wav_path=out,
                target_duration=turn.target_duration,
                seed=ctx.cfg.tts.seed,
            )
            log.info(
                "probe %s turn=%d %.2fs (rtf=%s) -> %s",
                speaker,
                turn.turn_id,
                result.actual_duration,
                result.rtf,
                out,
            )
            produced.append(out)
    if hasattr(engine, "unload"):
        engine.unload()
    return produced
