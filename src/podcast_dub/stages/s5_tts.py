"""Stage 5：本地克隆合成 + 质检自愈 + 清单双写（SPEC Stage 5）。

v0.3.3 提速：同一说话人批处理（`synthesize_batch`）+ 说话人级并行 worker 进程，
质检验收与断点续跑语义完全不变；音质指标写入 `work/tts_quality.json`。
"""

from __future__ import annotations

import json
import logging
import multiprocessing as mp
import os
import time
from pathlib import Path

from ..config import Settings
from ..engines.qwen3_mlx_tts import Qwen3MlxTTSEngine
from ..engines.tts_batch_runner import TurnJob, synthesize_group, wav_path_for, worker_main
from ..interfaces.tts import TTSEngine
from ..models import SpeakerRef, SpeakerRefs, TTSChunkResult, TranslatedDocument
from ..utils.io import atomic_write_json
from ..utils.media import (
    effective_speech_sec,
    longest_internal_silence_sec,
    read_wav_mono,
    rms_db,
)
from ..utils.memory import release_memory
from ..utils.progress import ProgressWriter
from ..utils.quality import evaluate_tts_quality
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
    for line in path.read_text(encoding="utf-8").split("\n"):
        line = line.strip()
        if not line:
            continue
        try:
            item = TTSChunkResult.model_validate(json.loads(line))
        except Exception:  # noqa: BLE001
            continue
        if item.qc_status in {"pass", "regen", "compressed"} and Path(item.wav_path).exists():
            done[item.turn_id] = item
    return done


def read_shard_lines(paths: list[Path]) -> list[TTSChunkResult]:
    """读取所有 shard（worker 产物）；损坏行丢弃。"""
    out: list[TTSChunkResult] = []
    for path in paths:
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").split("\n"):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(TTSChunkResult.model_validate(json.loads(line)))
            except Exception:  # noqa: BLE001
                continue
    return out


def group_by_speaker(turns, refs: dict[str, SpeakerRef]) -> dict[str, list[TurnJob]]:
    """按说话人分组；组内按文本长度升序（长度相近同批减少 padding 浪费）。"""
    groups: dict[str, list[TurnJob]] = {}
    fallback = next(iter(refs.values())).speaker_id if refs else ""
    for turn in turns:
        speaker = turn.speaker if turn.speaker in refs else fallback
        groups.setdefault(speaker, []).append(TurnJob.from_turn(turn))
    for jobs in groups.values():
        jobs.sort(key=lambda j: (len(j.text), j.turn_id))
    return groups


class TTSStage(Stage):
    name = "s5_tts"

    def __init__(self, engine: TTSEngine | None = None):
        self._engine = engine

    def is_complete(self, ctx: StageContext) -> bool:
        manifest = ctx.work / "tts_manifest.json"
        return manifest.exists() and manifest.stat().st_size > 2

    def engine(self, ctx: StageContext) -> TTSEngine:
        if self._engine is None:
            self._engine = Qwen3MlxTTSEngine(ctx.cfg)
        return self._engine

    # -- 串行（单进程）路径 --------------------------------------------
    def _run_inprocess(
        self,
        ctx: StageContext,
        groups: dict[str, list[TurnJob]],
        refs: dict[str, SpeakerRef],
        on_result,
        progress: ProgressWriter,
    ) -> int:
        cfg = ctx.cfg
        engine = self.engine(ctx)
        written = 0
        try:

            def note(result: TTSChunkResult) -> str:
                return f"tts {result.turn_id} {result.actual_duration:.2f}s"

            for speaker, jobs in groups.items():
                ref = refs[speaker]
                written += synthesize_group(
                    cfg,
                    engine,
                    ctx.work,
                    speaker,
                    Path(ref.ref_audio_path),
                    ref.ref_text,
                    jobs,
                    on_result,
                    progress_note=note,
                )
                progress.tick(0)
        finally:
            if hasattr(engine, "unload"):
                engine.unload()
        return written

    # -- 并行（多进程）路径 --------------------------------------------
    def _run_parallel(
        self,
        ctx: StageContext,
        groups: dict[str, list[TurnJob]],
        refs: dict[str, SpeakerRef],
        progress: ProgressWriter,
    ) -> tuple[int, dict[str, list[TurnJob]]]:
        """至多 `parallel_workers` 个 worker 并发；返回 (完成句数, 需串行补跑的分组)。"""
        cfg = ctx.cfg
        shard_dir = ctx.work / "tts_shards"
        shard_dir.mkdir(parents=True, exist_ok=True)
        mp_ctx = mp.get_context("spawn")
        cfg_dump = cfg.model_dump()
        workers = max(1, int(cfg.tts.parallel_workers))
        stall_limit = float(cfg.tts.worker_stall_timeout_sec)

        queue = list(groups.items())
        running: list[dict] = []
        finished: dict[str, list[TurnJob]] = {}
        completed_ids: set[int] = set()

        def spawn(speaker: str, jobs: list[TurnJob]) -> dict:
            ref = refs[speaker]
            shard = shard_dir / f"{speaker}.jsonl"
            payload = {
                "cfg": cfg_dump,
                "work": str(ctx.work),
                "shard": str(shard),
                "speaker": speaker,
                "ref_audio_path": str(ref.ref_audio_path),
                "ref_text": ref.ref_text,
                "jobs": [job.to_dict() for job in jobs],
            }
            proc = mp_ctx.Process(target=worker_main, args=(payload,), daemon=False)
            proc.start()
            log.info("worker 已启动：%s（%d 句，pid=%s）", speaker, len(jobs), proc.pid)
            return {
                "proc": proc,
                "speaker": speaker,
                "jobs": jobs,
                "shard": shard,
                "count": 0,
                "last_at": time.time(),
            }

        try:
            while queue or running:
                while queue and len(running) < workers:
                    speaker, jobs = queue.pop(0)
                    running.append(spawn(speaker, jobs))

                time.sleep(1.0)
                now = time.time()
                still_running = []
                for item in running:
                    done_now = len(read_shard_lines([item["shard"]]))
                    if done_now > item["count"]:
                        progress.tick(done_now - item["count"])
                        item["count"] = done_now
                        item["last_at"] = now
                    if item["proc"].is_alive():
                        if now - item["last_at"] > stall_limit:
                            log.error(
                                "worker %s 超过 %.0fs 无新产物，判定卡死并终止",
                                item["speaker"],
                                stall_limit,
                            )
                            item["proc"].terminate()
                        still_running.append(item)
                        continue
                    # 进程已退出：统计完成情况
                    item["proc"].join(timeout=30)
                    items = read_shard_lines([item["shard"]])
                    ok_ids = {r.turn_id for r in items if r.qc_status != "failed"}
                    completed_ids |= ok_ids
                    remaining = [job for job in item["jobs"] if job.turn_id not in ok_ids]
                    if remaining:
                        log.warning(
                            "worker %s 仍有 %d 句未完成（退出码 %s），转串行补跑",
                            item["speaker"],
                            len(remaining),
                            item["proc"].exitcode,
                        )
                        finished[item["speaker"]] = remaining
                running = still_running
                if progress.path is not None and now - progress.last_write >= cfg.pipeline.heartbeat_sec:
                    progress.force()
        except KeyboardInterrupt:
            for item in running:
                item["proc"].terminate()
            raise

        return len(completed_ids), finished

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
        progress = ProgressWriter(
            ctx.progress_path, "s5", total=len(doc.turns), interval=cfg.pipeline.heartbeat_sec
        )
        progress.done = len(done)
        if done:
            log.info("断点续跑：已完成 %d/%d 句", len(done), len(doc.turns))

        pending = [t for t in doc.turns if t.turn_id not in done]
        groups = group_by_speaker(pending, refs) if pending else {}
        workers = max(1, int(cfg.tts.parallel_workers))
        # 注入引擎（测试 / probe）或显式禁用多进程时一律走单进程，避免测试里加载真模型
        mp_disabled = bool(os.environ.get("PODCASTDUB_DISABLE_MP")) or self._engine is not None
        parallel = workers > 1 and len(groups) > 1 and not mp_disabled
        log.info(
            "S5 计划：待合成 %d 句 / %d 个说话人；batch_size=%d，并行 workers=%d（%s）",
            len(pending),
            len(groups),
            cfg.tts.batch_size,
            min(workers, max(1, len(groups))),
            "多进程" if parallel else "单进程",
        )

        jsonl.parent.mkdir(parents=True, exist_ok=True)
        shard_paths: list[Path] = []
        leftover: dict[str, list[TurnJob]] = {}
        written = 0
        with jsonl.open("a", encoding="utf-8") as fh:

            def on_result(result: TTSChunkResult) -> None:
                fh.write(json.dumps(result.model_dump(mode="json"), ensure_ascii=False) + "\n")
                fh.flush()
                progress.tick(1)

            if pending:
                if parallel:
                    shard_paths = [ctx.work / "tts_shards" / f"{spk}.jsonl" for spk in groups]
                    try:
                        completed, leftover = self._run_parallel(ctx, groups, refs, progress)
                        written += completed
                    except Exception as exc:  # noqa: BLE001
                        log.warning("多进程合成失败（%s），退回单进程", str(exc)[:200])
                        leftover = groups
                    # 合并 worker 产物进主清单（即使并行调度异常也先收下已完成的部分）
                    merged = read_shard_lines(shard_paths)
                    for item in merged:
                        fh.write(json.dumps(item.model_dump(mode="json"), ensure_ascii=False) + "\n")
                    fh.flush()
                    ok_ids = {r.turn_id for r in merged if r.qc_status != "failed"}
                    if ok_ids:
                        leftover = {
                            speaker: [job for job in jobs if job.turn_id not in ok_ids]
                            for speaker, jobs in leftover.items()
                        }
                        leftover = {k: v for k, v in leftover.items() if v}
                    if merged and not leftover:
                        progress.force()
                else:
                    leftover = groups

                if leftover:
                    written += self._run_inprocess(ctx, leftover, refs, on_result, progress)

        self._merge_manifest(ctx, done, jsonl, shard_paths)
        self._snapshot(ctx, read_manifest_all(ctx.work / "tts_manifest.jsonl"))

        results = read_manifest_all(ctx.work / "tts_manifest.jsonl")
        mode = f"batch{cfg.tts.batch_size}" if cfg.tts.batch_size > 1 else "single"
        if parallel:
            mode += f"+parallel{min(workers, max(1, len(groups)))}"
        quality = evaluate_tts_quality(
            ctx.work, cfg, {r.turn_id: r for r in results.values()}, refs, mode=mode
        )

        rtf_values = [r.rtf for r in results.values() if r.rtf is not None]
        peaks = [r.peak_memory_mb for r in results.values() if r.peak_memory_mb is not None]
        failed = [r.turn_id for r in results.values() if r.qc_status == "failed"]
        words = sum(len(t.text_zh) for t in doc.turns)
        elapsed = time.time() - started
        log.info(
            "Stage5 完成：%d 句（新增 %d，失败 %d），耗时 %.0fs",
            len(results),
            written,
            len(failed),
            elapsed,
        )
        metrics = {
            "elapsed_sec": round(elapsed, 2),
            "turns": len(results),
            "words": words,
            "retries": sum(max(0, r.attempts - 1) for r in results.values()),
            "failed": len(failed),
            "batch_size": cfg.tts.batch_size,
            "workers": min(workers, max(1, len(groups))) if parallel else 1,
            "rtf_avg": round(sum(rtf_values) / len(rtf_values), 3) if rtf_values else None,
            "peak_mem_mb": round(max(peaks), 1) if peaks else None,
        }
        if quality:
            metrics["quality"] = quality
        return metrics

    # -- 合并 ----------------------------------------------------------
    def _merge_manifest(
        self,
        ctx: StageContext,
        done: dict[int, TTSChunkResult],
        jsonl: Path,
        shard_paths: list[Path],
    ) -> None:
        """把主清单 + worker shard 合并去重（turn_id 末次为准）后原子重写。"""
        merged: dict[int, TTSChunkResult] = dict(read_manifest_all(jsonl))
        for item in read_shard_lines(shard_paths):
            merged[item.turn_id] = item
        for turn_id, item in done.items():
            merged.setdefault(turn_id, item)
        ordered = [merged[k] for k in sorted(merged)]
        tmp = jsonl.with_suffix(".jsonl.tmp")
        tmp.write_text(
            "".join(json.dumps(r.model_dump(mode="json"), ensure_ascii=False) + "\n" for r in ordered),
            encoding="utf-8",
        )
        tmp.replace(jsonl)
        for path in shard_paths:
            path.unlink(missing_ok=True)
        shard_dir = ctx.work / "tts_shards"
        if shard_dir.is_dir() and not any(shard_dir.iterdir()):
            shard_dir.rmdir()

    @staticmethod
    def _snapshot(ctx: StageContext, results: dict[int, TTSChunkResult]) -> None:
        from ..models import TTSManifest

        ordered = [results[k] for k in sorted(results)]
        atomic_write_json(ctx.work / "tts_manifest.json", TTSManifest(items=ordered))


def read_manifest_all(path: Path) -> dict[int, TTSChunkResult]:
    """读取主清单全部条目（含 failed），后写覆盖先写。"""
    out: dict[int, TTSChunkResult] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").split("\n"):
        line = line.strip()
        if not line:
            continue
        try:
            item = TTSChunkResult.model_validate(json.loads(line))
        except Exception:  # noqa: BLE001
            continue
        out[item.turn_id] = item
    return out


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
