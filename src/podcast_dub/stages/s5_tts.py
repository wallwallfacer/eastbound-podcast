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
from dataclasses import dataclass
from pathlib import Path

from ..config import Settings
from ..engines import create_tts_engine
from ..engines.tts_batch_runner import (
    TurnJob,
    call_synthesize,
    synthesize_group,
    wav_path_for,
    worker_main,
)
from ..interfaces.tts import TTSEngine
from ..models import (
    SpeakerRef,
    SpeakerRefs,
    TranslatedDocument,
    TTSChunkResult,
    VoiceCast,
    VoiceCasting,
)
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
    orphaned: set[str] = set()
    for turn in turns:
        speaker = turn.speaker if turn.speaker in refs else fallback
        if speaker != turn.speaker:
            orphaned.add(turn.speaker)
        groups.setdefault(speaker, []).append(TurnJob.from_turn(turn))
    if orphaned:
        # 没有参考音的说话人（S3 丢弃或人数变化）会借用第一个说话人的音色，必须留痕
        log.warning(
            "%s 没有参考音（S3 未产出），这些句子会借用 %s 的音色",
            "、".join(sorted(orphaned)),
            fallback,
        )
    for jobs in groups.values():
        jobs.sort(key=lambda j: (len(j.text), j.turn_id))
    return groups


# --------------------------------------------------------------------------
# 自动配音决策（v0.4.0）
# --------------------------------------------------------------------------
def effective_voice_mode(cfg: Settings, refs: dict[str, SpeakerRef]) -> str:
    """clone 路线必须有参考音；参考音缺失时退回 native，避免 Base 模型无 ref 空跑。"""
    if cfg.tts.voice_mode == "clone" and not refs:
        return "native"
    return cfg.tts.voice_mode


def _voice_pool(cfg: Settings, gender: str) -> list[tuple[str, str]]:
    """返回 [(qwen3 voice, voxcpm2 slot)]；unknown 默认当 male（科技播客以男声居多）。"""
    t = cfg.tts
    male = [(v, f"male_{i + 1}") for i, v in enumerate(t.native_male_voices)]
    female = [(v, f"female_{i + 1}") for i, v in enumerate(t.native_female_voices)]
    if gender == "female":
        return female + male
    return male + female


def _slot_for_voice(cfg: Settings, voice: str) -> str | None:
    """手动指定的音色 -> VoxCPM2 槽位（让两套引擎共享同一个多人分配结果）。"""
    for gender in ("male", "female"):
        for voice_option, slot in _voice_pool(cfg, gender):
            if voice_option == voice:
                return slot
    return None


def resolve_speaker_cast(cfg: Settings, refs: dict[str, SpeakerRef]) -> dict[str, VoiceCasting]:
    """按性别/音高为每位说话人分配不重复的音色（native 模式完全不需要参考音）。"""
    t = cfg.tts
    used_voices: set[str] = set()
    used_slots: set[str] = set()
    cast: dict[str, VoiceCasting] = {}

    # 先把手动指定的音色/槽位占位，避免自动分配重复占用
    for voice in (t.speaker_voices or {}).values():
        used_voices.add(voice)
        slot = _slot_for_voice(cfg, voice)
        if slot:
            used_slots.add(slot)

    for speaker in sorted(refs):
        ref = refs[speaker]
        gender = ref.gender_guess if ref.gender_guess in {"male", "female"} else "unknown"
        instruct = (t.speaker_instruct_overrides or {}).get(speaker, t.speaker_instruct)
        manual = (t.speaker_voices or {}).get(speaker)
        if manual:
            slot = _slot_for_voice(cfg, manual) or f"custom_{len(used_slots) + 1}"
            used_slots.add(slot)
            cast[speaker] = VoiceCasting(
                speaker_id=speaker,
                gender=gender,  # type: ignore[arg-type]
                voice=manual,
                instruct=instruct,
                voxcpm2_slot=slot,
                voxcpm2_description=(t.voxcpm2_voice_descriptions or {}).get(
                    slot, next(iter((t.voxcpm2_voice_descriptions or {}).values()), None)
                ),
                source="manual",
            )
            continue

        picked: tuple[str, str] | None = None
        for voice, slot in _voice_pool(cfg, gender):
            if voice in used_voices or slot in used_slots:
                continue
            picked = (voice, slot)
            break
        if picked is None:
            # 音色池用尽：循环复用（极端多说话人场景），仍保证尽量不撞
            pool = _voice_pool(cfg, gender)
            picked = pool[len(cast) % len(pool)] if pool else (None, None)
        voice, slot = picked
        if voice:
            used_voices.add(voice)
        if slot:
            used_slots.add(slot)
        cast[speaker] = VoiceCasting(
            speaker_id=speaker,
            gender=gender,  # type: ignore[arg-type]
            voice=voice,
            instruct=instruct,
            voxcpm2_slot=slot,
            voxcpm2_description=(t.voxcpm2_voice_descriptions or {}).get(slot),
            source="auto",
        )
    return cast


def cast_for_engine(cfg: Settings, casting: VoiceCasting | None) -> tuple[str | None, str | None]:
    """按当前引擎/模式取出该说话人应传的 (voice, instruct)。clone 模式两者都不需要。"""
    if casting is None or cfg.tts.voice_mode == "clone":
        return None, None
    if cfg.tts.engine == "voxcpm2":
        return casting.voxcpm2_slot, casting.voxcpm2_description
    return casting.voice, casting.instruct


def _cast_fingerprint(cfg: Settings) -> tuple[str, str]:
    return cfg.tts.engine, cfg.tts.voice_mode


def load_voice_cast(ctx: StageContext, refs: dict[str, SpeakerRef]) -> dict[str, VoiceCasting]:
    """读取 `work/voice_cast.json`；缺失或引擎/模式变了才重新决策（保证续跑音色一致）。"""
    path = ctx.work / "voice_cast.json"
    engine, voice_mode = _cast_fingerprint(ctx.cfg)
    if path.exists():
        try:
            saved = VoiceCast.model_validate(json.loads(path.read_text(encoding="utf-8")))
            if saved.engine == engine and saved.voice_mode == voice_mode and set(saved.cast) >= set(refs):
                return {k: v for k, v in saved.cast.items() if k in refs}
            log.info("voice_cast.json 引擎/模式不匹配（%s/%s），重新分配音色", engine, voice_mode)
        except Exception as exc:  # noqa: BLE001
            log.warning("voice_cast.json 解析失败（%s），重新分配", str(exc)[:120])
    cast = resolve_speaker_cast(ctx.cfg, refs)
    atomic_write_json(path, VoiceCast(engine=engine, voice_mode=voice_mode, cast=cast))
    log.info(
        "配音决策：%s",
        ", ".join(f"{k}->{v.voice or v.voxcpm2_slot}({v.gender})" for k, v in cast.items()),
    )
    return cast


class TTSStage(Stage):
    name = "s5_tts"

    def __init__(self, engine: TTSEngine | None = None):
        self._engine = engine

    def is_complete(self, ctx: StageContext) -> bool:
        manifest = ctx.work / "tts_manifest.json"
        return manifest.exists() and manifest.stat().st_size > 2

    def engine(self, ctx: StageContext) -> TTSEngine:
        if self._engine is None:
            self._engine = create_tts_engine(ctx.cfg, work_dir=ctx.work)
        return self._engine

    # -- 串行（单进程）路径 --------------------------------------------
    def _run_inprocess(
        self,
        ctx: StageContext,
        groups: dict[str, list[TurnJob]],
        refs: dict[str, SpeakerRef],
        on_result,
        progress: ProgressWriter,
        cast: dict[str, VoiceCasting] | None = None,
    ) -> int:
        cfg = ctx.cfg
        engine = self.engine(ctx)
        cast = cast or {}
        written = 0
        try:

            def note(result: TTSChunkResult) -> str:
                return f"tts {result.turn_id} {result.actual_duration:.2f}s"

            for speaker, jobs in groups.items():
                ref = refs[speaker]
                voice, instruct = cast_for_engine(cfg, cast.get(speaker))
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
                    voice=voice,
                    instruct=instruct,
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
        cast: dict[str, VoiceCasting] | None = None,
    ) -> tuple[int, dict[str, list[TurnJob]]]:
        """至多 `parallel_workers` 个 worker 并发；返回 (完成句数, 需串行补跑的分组)。"""
        cfg = ctx.cfg
        cast = cast or {}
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
            voice, instruct = cast_for_engine(cfg, cast.get(speaker))
            payload = {
                "cfg": cfg_dump,
                "work": str(ctx.work),
                "shard": str(shard),
                "speaker": speaker,
                "ref_audio_path": str(ref.ref_audio_path),
                "ref_text": ref.ref_text,
                "voice": voice,
                "instruct": instruct,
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
        mode = effective_voice_mode(cfg, refs)
        if mode != cfg.tts.voice_mode:
            log.warning(
                "voice_mode=%s 但 speaker_refs.json 没有参考音，本次退回 %s 内置音色",
                cfg.tts.voice_mode,
                mode,
            )
            cfg.tts.voice_mode = mode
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
        cast = load_voice_cast(ctx, refs)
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
                        completed, leftover = self._run_parallel(ctx, groups, refs, progress, cast)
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
                    written += self._run_inprocess(ctx, leftover, refs, on_result, progress, cast)

        self._merge_manifest(ctx, done, jsonl, shard_paths)

        results = read_manifest_all(ctx.work / "tts_manifest.jsonl")
        mode = f"batch{cfg.tts.batch_size}" if cfg.tts.batch_size > 1 else "single"
        if parallel:
            mode += f"+parallel{min(workers, max(1, len(groups)))}"
        quality = evaluate_tts_quality(
            ctx.work,
            cfg,
            {r.turn_id: r for r in results.values()},
            refs,
            mode=mode,
            native=cfg.tts.voice_mode == "native",
        )
        # 质检会给抽中的句子写回 speaker_similarity / f0_median，必须在质检之后落盘，
        # 否则「哪几句相似度低」永远查不到（只能看到汇总里的 sim_low 计数）
        self._snapshot(ctx, results)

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
            "engine": cfg.tts.engine,
            "voice_mode": cfg.tts.voice_mode,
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
    out_dir = ctx.work / "probe"
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = engine or create_tts_engine(ctx.cfg, work_dir=ctx.work)
    return _probe_into(ctx, out_dir, turns_per_speaker, engine, ctx.cfg)


# `--modes` 到引擎参数的映射：同一批句子走不同路线，方便盲听 A/B
PROBE_MODES: dict[str, dict[str, str]] = {
    "native": {"engine": "qwen3_mlx", "voice_mode": "native"},
    "xvector": {"engine": "qwen3_mlx", "voice_mode": "clone", "clone_mode": "xvector"},
    "icl": {"engine": "qwen3_mlx", "voice_mode": "clone", "clone_mode": "icl"},
    "voxcpm2": {"engine": "voxcpm2", "voice_mode": "native"},
    "voxcpm2-clone": {"engine": "voxcpm2", "voice_mode": "clone"},
}


@dataclass
class ProbeRun:
    """一条路线的试听结果（CLI 用它打印对比表）。"""

    mode: str
    files: list[Path]
    elapsed_sec: float
    audio_sec: float = 0.0
    load_sec: float = 0.0
    rtf_avg: float | None = None


def probe_config(cfg: Settings, mode: str) -> Settings:
    """派生一份只用于 probe 的配置副本（不改全局配置）。"""
    if mode not in PROBE_MODES:
        raise ValueError(f"未知的 probe 模式：{mode}（可选：{', '.join(PROBE_MODES)}）")
    spec = PROBE_MODES[mode]
    probe_cfg = cfg.model_copy(deep=True)
    probe_cfg.tts.engine = spec["engine"]  # type: ignore[assignment]
    probe_cfg.tts.voice_mode = spec["voice_mode"]  # type: ignore[assignment]
    if "clone_mode" in spec:
        probe_cfg.tts.clone_mode = spec["clone_mode"]  # type: ignore[assignment]
    return probe_cfg


def engine_for_mode(cfg: Settings, mode: str, work_dir: Path | None = None) -> TTSEngine:
    probe_cfg = probe_config(cfg, mode)
    return create_tts_engine(probe_cfg, work_dir=work_dir or cfg.workspace)


def probe_tts_modes(
    ctx: StageContext,
    modes: list[str] | None = None,
    turns_per_speaker: int = 3,
    engine_factory=None,
) -> list[ProbeRun]:
    """`dub probe-tts --modes native,xvector,voxcpm2`：每条路线各自渲染一组样音。

    计时只算合成（模型加载/下载单独预热，不计入），否则首次下载权重会把
    RTF 拉到 10 以上，A/B 对比就没意义了。
    """
    modes = modes or ["native"]
    runs: list[ProbeRun] = []
    for mode in modes:
        probe_cfg = probe_config(ctx.cfg, mode) if mode in PROBE_MODES else ctx.cfg
        engine = (
            engine_factory(mode)
            if engine_factory is not None
            else engine_for_mode(ctx.cfg, mode, work_dir=ctx.work)
        )
        out_dir = ctx.work / "probe" / mode
        out_dir.mkdir(parents=True, exist_ok=True)
        load_started = time.time()
        if hasattr(engine, "load"):
            engine.load()  # 预热：下载/加载模型不计入合成耗时
        load_sec = round(time.time() - load_started, 2)
        started = time.time()
        files = _probe_into(ctx, out_dir, turns_per_speaker, engine, probe_cfg)
        elapsed = round(time.time() - started, 2)
        audio_sec = _total_audio_sec(files)
        log.info(
            "probe %s：合成 %.1fs 音频耗时 %.1fs（模型加载 %.1fs）",
            mode,
            audio_sec,
            elapsed,
            load_sec,
        )
        runs.append(
            ProbeRun(
                mode=mode,
                files=files,
                elapsed_sec=elapsed,
                audio_sec=round(audio_sec, 2),
                load_sec=load_sec,
                rtf_avg=round(elapsed / audio_sec, 2) if audio_sec > 0 else None,
            )
        )
    return runs


def _total_audio_sec(files: list[Path]) -> float:
    total = 0.0
    for path in files:
        try:
            audio, sr = read_wav_mono(path)
        except Exception:  # noqa: BLE001
            continue
        total += float(len(audio) / sr) if sr else 0.0
    return total


def _probe_into(
    ctx: StageContext,
    out_dir: Path,
    turns_per_speaker: int,
    engine: TTSEngine,
    probe_cfg: Settings,
) -> list[Path]:
    doc = TranslatedDocument.model_validate(
        json.loads((ctx.work / "translated_zh.json").read_text(encoding="utf-8"))
    )
    refs = SpeakerRefs.model_validate(
        json.loads((ctx.work / "speaker_refs.json").read_text(encoding="utf-8"))
    ).refs
    # probe 时按该引擎/模式自行决策音色（不写 voice_cast.json，避免污染正式清单）
    cast = resolve_speaker_cast(probe_cfg, refs)
    produced: list[Path] = []
    for speaker, ref in refs.items():
        turns = sorted(
            [t for t in doc.turns if t.speaker == speaker], key=lambda t: len(t.text_zh), reverse=True
        )[:turns_per_speaker]
        voice, instruct = cast_for_engine(probe_cfg, cast.get(speaker))
        for turn in turns:
            out = out_dir / f"{speaker}_{turn.turn_id}.wav"
            result = call_synthesize(
                engine,
                text=turn.tts_text,
                ref_audio_path=Path(ref.ref_audio_path),
                ref_text=ref.ref_text,
                out_wav_path=out,
                target_duration=turn.target_duration,
                seed=probe_cfg.tts.seed,
                voice=voice,
                instruct=instruct,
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
