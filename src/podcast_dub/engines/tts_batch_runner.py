"""S5 合成执行器：分组批处理 + 逐句兜底 + 说话人级 worker 进程（SPEC Stage 5）。

设计要点（v0.3.3 提速）：
- 同一说话人的句子共用参考音，因此可以走 `synthesize_batch`（一次前向 N 句）；
- 批内某句质检失败 → 只对该句换 seed 逐句重试；
- 批处理整体抛错 → 该批退化为逐句（`batch_fallback_to_single`）；
- 并行只按说话人分片，每个 worker 独占一份模型，产物写各自的 shard 文件。
"""

from __future__ import annotations

import json
import logging
import inspect
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

from ..config import Settings
from ..interfaces.tts import TTSItem
from ..models import TTSChunkResult
from . import create_tts_engine
from .qwen3_mlx_tts import max_tokens_for

log = logging.getLogger(__name__)

_ACCEPTS_CACHE: dict[tuple[type, str], bool] = {}


def engine_accepts(engine, name: str) -> bool:
    """引擎的 `synthesize` 是否接受某个可选关键字（voice / instruct）。

    v0.4.0 新增了 `voice`/`instruct`，但旧引擎（包括所有测试里的 MockEngine）
    并不声明它们——调用层在这里按签名探测，避免一刀切地多传参数把旧引擎打崩。
    """
    key = (type(engine), name)
    if key not in _ACCEPTS_CACHE:
        try:
            params = inspect.signature(engine.synthesize).parameters
            accepts = name in params or any(
                p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
        except (TypeError, ValueError):  # pragma: no cover - C 扩展/无法反射
            accepts = True
        _ACCEPTS_CACHE[key] = accepts
    return _ACCEPTS_CACHE[key]


def call_synthesize(
    engine,
    *,
    voice: str | None = None,
    instruct: str | None = None,
    **kwargs,
) -> TTSChunkResult:
    """统一入口：只在非空且引擎支持时传 `voice`/`instruct`。"""
    if voice is not None and engine_accepts(engine, "voice"):
        kwargs["voice"] = voice
    if instruct is not None and engine_accepts(engine, "instruct"):
        kwargs["instruct"] = instruct
    return engine.synthesize(**kwargs)


@dataclass(frozen=True)
class TurnJob:
    """一句话的合成任务（跨进程传输，因此只放可 JSON 化的字段）。"""

    turn_id: int
    text: str
    target_duration: float

    @classmethod
    def from_turn(cls, turn) -> "TurnJob":
        return cls(turn_id=int(turn.turn_id), text=str(turn.tts_text), target_duration=float(turn.target_duration))

    def to_dict(self) -> dict:
        return {"turn_id": self.turn_id, "text": self.text, "target_duration": self.target_duration}

    @classmethod
    def from_dict(cls, raw: dict) -> "TurnJob":
        return cls(turn_id=int(raw["turn_id"]), text=str(raw["text"]), target_duration=float(raw["target_duration"]))


OnResult = Callable[[TTSChunkResult], None]


def chunked(items: Sequence[TurnJob], size: int) -> Iterable[list[TurnJob]]:
    size = max(1, int(size))
    for start in range(0, len(items), size):
        yield list(items[start : start + size])


def wav_path_for(work: Path, turn_id: int) -> Path:
    return work / "tts" / f"{turn_id}.wav"


def _stamp(
    result: TTSChunkResult,
    job: TurnJob,
    speaker: str,
    work: Path,
    attempts: int,
) -> TTSChunkResult:
    out = wav_path_for(work, job.turn_id)
    result.turn_id = job.turn_id
    result.speaker = speaker
    result.wav_path = str(out)
    result.target_duration = job.target_duration
    result.attempts = attempts
    return result


def _single(
    engine,
    cfg: Settings,
    job: TurnJob,
    speaker: str,
    ref_audio_path: Path,
    ref_text: str,
    work: Path,
    attempts_offset: int = 0,
    voice: str | None = None,
    instruct: str | None = None,
) -> tuple[TTSChunkResult, list[str]]:
    """单句合成（含换 seed 重试），返回最终结果与累计 flags。"""
    from ..stages.s5_tts import qc_check  # 避免循环导入

    flags: list[str] = []
    attempts = 0
    last: TTSChunkResult | None = None
    while attempts <= cfg.tts.max_retries_per_segment:
        seed = cfg.tts.seed + attempts_offset + attempts
        attempts += 1
        result = call_synthesize(
            engine,
            text=job.text,
            ref_audio_path=ref_audio_path,
            ref_text=ref_text,
            out_wav_path=wav_path_for(work, job.turn_id),
            target_duration=job.target_duration,
            seed=seed,
            voice=voice,
            instruct=instruct,
        )
        _stamp(result, job, speaker, work, attempts + attempts_offset)
        ok, qc_flags = qc_check(wav_path_for(work, job.turn_id), cfg)
        result.qc_flags = flags + qc_flags
        last = result
        if ok:
            result.qc_status = "pass" if attempts + attempts_offset == 1 else "regen"
            return result, result.qc_flags
        flags = sorted(set(flags + ["speed_retry"]))
        log.warning("turn %d 质检失败 %s，换 seed 重试", job.turn_id, qc_flags)
    assert last is not None
    last.qc_status = "failed"
    return last, last.qc_flags


def _qc_batch(cfg: Settings, job: TurnJob, result: TTSChunkResult, speaker: str, work: Path) -> TTSChunkResult:
    from ..stages.s5_tts import qc_check

    _stamp(result, job, speaker, work, 1)
    ok, qc_flags = qc_check(wav_path_for(work, job.turn_id), cfg)
    result.qc_flags = qc_flags
    result.qc_status = "pass" if ok else "failed"
    return result


def synthesize_group(
    cfg: Settings,
    engine,
    work: Path,
    speaker: str,
    ref_audio_path: Path,
    ref_text: str,
    jobs: Sequence[TurnJob],
    on_result: OnResult,
    *,
    progress_note: Callable[[TTSChunkResult], str] | None = None,
    voice: str | None = None,
    instruct: str | None = None,
) -> int:
    """按批合成一个说话人的全部句子；返回实际新增句数。"""
    # 引擎声明 supports_batch=False（如 clone+xvector、VoxCPM2）时一律逐句
    supports_batch = (
        hasattr(engine, "synthesize_batch")
        and int(cfg.tts.batch_size) > 1
        and getattr(engine, "supports_batch", True)
    )
    written = 0
    for batch in chunked(jobs, cfg.tts.batch_size if supports_batch else 1):
        results: list[TTSChunkResult] = []
        if supports_batch and len(batch) > 1:
            items = [
                TTSItem(
                    turn_id=job.turn_id,
                    text=job.text,
                    ref_audio_path=ref_audio_path,
                    ref_text=ref_text,
                    out_wav_path=wav_path_for(work, job.turn_id),
                    target_duration=job.target_duration,
                    seed=cfg.tts.seed,
                    voice=voice,
                    instruct=instruct,
                )
                for job in batch
            ]
            try:
                raw = list(engine.synthesize_batch(items))
                if len(raw) != len(batch):
                    raise RuntimeError(f"批处理返回 {len(raw)} 条，期望 {len(batch)} 条")
                results = [_qc_batch(cfg, job, res, speaker, work) for job, res in zip(batch, raw)]
            except Exception as exc:  # noqa: BLE001
                if not cfg.tts.batch_fallback_to_single:
                    raise
                log.warning("批处理失败（%s），该批 %d 句退化为逐句", str(exc)[:160], len(batch))
                results = []
        if not results:
            results = [
                _single(
                    engine,
                    cfg,
                    job,
                    speaker,
                    ref_audio_path,
                    ref_text,
                    work,
                    voice=voice,
                    instruct=instruct,
                )[0]
                for job in batch
            ]

        for job, result in zip(batch, results):
            if result.qc_status == "failed":
                # 批内个别句质检失败：单句换 seed 重试，不必整批重跑
                result, _ = _single(
                    engine,
                    cfg,
                    job,
                    speaker,
                    ref_audio_path,
                    ref_text,
                    work,
                    attempts_offset=1,
                    voice=voice,
                    instruct=instruct,
                )
            on_result(result)
            if progress_note is not None:
                log.info("%s", progress_note(result))
            written += 1
    return written


# ---------------------------------------------------------------------------
# 进程入口（multiprocessing spawn 必须是模块级函数）
# ---------------------------------------------------------------------------
def worker_main(payload: dict) -> None:  # pragma: no cover - 真机路径
    """子进程：加载自己的模型，合成一个说话人的分片，逐句 append 到 shard。"""
    from ..config import Settings as _Settings

    cfg = _Settings.model_validate(payload["cfg"])
    work = Path(payload["work"])
    shard = Path(payload["shard"])
    speaker = payload["speaker"]
    ref_audio_path = Path(payload["ref_audio_path"])
    ref_text = payload["ref_text"]
    voice = payload.get("voice")
    instruct = payload.get("instruct")
    jobs = [TurnJob.from_dict(raw) for raw in payload["jobs"]]

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    engine = create_tts_engine(cfg, work_dir=work)
    (work / "tts").mkdir(parents=True, exist_ok=True)
    shard.parent.mkdir(parents=True, exist_ok=True)
    with shard.open("a", encoding="utf-8") as fh:

        def on_result(result: TTSChunkResult) -> None:
            fh.write(json.dumps(result.model_dump(mode="json"), ensure_ascii=False) + "\n")
            fh.flush()

        try:
            synthesize_group(
                cfg,
                engine,
                work,
                speaker,
                ref_audio_path,
                ref_text,
                jobs,
                on_result,
                progress_note=lambda r: f"[{speaker}] tts {r.turn_id} {r.actual_duration:.2f}s",
                voice=voice,
                instruct=instruct,
            )
        finally:
            engine.unload()


__all__ = [
    "TurnJob",
    "call_synthesize",
    "chunked",
    "engine_accepts",
    "max_tokens_for",
    "synthesize_group",
    "wav_path_for",
    "worker_main",
]
