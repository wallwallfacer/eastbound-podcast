"""Stage 2：人声分离 + 转写 + 分块说话人分离（SPEC Stage 2）。"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import Glossary, Settings
from ..models import DiarizedTranscript, RawSegment
from ..utils.captions import (
    caption_stats,
    captions_usable,
    find_caption_file,
    load_words,
    resplit_on_punctuation,
    words_to_segments,
)
from ..utils.io import atomic_write_json, parse_section
from ..utils.media import (
    decode_audio,
    effective_speech_sec,
    estimate_noise_floor_db,
    extract_wav,
    read_wav_mono,
    read_wav_sample,
    resample_audio,
)
from ..utils.memory import release_memory
from ..utils.progress import ProgressWriter
from .base import Stage, StageContext

log = logging.getLogger(__name__)

# 字幕语义质检：过半批次被 LLM 判为不可用 -> 整集回退 Whisper
QUALITY_VETO_RATIO = 0.5
CAPTION_STATS_KEYS = (
    "segments",
    "words",
    "coverage_ratio",
    "wpm",
    "punct_ratio",
    "latin_ratio",
    "mean_seg_sec",
)


@contextmanager
def legacy_torch_load():
    """torch>=2.6 默认 weights_only=True，pyannote 3.x 的 ckpt 需要关闭该默认值。"""
    import torch

    original = torch.load

    def patched(*args, **kwargs):
        kwargs["weights_only"] = False  # Lightning 会显式传 weights_only=None
        return original(*args, **kwargs)

    torch.load = patched  # type: ignore[assignment]
    try:
        yield
    finally:
        torch.load = original  # type: ignore[assignment]


# --------------------------------------------------------------------------
# 纯函数
# --------------------------------------------------------------------------
@dataclass
class Turn:
    start: float
    end: float
    local_speaker: str = ""

    def to_json(self) -> dict:
        return {"start": round(self.start, 3), "end": round(self.end, 3), "local_speaker": self.local_speaker}


def chunk_bounds(duration: float, chunk_sec: float, overlap_sec: float) -> list[tuple[float, float]]:
    """按 chunk_sec 切块（带 overlap_sec 重叠）；chunk_sec<=0 或时长不足时返回单块。"""
    if chunk_sec <= 0 or duration <= chunk_sec:
        return [(0.0, float(duration))]
    bounds: list[tuple[float, float]] = []
    start = 0.0
    while start < duration:
        end = min(duration, start + chunk_sec)
        bounds.append((start, end))
        if end >= duration:
            break
        start = end - overlap_sec
    return bounds


def assign_speakers_to_segments(
    whisper_segments: list[dict],
    diarization_turns: list[Turn],
    min_turn_sec: float = 0.30,
) -> list[RawSegment]:
    """每个 whisper 段取交集最大的 diarization turn 的 speaker；无交集继承前段。"""
    turns = [t for t in diarization_turns if (t.end - t.start) >= min_turn_sec and t.local_speaker]
    segments: list[RawSegment] = []
    prev_speaker = ""
    for index, seg in enumerate(whisper_segments):
        start = float(seg.get("start", 0.0))
        end = float(seg.get("end", start))
        best, best_overlap = "", 0.0
        for turn in turns:
            overlap = min(end, turn.end) - max(start, turn.start)
            if overlap > best_overlap:
                best, best_overlap = turn.local_speaker, overlap
        speaker = best or prev_speaker
        if not speaker:
            speaker = next(
                (
                    t.local_speaker
                    for t in turns
                    if t.start >= end
                ),
                turns[0].local_speaker if turns else "SPEAKER_00",
            )
        prev_speaker = speaker
        segments.append(
            RawSegment(
                id=index,
                start=round(start, 3),
                end=round(end, 3),
                speaker=speaker,
                text=(seg.get("text") or "").strip(),
            )
        )
    return segments


def cluster_global_labels(
    local_cluster_embeddings: dict[tuple[int, str], np.ndarray],
    first_seen: dict[tuple[int, str], float],
    num_speakers: int,
) -> dict[tuple[int, str], str]:
    """跨块声纹凝聚聚类；最先开口的簇为 SPEAKER_00，其余按首次出现顺序编号。"""
    keys = list(local_cluster_embeddings.keys())
    if not keys:
        return {}
    if len(keys) <= num_speakers:
        ordered = sorted(keys, key=lambda k: first_seen.get(k, 0.0))
        mapping = {key: f"SPEAKER_{i:02d}" for i, key in enumerate(ordered[:num_speakers])}
        for key in keys:
            mapping.setdefault(key, "SPEAKER_00")
        return mapping

    from sklearn.cluster import AgglomerativeClustering

    matrix = np.stack([local_cluster_embeddings[k] for k in keys])
    norm = np.linalg.norm(matrix, axis=1, keepdims=True)
    matrix = matrix / np.maximum(norm, 1e-8)
    n_clusters = max(1, min(num_speakers, len(keys)))
    labels = AgglomerativeClustering(
        n_clusters=n_clusters, metric="cosine", linkage="average"
    ).fit_predict(matrix)

    # 全局簇按首次出现时间排序 -> SPEAKER_00 为最先开口者
    cluster_first: dict[int, float] = {}
    for key, label in zip(keys, labels):
        ts = first_seen.get(key, 0.0)
        cluster_first[int(label)] = min(cluster_first.get(int(label), ts), ts)
    order = sorted(cluster_first, key=lambda c: cluster_first[c])
    name_of = {cluster: f"SPEAKER_{i:02d}" for i, cluster in enumerate(order)}
    return {key: name_of[int(label)] for key, label in zip(keys, labels)}


def cluster_segment_labels(
    embeddings: list[np.ndarray],
    num_speakers: int,
    random_state: int = 0,
) -> list[str]:
    """对全部 turn 的声纹嵌入做全局说话人聚类，返回逐 turn 的 SPEAKER_XX 标签。

    单位化后使用 KMeans（cosine ≈ 单位化后的欧氏距离）比层次聚类更稳定：
    层次聚类在段数少、单点簇多时容易退化成 15/1 的失衡切分。
    """
    n = len(embeddings)
    if n == 0:
        return []
    # 每类至少 2 个样本才聚类，否则退化为单说话人
    n_clusters = max(1, min(int(num_speakers), n // 2))
    if n_clusters == 1:
        return ["SPEAKER_00"] * n

    X = np.stack([np.asarray(v, dtype=np.float32).reshape(-1) for v in embeddings])
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)

    from sklearn.cluster import KMeans

    labels = KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state).fit_predict(X).astype(int)
    if len(set(labels.tolist())) < n_clusters:
        from sklearn.cluster import AgglomerativeClustering

        labels = AgglomerativeClustering(
            n_clusters=n_clusters, metric="cosine", linkage="average"
        ).fit_predict(X).astype(int)

    # 按首次出现顺序映射为 SPEAKER_00/01（1v1 访谈主持人通常最先开口）
    order: list[int] = []
    for label in labels:
        if int(label) not in order:
            order.append(int(label))
    for k in range(n_clusters):
        if k not in order:
            order.append(k)
    rename = {label: f"SPEAKER_{i:02d}" for i, label in enumerate(order)}
    return [rename[int(label)] for label in labels]


def _caption_fingerprint(path: str, segments: list[dict], cfg: Settings, prompt: str) -> str:
    """修复缓存指纹：字幕文本 + prompt 内容 + 模型 + 批大小 + section。"""
    import hashlib

    payload = json.dumps(
        {
            "path": Path(path).name if path else "",
            "texts": [seg.get("text", "") for seg in segments],
            "prompt": hashlib.sha1(prompt.encode("utf-8")).hexdigest(),
            "model": cfg.llm.model,
            "batch": cfg.asr.captions_repair_batch,
            "section": cfg.ingest.section or "",
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def _read_caption_cache(path: Path, fingerprint: str) -> dict | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or data.get("fingerprint") != fingerprint:
        return None
    segments = data.get("segments")
    if not isinstance(segments, list) or not segments:
        return None
    return data


def validate_repair(data: object, batch: list[dict]) -> tuple[list[str], bool]:
    """校验 LLM 批量修复结果。

    结构性错误（条数/顺序/空文本）→ `([], False)`，整批保留原文。
    单段改写超预算 → 只该段回退原文，同批其它段仍用修复结果；
    超预算段过半则整批不采纳（`False`）。
    """
    if not isinstance(data, dict):
        return [], False
    items = data.get("segments")
    if not isinstance(items, list) or len(items) != len(batch):
        return [], False
    texts: list[str] = []
    anomalies = 0
    for expected, item in enumerate(items):
        if not isinstance(item, dict):
            return [], False
        try:
            index = int(item.get("i"))
        except (TypeError, ValueError):
            return [], False
        if index != expected:
            return [], False
        text = item.get("text")
        if not isinstance(text, str) or not text.strip():
            return [], False
        original = (batch[expected].get("text") or "").strip()
        old_words = len(original.split())
        new_words = len(text.split())
        if old_words >= 4 and abs(new_words - old_words) > max(2, int(0.3 * old_words)):
            anomalies += 1
            texts.append(original)
            continue
        texts.append(text.strip())
    return texts, anomalies * 2 <= len(batch)


def build_initial_prompt(cfg: Settings, glossary: Glossary) -> str | None:
    """asr.initial_prompt_mode == "glossary" 时用 keep_english 前 N token 作 initial_prompt。"""
    if cfg.asr.initial_prompt_mode == "off" or not glossary.keep_english:
        return None
    tokens: list[str] = []
    for term in glossary.keep_english:
        candidate = tokens + [term]
        if len(" ".join(candidate).split()) > cfg.asr.initial_prompt_max_tokens:
            break
        tokens = candidate
    return "术语: " + ", ".join(tokens) if tokens else None


# --------------------------------------------------------------------------
# Demucs 分离（子进程，SPEC F7）
# --------------------------------------------------------------------------
def run_demucs(cfg: Settings, src_wav: Path, out_dir: Path, progress: ProgressWriter | None = None) -> tuple[Path, Path | None]:
    out_dir.mkdir(parents=True, exist_ok=True)
    devices = [cfg.separation.device]
    if cfg.separation.device != "cpu":
        devices.append("cpu")
    last_error = ""
    for device in devices:
        cmd = [
            sys.executable,
            "-m",
            "demucs",
            "--two-stems=vocals",
            "-n",
            cfg.separation.demucs_model,
            "-d",
            device,
            "-o",
            str(out_dir),
            str(src_wav),
        ]
        log.info("Demucs 运行（device=%s）...", device)
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0:
            stem_dir = out_dir / cfg.separation.demucs_model / src_wav.stem
            vocals = stem_dir / "vocals.wav"
            background = stem_dir / "no_vocals.wav"
            if vocals.exists():
                return vocals, (background if background.exists() else None)
            last_error = f"Demucs 未产出 {vocals}"
        else:
            last_error = "\n".join((proc.stderr or "").strip().splitlines()[-30:])
            log.warning("Demucs(%s) 失败，尝试下一设备：%s", device, last_error[:300])
        release_memory()
    raise RuntimeError(f"Demucs 分离失败：{last_error}")


# --------------------------------------------------------------------------
# 分离门控（v0.4.0）：干净纯人声播客跳过 Demucs


def decide_separation(cfg: Settings, wav_16k: Path) -> tuple[bool, float | None]:
    """返回 (是否跑 Demucs, 底噪 dB)。auto 模式下用底噪判断是否为干净纯人声。"""
    mode = cfg.separation.effective_mode
    if mode == "off":
        return False, None
    if mode == "always":
        return True, None
    if not wav_16k.exists():
        return True, None
    audio, sr = read_wav_sample(wav_16k)
    floor = estimate_noise_floor_db(audio, sr)
    # 底噪高于阈值 = 有持续背景（音乐/噪底）→ 需要分离
    return floor >= cfg.separation.clean_floor_db, floor


def prepare_vocals(cfg: Settings, work: Path, progress: ProgressWriter | None = None) -> dict:
    """S2 的分离步骤：门控 -> (Demucs | 无损下混) -> 统一的 vocals/bg 产物。

    无论走哪条路径，下游都只需要 `audio_vocals.wav` / `audio_vocals_16k.wav` /
    `audio_bg.wav`（后两者可能不存在），`_asr_input` 与 S3 据此自动选源。
    """
    mode = cfg.separation.effective_mode
    src = work / "audio_44k_stereo.wav"
    metrics: dict = {
        "separation_mode": mode,
        "separation_skipped": mode == "off",
        "noise_floor_db": None,
    }
    if mode == "off":
        return metrics

    should, floor = decide_separation(cfg, work / "audio_16k_mono.wav")
    if floor is not None:
        metrics["noise_floor_db"] = round(floor, 2)
    if not should:
        log.info(
            "底噪 %.1fdB < %.1fdB：判定为干净人声，跳过 Demucs（避免声底发虚与英文串音）",
            floor if floor is not None else -120.0,
            cfg.separation.clean_floor_db,
        )
        extract_wav(src, work / "audio_vocals.wav", 44100, 1, cfg.tools.ffmpeg_path)
        metrics["separation_skipped"] = True
        return metrics

    vocals, background = run_demucs(cfg, src, work / "demucs", progress)
    extract_wav(vocals, work / "audio_vocals.wav", 44100, 1, cfg.tools.ffmpeg_path)
    if background is not None:
        extract_wav(background, work / "audio_bg.wav", 44100, 2, cfg.tools.ffmpeg_path)
    extract_wav(vocals, work / "audio_vocals_16k.wav", 16000, 1, cfg.tools.ffmpeg_path)
    metrics["separation_skipped"] = False
    return metrics


# --------------------------------------------------------------------------
# 声纹嵌入与说话人分离
# --------------------------------------------------------------------------
class EmbeddingDiarizer:
    """无 HF token 也可用的路径：声纹嵌入 + 凝聚聚类（SPEC diarization.engine=embedding）。"""

    def __init__(self, cfg: Settings):
        self.cfg = cfg
        self._inference = None

    def _load(self):
        if self._inference is not None:
            return self._inference
        import torch
        from pyannote.audio import Inference, Model

        from ..utils.hfmodels import ensure_model_files

        device = torch.device(self.cfg.diarization.embedding_device)
        local = ensure_model_files(self.cfg.diarization.embedding_model, files=("pytorch_model.bin",))
        # pyannote 3.x 的 from_pretrained 只接受“文件路径”，不接受目录
        with legacy_torch_load():
            model = Model.from_pretrained(str(local / "pytorch_model.bin"))
        self._inference = Inference(model, window="whole", device=device)
        return self._inference

    def embed(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        import torch

        inference = self._load()
        if sample_rate != 16000:
            audio = resample_audio(audio, sample_rate, 16000)
        max_samples = 16000 * 8
        if len(audio) > max_samples:
            start = max(0, (len(audio) - max_samples) // 2)
            audio = audio[start : start + max_samples]
        waveform = torch.from_numpy(np.asarray(audio, dtype=np.float32)).reshape(1, -1)
        embedding = inference({"waveform": waveform, "sample_rate": 16000})
        return np.asarray(embedding, dtype=np.float32).reshape(-1)

    def unload(self) -> None:
        self._inference = None
        release_memory()


class PyannoteDiarizer:
    def __init__(self, cfg: Settings, hf_token: str | None):
        self.cfg = cfg
        self.hf_token = hf_token
        self._pipeline = None
        self.device_used = "cpu"

    def available(self) -> bool:
        return bool(self.hf_token)

    def _load(self):
        if self._pipeline is not None:
            return self._pipeline
        import torch
        from pyannote.audio import Pipeline

        device = torch.device("cpu")
        if self.cfg.diarization.device in ("auto", "mps"):
            try:
                import torch.mps  # noqa: F401

                if torch.backends.mps.is_available():
                    device = torch.device("mps")
            except Exception:
                device = torch.device("cpu")
        with legacy_torch_load():
            pipeline = Pipeline.from_pretrained(self.cfg.diarization.model_id)
        pipeline.to(device)
        self._pipeline = pipeline
        self.device_used = device.type
        return pipeline

    def diarize(self, wav_path: Path) -> list[Turn]:
        pipeline = self._load()
        annotation = pipeline(str(wav_path), num_speakers=self.cfg.diarization.num_speakers)
        return [
            Turn(start=seg.start, end=seg.end, local_speaker=str(label))
            for seg, _, label in annotation.itertracks(yield_label=True)
        ]

    def unload(self) -> None:
        self._pipeline = None
        release_memory()


# --------------------------------------------------------------------------
# Stage
# --------------------------------------------------------------------------
class AsrDiarizeStage(Stage):
    name = "s2_asr_diarize"

    def is_complete(self, ctx: StageContext) -> bool:
        return (ctx.work / "diarized_en.json").exists()

    # -- ASR -----------------------------------------------------------
    def _asr_input(self, ctx: StageContext) -> Path:
        vocals = ctx.work / "audio_vocals_16k.wav"
        if vocals.exists():
            return vocals
        return ctx.work / "audio_16k_mono.wav"

    # -- 字幕通道（v0.3.2）-----------------------------------------------
    def _caption_path(self, ctx: StageContext) -> Path | None:
        recorded = ctx.meta.captions_path
        if recorded:
            original = Path(recorded)
            for candidate in (original, ctx.work / "captions" / original.name, ctx.work / original.name):
                if candidate.exists():
                    return candidate
        return find_caption_file(ctx.work)

    def _segments_from_captions(self, ctx: StageContext) -> tuple[list[dict] | None, dict]:
        """字幕 -> 段 + 统计。返回 (None, stats) 表示不可用（含 reason/problems）。"""
        cfg = ctx.cfg
        path = self._caption_path(ctx)
        if path is None:
            return None, {"reason": "no_caption_file"}
        rng = parse_section(cfg.ingest.section)
        offset = rng[0] if rng else 0.0
        words = load_words(path)
        segments = words_to_segments(
            words, cfg, offset_sec=offset, media_duration=ctx.meta.duration_sec or None
        )
        stats = caption_stats(segments, ctx.meta.duration_sec)
        usable, problems = captions_usable(stats, cfg)
        stats = {"path": str(path), "offset_sec": round(offset, 3), **stats}
        if not segments:
            return None, {**stats, "reason": "empty_captions", "problems": problems}
        if not usable:
            return None, {**stats, "reason": "gate", "problems": problems}
        return segments, stats

    def _repair_captions(
        self, ctx: StageContext, segments: list[dict], stats: dict
    ) -> tuple[list[dict] | None, dict]:
        """唯一一次 LLM pass：补标点/改明显误听 + 语义质检（SPEC Stage 2）。

        返回 (段, metrics)；首个元素为 None 表示字幕被语义质检整体否决（应回退 Whisper）。
        """
        cfg = ctx.cfg
        metrics = {
            "captions_repair_batches": 0,
            "captions_repair_failed": 0,
            "captions_repair_anomalies": 0,
            "captions_llm_veto": 0,
        }
        if not segments or not cfg.asr.captions_repair:
            return segments, metrics

        system = cfg.prompt_text("captions_repair.md")
        fingerprint = _caption_fingerprint(stats.get("path", ""), segments, cfg, system)
        cache_path = ctx.work / "captions_repaired.json"
        cached = _read_caption_cache(cache_path, fingerprint)
        if cached is not None:
            log.info("字幕修复命中缓存：%s", cache_path.name)
            return cached["segments"], {**metrics, **(cached.get("metrics") or {})}

        from ..engines.llm_client import LLMClient, LLMError

        llm = LLMClient(cfg)
        terms = list(ctx.glossary.keep_english)[:60]
        batch_size = max(1, cfg.asr.captions_repair_batch)
        batches = [segments[i : i + batch_size] for i in range(0, len(segments), batch_size)]
        progress = ProgressWriter(ctx.progress_path, "s2", total=len(batches), interval=cfg.pipeline.heartbeat_sec)
        repaired: list[dict] = []
        veto = 0
        failed = 0
        anomalies = 0
        for index, batch in enumerate(batches):
            payload = {
                "language": cfg.asr.language,
                "terms": terms,
                "segments": [{"i": i, "text": seg["text"]} for i, seg in enumerate(batch)],
            }
            note = f"captions repair {index + 1}/{len(batches)}"
            try:
                data = llm.chat_json(system, json.dumps(payload, ensure_ascii=False))
            except LLMError as exc:
                log.warning("字幕修复第 %d/%d 批失败，保留原文：%s", index + 1, len(batches), str(exc)[:200])
                failed += 1
                repaired.extend(batch)
                progress.tick(1, note=f"{note} (failed)")
                continue
            texts, ok = validate_repair(data, batch)
            if ok:
                for seg, text in zip(batch, texts):
                    if text == (seg.get("text") or "").strip():
                        anomalies += 1
                    repaired.append({**seg, "text": text})
            else:
                log.warning("字幕修复第 %d/%d 批未被采纳（条数/顺序异常或改写过多），保留原文", index + 1, len(batches))
                failed += 1
                repaired.extend(batch)
            quality = data.get("quality") if isinstance(data, dict) else None
            if isinstance(quality, dict) and quality.get("ok") is False:
                veto += 1
                log.warning(
                    "字幕修复第 %d/%d 批报语义不可用：%s",
                    index + 1,
                    len(batches),
                    str(quality.get("problems"))[:200],
                )
            progress.tick(1, note=note)

        metrics.update(
            captions_repair_batches=len(batches),
            captions_repair_failed=failed,
            captions_repair_anomalies=anomalies,
            captions_llm_veto=veto,
        )
        if veto / max(1, len(batches)) >= QUALITY_VETO_RATIO:
            log.warning("字幕语义质检否决 %d/%d 批，整集回退 Whisper", veto, len(batches))
            return None, metrics
        if failed == len(batches) and caption_stats(repaired, ctx.meta.duration_sec)["punct_ratio"] < 0.05:
            log.warning("字幕修复全失败且无标点，整集回退 Whisper")
            return None, metrics

        atomic_write_json(
            cache_path,
            {"fingerprint": fingerprint, "segments": repaired, "metrics": metrics},
        )
        return repaired, metrics

    def _transcribe(self, ctx: StageContext) -> list[dict]:
        """转写入口：优先源码字幕（v0.3.2），不可用时回退 Whisper。"""
        started = time.time()
        cfg = ctx.cfg
        if cfg.asr.source in ("auto", "captions"):
            segments, stats = self._segments_from_captions(ctx)
            if segments is not None:
                repaired, repair_metrics = self._repair_captions(ctx, segments, stats)
                if repaired is not None:
                    repaired = resplit_on_punctuation(repaired, cfg.segmenting.max_turn_sec)
                    ctx.extras["asr_source"] = "captions"
                    ctx.extras["captions_stats"] = stats
                    ctx.extras["captions_repair"] = repair_metrics
                    ctx.extras["asr_elapsed_sec"] = round(time.time() - started, 2)
                    log.info(
                        "字幕通道命中：%s（%d 段，覆盖率 %.2f，标点 %.1f/100 词，%.1fs）",
                        Path(stats.get("path", "")).name,
                        len(repaired),
                        stats.get("coverage_ratio", 0.0),
                        stats.get("punct_ratio", 0.0),
                        ctx.extras["asr_elapsed_sec"],
                    )
                    return [{"start": s["start"], "end": s["end"], "text": s["text"]} for s in repaired]
                stats = {**stats, "reason": "llm_veto", **repair_metrics}
            else:
                repair_metrics = {}
            ctx.extras["captions_stats"] = stats
            ctx.extras["captions_repair"] = repair_metrics
            if cfg.asr.source == "captions":
                raise RuntimeError(
                    "asr.source=captions 但没有可用字幕："
                    f"{stats.get('reason') or stats.get('problems') or '未找到字幕文件'}\n"
                    "处理：改用 --asr whisper 重跑 s2，或检查 ingest.fetch_subtitles / 手动放置字幕"
                )
            log.warning(
                "字幕不可用，回退 Whisper：%s %s",
                stats.get("reason") or "decided",
                stats.get("problems") or "",
            )
        return self._whisper_transcribe(ctx)

    def _whisper_transcribe(self, ctx: StageContext) -> list[dict]:
        started = time.time()
        segments = self._whisper_run(ctx)
        ctx.extras["asr_source"] = "whisper"
        ctx.extras["asr_elapsed_sec"] = round(time.time() - started, 2)
        return segments

    def _whisper_run(self, ctx: StageContext) -> list[dict]:
        import mlx_whisper

        cfg = ctx.cfg
        prompt = build_initial_prompt(cfg, ctx.glossary)
        audio_path = self._asr_input(ctx)
        log.info("Whisper 转写：%s", audio_path.name)
        result = mlx_whisper.transcribe(
            str(audio_path),
            path_or_hf_repo=cfg.asr.whisper_model,
            language=cfg.asr.language,
            word_timestamps=True,
            condition_on_previous_text=False,
            initial_prompt=prompt,
            no_speech_threshold=cfg.asr.drop_no_speech_prob,
            logprob_threshold=cfg.asr.drop_avg_logprob,
            verbose=None,
        )
        release_memory()
        segments = []
        for seg in result.get("segments", []):
            text = (seg.get("text") or "").strip()
            if not text:
                continue
            if float(seg.get("no_speech_prob") or 0.0) > cfg.asr.drop_no_speech_prob:
                continue
            if float(seg.get("avg_logprob") or 0.0) < cfg.asr.drop_avg_logprob:
                continue
            segments.append({"start": float(seg["start"]), "end": float(seg["end"]), "text": text})
        return segments

    # -- 分块 diarization ----------------------------------------------
    def _speech_turns(self, ctx: StageContext, audio: np.ndarray, sr: int, segments: list[dict]) -> list[Turn]:
        """把转写段当作 turn 边界；超长段在低能量点切开（mlx_whisper 无 vad_filter 的补偿）。"""
        hard = ctx.cfg.segmenting.hard_max_turn_sec
        turns: list[Turn] = []
        for seg in segments:
            start, end = seg["start"], seg["end"]
            if end - start <= hard:
                turns.append(Turn(start=start, end=end))
                continue
            cut = start
            while cut < end - 0.5:
                nxt = min(end, cut + hard * 0.75)
                nxt = self._nudge_to_gap(audio, sr, cut + 1.0, nxt, end)
                turns.append(Turn(start=cut, end=nxt))
                cut = nxt
        return turns

    @staticmethod
    def _low_energy_points(audio: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
        frame = max(1, int(sr * 0.02))
        n = len(audio) // frame
        if n == 0:
            return np.array([0.0]), np.array([-120.0])
        frames = audio[: n * frame].reshape(n, frame)
        rms = 20 * np.log10(np.maximum(np.sqrt(np.mean(frames**2, axis=1)), 1e-8))
        times = np.arange(n) * (frame / sr)
        return times, rms

    def _nudge_to_gap(self, audio: np.ndarray, sr: int, lo: float, target: float, hi: float) -> float:
        times, rms = self._low_energy_points(audio, sr)
        window = (times >= max(lo, target - 2.0)) & (times <= min(hi - 0.2, target + 2.0))
        if not window.any():
            return min(target, hi)
        idx = np.where(window)[0]
        best = idx[int(np.argmin(rms[idx]))]
        if rms[best] > -40.0:
            return min(target, hi)
        return float(times[best])

    def _run_diarization(self, ctx: StageContext) -> tuple[list[Turn], str]:
        cfg = ctx.cfg
        hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
        use_pyannote = cfg.diarization.engine == "pyannote" or (
            cfg.diarization.engine == "auto" and bool(hf_token)
        )
        if use_pyannote and hf_token:
            diarizer = PyannoteDiarizer(cfg, hf_token)
            try:
                turns = diarizer.diarize(self._asr_input(ctx))
                log.info("pyannote 说话人分离完成：%d turns (device=%s)", len(turns), diarizer.device_used)
                return turns, diarizer.device_used
            except Exception as exc:  # noqa: BLE001
                log.warning("pyannote 分离失败，回退声纹嵌入路径：%s", str(exc)[:300])
            finally:
                diarizer.unload()
        elif use_pyannote:
            log.warning("diarization.engine=%s 但缺少 HF_TOKEN，回退声纹嵌入路径", cfg.diarization.engine)
        return self._diarize(ctx)

    def _diarize(self, ctx: StageContext) -> tuple[list[Turn], str]:
        cfg = ctx.cfg
        cache_dir = ctx.work / "diarize_chunks"
        cache_dir.mkdir(parents=True, exist_ok=True)
        audio, sr = read_wav_mono(self._asr_input(ctx))
        duration = len(audio) / sr
        bounds = chunk_bounds(duration, cfg.diarization.chunk_sec, cfg.diarization.chunk_overlap_sec)
        embedder = EmbeddingDiarizer(cfg)
        progress = ProgressWriter(ctx.progress_path, "s2", total=len(bounds), interval=cfg.pipeline.heartbeat_sec)

        all_turns: list[Turn] = []
        all_embeddings: list[np.ndarray] = []
        for index, (c_start, c_end) in enumerate(bounds):
            cache_path = cache_dir / f"{index}.json"
            cached = None
            if cache_path.exists():
                data = json.loads(cache_path.read_text(encoding="utf-8"))
                if data.get("embeddings"):
                    cached = (
                        [Turn(start=t["start"], end=t["end"]) for t in data["turns"]],
                        [np.asarray(v, dtype=np.float32) for v in data["embeddings"]],
                    )
            if cached is not None:
                turns, vectors = cached
            else:
                turns, vectors = self._embed_chunk(ctx, audio, sr, c_start, c_end, embedder)
                atomic_write_json(
                    cache_path,
                    {
                        "index": index,
                        "start": c_start,
                        "end": c_end,
                        "turns": [t.to_json() for t in turns],
                        "embeddings": [[round(float(x), 6) for x in v] for v in vectors],
                    },
                )
                release_memory()
            all_turns.extend(turns)
            all_embeddings.extend(vectors)
            progress.tick(1, note=f"diarize chunk {index + 1}/{len(bounds)}")
        embedder.unload()

        if not all_turns:
            return [], "cpu"

        # 全局说话人聚类（两遍质心精修，跨块统一编号）
        labels = cluster_segment_labels(all_embeddings, cfg.diarization.num_speakers)
        for turn, label in zip(all_turns, labels):
            turn.local_speaker = label

        # 重叠区去重：同一区间保留 start 更早者
        final: list[Turn] = []
        for turn in sorted(all_turns, key=lambda t: t.start):
            if final and turn.start < final[-1].end - 1e-3:
                if turn.local_speaker == final[-1].local_speaker:
                    final[-1].end = max(final[-1].end, turn.end)
                    continue
                if turn.end <= final[-1].end:
                    continue
            final.append(turn)
        return final, "cpu"

    def _embed_chunk(
        self,
        ctx: StageContext,
        audio: np.ndarray,
        sr: int,
        c_start: float,
        c_end: float,
        embedder: "EmbeddingDiarizer",
    ) -> tuple[list[Turn], list[np.ndarray]]:
        cfg = ctx.cfg
        segments = ctx.extras.get("segments") or []
        total = len(audio) / sr
        turns: list[Turn] = []
        vectors: list[np.ndarray] = []
        for seg in segments:
            start = max(float(seg["start"]), c_start)
            end = min(float(seg["end"]), c_end)
            if end - start <= 0.15:
                continue
            a = int(max(0.0, start - 0.05) * sr)
            b = int(min(total, end + 0.05) * sr)
            clip = audio[a:b]
            if clip.size < int(0.25 * sr):
                continue
            if effective_speech_sec(clip, sr, cfg.tts.silence_rms_db) < 0.2:
                continue
            turns.append(Turn(start=start, end=end))
            vectors.append(self._embed_turn(ctx, embedder, clip, sr))
        return turns, vectors

    def _embed_turn(
        self, ctx: StageContext, embedder: "EmbeddingDiarizer", clip: np.ndarray, sr: int
    ) -> np.ndarray:
        """短窗声纹：2s 窗口的说话人区分度远高于整段平均（长段会被音素变化淹没）。"""
        cfg = ctx.cfg.diarization
        win = int(max(1.0, float(cfg.embed_window_sec)) * sr)
        count = max(1, int(cfg.embed_windows_per_turn))
        clip = clip[: int(8.0 * sr)]
        if len(clip) <= win:
            windows = [clip]
        else:
            max_start = len(clip) - win
            if count == 1:
                starts = [max_start // 2]
            else:
                starts = [int(round(i * max_start / (count - 1))) for i in range(count)]
            windows = [clip[start : start + win] for start in starts]
        vectors = []
        for window in windows:
            vector = np.asarray(embedder.embed(window, sr), dtype=np.float32).reshape(-1)
            vector = vector / max(float(np.linalg.norm(vector)), 1e-8)
            vectors.append(vector)
        mean = np.mean(np.stack(vectors), axis=0)
        return mean / max(float(np.linalg.norm(mean)), 1e-8)

    # -- run -----------------------------------------------------------
    def run(self, ctx: StageContext) -> dict:
        started = time.time()
        cfg = ctx.cfg
        ctx.work.mkdir(parents=True, exist_ok=True)

        if ctx.cfg.separation.effective_mode != "off":
            ctx.extras["separation"] = prepare_vocals(ctx.cfg, ctx.work)
            release_memory()
        else:
            log.info("separation.mode=off：跳过 Demucs，ASR 与参考音使用 audio_16k_mono.wav")

        segments = self._transcribe(ctx)

        audio, sr = read_wav_mono(self._asr_input(ctx))
        turns = self._speech_turns(ctx, audio, sr, segments)
        ctx.extras["segments"] = [{"start": t.start, "end": t.end} for t in turns]

        raw_turns, device = self._run_diarization(ctx)

        # 最终归属
        mapped = assign_speakers_to_segments(segments, raw_turns, cfg.diarization.min_turn_sec)
        speakers = sorted({s.speaker for s in mapped})
        transcript = DiarizedTranscript(
            language=cfg.asr.language,
            speakers=speakers,
            diarize_device="cpu" if device == "cpu" else "mps",
            segments=mapped,
        )
        atomic_write_json(ctx.work / "diarized_en.json", transcript)
        ctx.db.update_episode(ctx.meta.episode_id, diarize_device=transcript.diarize_device)
        log.info(
            "Stage2 完成：%d 段 / %d 说话人 / device=%s",
            len(mapped),
            len(speakers),
            transcript.diarize_device,
        )
        return {
            "elapsed_sec": round(time.time() - started, 2),
            "turns": len(mapped),
            "device": transcript.diarize_device,
            "asr_source": ctx.extras.get("asr_source", "whisper"),
            "asr_elapsed_sec": ctx.extras.get("asr_elapsed_sec"),
            **(ctx.extras.get("separation") or {}),
            "captions": {
                key: value
                for key, value in (ctx.extras.get("captions_stats") or {}).items()
                if key in CAPTION_STATS_KEYS
            },
            **(ctx.extras.get("captions_repair") or {}),
        }
