"""音质客观指标：基频稳定性 + 声纹相似度（SPEC §Stage 5 音质门禁）。

用途：把「提速不降质」变成可度量的数字 —— 批处理/并行前后对同一批句子比较
`sim_mean`（与参考音的声纹余弦）与 `f0_iqr`（跨句基频离散度）。

设计约束：
- 只用 numpy + 已有 pyannote wespeaker 嵌入，不引入新依赖；
- 任何一步失败都返回 None 并记 warning，绝不阻断 S5 主流程。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from ..config import Settings
from ..models import SpeakerRef, TTSChunkResult
from .io import atomic_write_json
from .media import read_wav_mono

log = logging.getLogger(__name__)


def frame_f0(
    audio: np.ndarray,
    sr: int,
    *,
    min_rms: float = 0.02,
    fmin: float = 70.0,
    fmax: float = 300.0,
    frame_sec: float = 0.04,
    hop_sec: float = 0.02,
) -> list[float]:
    """逐帧基频估计（归一化自相关 + 能量门限），返回浊音帧的 F0 列表。"""
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    frame = int(frame_sec * sr)
    hop = max(1, int(hop_sec * sr))
    if frame <= 4 or x.size < frame:
        return []
    lo = max(2, int(sr / fmax))
    hi = min(frame - 1, int(sr / fmin))
    if hi <= lo:
        return []
    values: list[float] = []
    for start in range(0, x.size - frame + 1, hop):
        seg = x[start : start + frame]
        if float(np.sqrt(np.mean(seg**2))) < min_rms:
            continue
        seg = seg - seg.mean()
        ac = np.correlate(seg, seg, "full")[frame - 1 :]
        if ac.size == 0 or ac[0] <= 0:
            continue
        window = ac[lo:hi]
        if window.size == 0:
            continue
        peak = int(np.argmax(window)) + lo
        if ac[peak] < 0.3 * ac[0]:
            continue
        values.append(float(sr) / float(peak))
    return values


def median_f0(audio: np.ndarray, sr: int, **kwargs) -> float | None:
    values = frame_f0(audio, sr, **kwargs)
    return float(np.median(values)) if values else None


def iqr(values: list[float] | np.ndarray) -> float:
    arr = np.asarray([v for v in values if v is not None], dtype=np.float64)
    if arr.size == 0:
        return 0.0
    q75, q25 = np.percentile(arr, [75, 25])
    return float(q75 - q25)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    va = np.asarray(a, dtype=np.float64).reshape(-1)
    vb = np.asarray(b, dtype=np.float64).reshape(-1)
    na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
    if na <= 0 or nb <= 0 or va.size != vb.size:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


class _SpeakerEmbedder:
    """按需加载 wespeaker 嵌入；缺失时整体降级为 None。"""

    def __init__(self, cfg: Settings):
        self.cfg = cfg
        self._diarizer = None
        self._failed = False

    def embed(self, audio: np.ndarray, sr: int) -> np.ndarray | None:
        if self._failed:
            return None
        if self._diarizer is None:
            try:
                from ..stages.s2_asr_diarize import EmbeddingDiarizer

                self._diarizer = EmbeddingDiarizer(self.cfg)
                self._diarizer._load()  # noqa: SLF001 - 预热，失败即降级
            except Exception as exc:  # noqa: BLE001
                log.warning("声纹嵌入不可用，音质指标只统计基频：%s", str(exc)[:160])
                self._failed = True
                return None
        try:
            return self._diarizer.embed(audio, sr)  # type: ignore[union-attr]
        except Exception as exc:  # noqa: BLE001
            log.warning("声纹嵌入失败，跳过相似度：%s", str(exc)[:160])
            self._failed = True
            return None

    def unload(self) -> None:
        if self._diarizer is not None:
            self._diarizer.unload()
            self._diarizer = None


def _sample_ids(turn_ids: list[int], limit: int) -> list[int]:
    """均匀抽样，保持 turn 顺序。"""
    ordered = sorted(turn_ids)
    if limit <= 0 or len(ordered) <= limit:
        return ordered
    idx = np.linspace(0, len(ordered) - 1, limit).round().astype(int)
    return [ordered[int(i)] for i in sorted(set(idx.tolist()))]


def evaluate_tts_quality(
    work: Path,
    cfg: Settings,
    results: dict[int, TTSChunkResult],
    refs: dict[str, SpeakerRef],
    *,
    mode: str,
    embedder: _SpeakerEmbedder | None = None,
    native: bool = False,
) -> dict:
    """对抽样句计算声纹相似度与基频统计，写 work/tts_quality.json（失败不抛出）。

    `native=True`（无参考音、用内置中文音色）时不再拿「英文原声」当相似度基准，
    改以 `self_sim_mean`（抽样句两两质心的余弦）作为音色漂移门禁。
    """
    qcfg = cfg.tts.quality
    out_path = work / "tts_quality.json"
    if not qcfg.enabled:
        return {}
    if embedder is None:
        embedder = _SpeakerEmbedder(cfg)

    by_speaker: dict[str, list[TTSChunkResult]] = {}
    for result in results.values():
        if result.qc_status == "failed":
            continue
        by_speaker.setdefault(result.speaker, []).append(result)

    summary: dict[str, dict] = {}
    flags: list[str] = []
    try:
        for speaker, items in sorted(by_speaker.items()):
            ids = _sample_ids([r.turn_id for r in items], qcfg.sample_turns)
            picked = [r for r in items if r.turn_id in set(ids)]
            ref = refs.get(speaker)
            ref_embed = None
            if ref is not None and Path(ref.ref_audio_path).exists():
                ref_audio, ref_sr = read_wav_mono(ref.ref_audio_path)
                ref_embed = embedder.embed(ref_audio, ref_sr)

            sims: list[float] = []
            self_sims: list[float] = []
            f0s: list[float] = []
            embeddings: list[np.ndarray] = []
            for item in picked:
                path = Path(item.wav_path)
                if not path.exists():
                    continue
                audio, sr = read_wav_mono(path)
                f0 = median_f0(audio, sr)
                if f0 is not None:
                    f0s.append(f0)
                    item.f0_median = round(f0, 2)
                emb = embedder.embed(audio, sr)
                if emb is None:
                    continue
                embeddings.append(np.asarray(emb, dtype=np.float64).reshape(-1))
                if ref_embed is not None and not native:
                    sim = cosine(ref_embed, emb)
                    sims.append(sim)
                    item.speaker_similarity = round(sim, 4)

            # 自相似：每个抽样句与「本说话人嵌入质心」的余弦 —— 衡量整集音色漂移
            if len(embeddings) >= 2:
                centroid = np.mean(np.stack(embeddings), axis=0)
                self_sims = [cosine(centroid, emb) for emb in embeddings]

            entry: dict = {"n": len(picked)}
            if sims:
                arr = np.asarray(sims)
                entry["sim_mean"] = round(float(arr.mean()), 4)
                entry["sim_p10"] = round(float(np.percentile(arr, 10)), 4)
                if float(arr.min()) < qcfg.similarity_warn:
                    flags.append(f"sim_low:{speaker}:{int((arr < qcfg.similarity_warn).sum())}")
            if self_sims:
                arr_self = np.asarray(self_sims)
                entry["self_sim_mean"] = round(float(arr_self.mean()), 4)
                if native and float(arr_self.mean()) < qcfg.self_similarity_warn:
                    flags.append(f"self_sim_low:{speaker}:{entry['self_sim_mean']}")
            if f0s:
                entry["f0_median"] = round(float(np.median(f0s)), 2)
                entry["f0_iqr"] = round(iqr(f0s), 2)
                if entry["f0_iqr"] > qcfg.f0_iqr_warn_hz:
                    flags.append(f"f0_iqr_high:{speaker}:{entry['f0_iqr']}")
            summary[speaker] = entry

        payload = {"mode": mode, "native": native, "per_speaker": summary, "flags": flags}
        out_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(out_path, payload)
        log.info("音质指标(%s)：%s", mode, json.dumps(summary, ensure_ascii=False))
        if flags:
            log.warning("音质告警：%s", ", ".join(flags))
        return payload
    except Exception as exc:  # noqa: BLE001
        log.warning("音质指标计算失败（不影响主流程）：%s", str(exc)[:200])
        return {}
    finally:
        embedder.unload()
