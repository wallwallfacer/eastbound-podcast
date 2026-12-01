"""Stage 3：黄金参考音色自动挖掘（SPEC Stage 3）。"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np

from ..config import Settings
from ..models import DiarizedTranscript, RawSegment, SpeakerRef, SpeakerRefs
from ..utils.io import atomic_write_json
from ..utils.media import (
    peak_db,
    read_wav_mono,
    resample_linear,
    rms_db,
    write_wav,
)
from .base import Stage, StageContext

log = logging.getLogger(__name__)


def candidate_groups(segments: list[RawSegment], cfg: Settings) -> list[list[RawSegment]]:
    """同一说话人、间隔 < max_internal_gap_sec 的连续段拼接成候选组。"""
    rm = cfg.ref_mining
    groups: list[list[RawSegment]] = []
    current: list[RawSegment] = []
    current_dur = 0.0
    for seg in segments:
        if current and (
            seg.speaker != current[-1].speaker
            or (seg.start - current[-1].end) > rm.max_internal_gap_sec
            or current_dur + (seg.end - seg.start) > rm.max_duration_sec
        ):
            if current_dur >= rm.fallback_min_duration_sec:
                groups.append(current)
            current, current_dur = [], 0.0
        current.append(seg)
        current_dur += seg.end - seg.start
    if current_dur >= rm.fallback_min_duration_sec:
        groups.append(current)
    return groups


def score_group(
    duration: float,
    words: int,
    rms: float,
    peak: float,
    cfg: Settings,
) -> float | None:
    rm = cfg.ref_mining
    if duration < rm.fallback_min_duration_sec or duration > rm.fallback_max_duration_sec:
        return None
    if peak > rm.max_peak_db:
        return None
    in_golden_window = rm.min_duration_sec <= duration <= rm.max_duration_sec
    if rms < (rm.min_rms_db if in_golden_window else rm.hard_min_rms_db):
        return None
    if in_golden_window and not (rm.min_words <= words <= rm.max_words):
        return None
    speech_density = min(1.0, words / max(1.0, duration) / 3.0)
    silence_ratio = 0.0
    score = (
        1.0
        - abs(duration - rm.target_duration_sec) / max(rm.duration_tolerance_sec, 1e-6)
        + 0.3 * speech_density
        - 0.5 * silence_ratio
    )
    return score


def select_reference(
    speaker_segments: list[RawSegment],
    audio: np.ndarray,
    sr: int,
    cfg: Settings,
) -> tuple[list[RawSegment], float, str] | None:
    """返回 (选中段列表, 质量分, 兜底标记)。"""
    best: tuple[float, list[RawSegment]] | None = None
    for group in candidate_groups(speaker_segments, cfg):
        start = group[0].start
        end = group[-1].end
        a, b = int(start * sr), int(end * sr)
        clip = audio[a:b]
        if clip.size == 0:
            continue
        duration = len(clip) / sr
        words = sum(len(s.text.split()) for s in group)
        score = score_group(duration, words, rms_db(clip), peak_db(clip), cfg)
        if score is None:
            continue
        if best is None or score > best[0]:
            best = (score, group)

    if best is not None:
        return best[1], best[0], ""

    # 兜底：该说话人最长的可用片段（>= 1.0s）
    if not speaker_segments:
        return None
    longest = max(speaker_segments, key=lambda s: s.end - s.start)
    if (longest.end - longest.start) < 1.0:
        return None
    return [longest], 0.0, "ref_fallback"


def _slice_audio(audio: np.ndarray, sr: int, segments: list[RawSegment]) -> np.ndarray:
    parts = [audio[int(s.start * sr) : int(s.end * sr)] for s in segments]
    parts = [p for p in parts if p.size]
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


class RefMiningStage(Stage):
    name = "s3_ref_mining"

    def is_complete(self, ctx: StageContext) -> bool:
        path = ctx.work / "speaker_refs.json"
        return path.exists() and (ctx.work / "speaker_refs").is_dir()

    def ref_source(self, ctx: StageContext) -> Path:
        if ctx.cfg.separation.enabled and (ctx.work / "audio_vocals.wav").exists():
            return ctx.work / "audio_vocals.wav"
        return ctx.work / "audio_16k_mono.wav"

    def run(self, ctx: StageContext) -> dict:
        started = time.time()
        cfg = ctx.cfg
        transcript = DiarizedTranscript.model_validate(
            json.loads((ctx.work / "diarized_en.json").read_text(encoding="utf-8"))
        )
        audio, sr = read_wav_mono(self.ref_source(ctx))
        out_dir = ctx.work / "speaker_refs"
        out_dir.mkdir(parents=True, exist_ok=True)

        refs: dict[str, SpeakerRef] = {}
        for speaker in transcript.speakers:
            segments = [s for s in transcript.segments if s.speaker == speaker]
            picked = select_reference(segments, audio, sr, cfg)
            if picked is None:
                log.warning("说话人 %s 无可用参考音频，跳过", speaker)
                continue
            group, score, flag = picked
            clip = _slice_audio(audio, sr, group)
            target_sr = 24000
            clip24 = resample_linear(clip, sr, target_sr)
            ref_path = out_dir / f"{speaker}.wav"
            write_wav(ref_path, clip24, target_sr)
            refs[speaker] = SpeakerRef(
                speaker_id=speaker,
                display_name=speaker,
                ref_audio_path=str(ref_path),
                ref_text=" ".join(s.text.strip() for s in group).strip(),
                duration_sec=round(len(clip) / sr, 2),
                quality_score=round(float(score), 3),
                ref_segment_ids=[s.id for s in group],
                qc_flags=[flag] if flag else [],
            )
            log.info("参考音 %s：%.1fs score=%.2f%s", speaker, len(clip) / sr, score, f" ({flag})" if flag else "")

        if not refs:
            raise RuntimeError("没有任何说话人挖掘到参考音频")
        atomic_write_json(ctx.work / "speaker_refs.json", SpeakerRefs(refs=refs))
        return {
            "elapsed_sec": round(time.time() - started, 2),
            "turns": len(refs),
            "words": sum(len(r.ref_text.split()) for r in refs.values()),
        }
