"""Stage 3：黄金参考音色自动挖掘 + 说话人声学画像（SPEC Stage 3）。

v0.4.0 起参考音不再「随便挑一段长音频」：
- 时长收紧到 6-10s（目标 8s），更适合 Qwen3-TTS / VoxCPM2 的参考窗口；
- 优先完整句边界（头尾都落在句末标点上），半句截断大幅降权；
- 按比例惩罚 um/uh/you know 等口癖（口癖会直接污染克隆出的韵律）；
- 重采样改走 `resample_audio`（抗混叠），不再线性插值；
- 额外估算中位基频与性别，供 S5 原生中文音色自动配对。
"""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path

import numpy as np

from ..config import Settings
from ..models import DiarizedTranscript, RawSegment, SpeakerRef, SpeakerRefs
from ..utils.io import atomic_write_json
from ..utils.media import (
    peak_db,
    read_wav_mono,
    resample_audio,
    rms_db,
    write_wav,
)
from ..utils.quality import median_f0
from .base import Stage, StageContext

log = logging.getLogger(__name__)

REF_TARGET_SR = 24000

# 口癖权重：填充词权重最高，「like/actually」这类语义词只轻微惩罚
_DISFLUENCY_WEIGHTS: tuple[tuple[str, float], ...] = (
    ("you know", 0.75),
    ("i mean", 0.75),
    ("sort of", 0.5),
    ("kind of", 0.5),
    ("umm", 1.0),
    ("um", 1.0),
    ("uhh", 1.0),
    ("uh", 1.0),
    ("erm", 1.0),
    ("hmm", 1.0),
    ("like", 0.25),
    ("actually", 0.25),
    ("basically", 0.25),
)

_WORD_RE = re.compile(r"[a-z']+")
_SENTENCE_ENDS = (".", "?", "!", "。", "？", "！")


def _ends_sentence(text: str) -> bool:
    return (text or "").rstrip().endswith(_SENTENCE_ENDS)


def disfluency_ratio(text: str) -> float:
    """口癖加权占比（0.0 = 完全干净），按词数归一，最高 1.0。"""
    words = _WORD_RE.findall((text or "").lower())
    if not words:
        return 0.0
    tokens = " ".join(words)
    score = 0.0
    for phrase, weight in _DISFLUENCY_WEIGHTS:
        pattern = r"(?<![a-z])" + re.escape(phrase) + r"(?![a-z])"
        score += weight * len(re.findall(pattern, tokens))
    return min(1.0, score / len(words))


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
    *,
    disfluency: float = 0.0,
    starts_clean: bool = True,
    ends_clean: bool = True,
) -> float | None:
    """候选组打分；返回 None 表示硬性淘汰。

    `disfluency` 为口癖占比（0-1），`starts_clean`/`ends_clean` 表示候选头尾
    是否落在完整句边界上。
    """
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
    score = (
        1.0
        - abs(duration - rm.target_duration_sec) / max(rm.duration_tolerance_sec, 1e-6)
        + 0.3 * speech_density
    )
    if ends_clean:
        score += rm.sentence_bonus
    if starts_clean:
        score += rm.clean_start_bonus
    if not starts_clean and not ends_clean:
        score -= rm.broken_boundary_penalty
    score -= min(rm.disfluency_penalty_max, 2.5 * max(0.0, disfluency))
    return score


def select_reference(
    speaker_segments: list[RawSegment],
    audio: np.ndarray,
    sr: int,
    cfg: Settings,
) -> tuple[list[RawSegment], float, str] | None:
    """返回 (选中段列表, 质量分, 兜底标记)。"""
    best: tuple[float, list[RawSegment]] | None = None
    cursor = 0
    for group in candidate_groups(speaker_segments, cfg):
        while cursor < len(speaker_segments) and speaker_segments[cursor] is not group[0]:
            cursor += 1
        start = group[0].start
        end = group[-1].end
        clip = audio[int(start * sr) : int(end * sr)]
        if clip.size == 0:
            continue
        duration = len(clip) / sr
        text = " ".join(s.text.strip() for s in group).strip()
        words = len(text.split())
        ends_clean = _ends_sentence(group[-1].text)
        starts_clean = cursor == 0 or _ends_sentence(speaker_segments[cursor - 1].text)
        score = score_group(
            duration,
            words,
            rms_db(clip),
            peak_db(clip),
            cfg,
            disfluency=disfluency_ratio(text),
            starts_clean=starts_clean,
            ends_clean=ends_clean,
        )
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


def profile_voice(clip: np.ndarray, sr: int, cfg: Settings) -> tuple[float | None, str]:
    """估算中位基频与性别（男 < gender_male_max_hz <= 女）。"""
    f0 = median_f0(clip, sr)
    if f0 is None:
        return None, "unknown"
    return round(float(f0), 2), ("male" if f0 < cfg.ref_mining.gender_male_max_hz else "female")


class RefMiningStage(Stage):
    name = "s3_ref_mining"

    def is_complete(self, ctx: StageContext) -> bool:
        path = ctx.work / "speaker_refs.json"
        return path.exists() and (ctx.work / "speaker_refs").is_dir()

    def ref_source(self, ctx: StageContext) -> Path:
        vocals = ctx.work / "audio_vocals.wav"
        if vocals.exists():
            return vocals
        return ctx.work / "audio_16k_mono.wav"

    def _override(
        self, ctx: StageContext, speaker: str, ref_path: Path
    ) -> SpeakerRef | None:
        """用户自带中文参考音：直接覆盖挖掘结果。"""
        entry = (ctx.cfg.tts.speaker_ref_overrides or {}).get(speaker)
        if not entry:
            return None
        source = Path(str(entry.get("path", ""))).expanduser()
        if not source.exists():
            log.warning("speaker_ref_overrides[%s] 指向的 %s 不存在，忽略", speaker, source)
            return None
        audio, sr = read_wav_mono(source)
        clip24 = resample_audio(audio, sr, REF_TARGET_SR)
        write_wav(ref_path, clip24, REF_TARGET_SR)
        f0, gender = profile_voice(clip24, REF_TARGET_SR, ctx.cfg)
        log.info("参考音 %s：使用自带中文参考音 %s（%.1fs）", speaker, source, len(clip24) / REF_TARGET_SR)
        return SpeakerRef(
            speaker_id=speaker,
            display_name=speaker,
            ref_audio_path=str(ref_path),
            ref_text=str(entry.get("text", "")),
            duration_sec=round(len(clip24) / REF_TARGET_SR, 2),
            quality_score=1.0,
            ref_segment_ids=[],
            qc_flags=["ref_override"],
            f0_median_hz=f0,
            gender_guess=gender,  # type: ignore[arg-type]
        )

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
            ref_path = out_dir / f"{speaker}.wav"
            override = self._override(ctx, speaker, ref_path)
            if override is not None:
                refs[speaker] = override
                continue

            segments = [s for s in transcript.segments if s.speaker == speaker]
            picked = select_reference(segments, audio, sr, cfg)
            if picked is None:
                log.warning("说话人 %s 无可用参考音频，跳过", speaker)
                continue
            group, score, flag = picked
            clip = _slice_audio(audio, sr, group)
            clip24 = resample_audio(clip, sr, REF_TARGET_SR)
            write_wav(ref_path, clip24, REF_TARGET_SR)
            f0, gender = profile_voice(clip24, REF_TARGET_SR, cfg)
            refs[speaker] = SpeakerRef(
                speaker_id=speaker,
                display_name=speaker,
                ref_audio_path=str(ref_path),
                ref_text=" ".join(s.text.strip() for s in group).strip(),
                duration_sec=round(len(clip) / sr, 2),
                quality_score=round(float(score), 3),
                ref_segment_ids=[s.id for s in group],
                qc_flags=[flag] if flag else [],
                f0_median_hz=f0,
                gender_guess=gender,  # type: ignore[arg-type]
            )
            log.info(
                "参考音 %s：%.1fs score=%.2f f0=%sHz gender=%s%s",
                speaker,
                len(clip) / sr,
                score,
                f"{f0:.0f}" if f0 else "n/a",
                gender,
                f" ({flag})" if flag else "",
            )

        if not refs:
            raise RuntimeError("没有任何说话人挖掘到参考音频")
        atomic_write_json(ctx.work / "speaker_refs.json", SpeakerRefs(refs=refs))
        return {
            "elapsed_sec": round(time.time() - started, 2),
            "turns": len(refs),
            "words": sum(len(r.ref_text.split()) for r in refs.values()),
            "genders": {k: v.gender_guess for k, v in refs.items()},
        }
