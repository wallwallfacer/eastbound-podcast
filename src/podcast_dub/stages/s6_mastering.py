"""Stage 6：中文独立时间轴 + 混音 + 双语字幕 + MP3（SPEC Stage 6 / v0.3.0）。"""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path

import numpy as np

from ..config import Settings
from ..models import (
    AlignmentItem,
    AlignmentPlan,
    Chapter,
    TTSManifest,
    TranslatedDocument,
    TranslatedTurn,
)
from ..utils.io import atomic_write_json
from ..utils.media import ffmpeg, media_duration, read_wav_mono, resample_linear
from ..utils.progress import ProgressWriter
from ..utils.subtitles import SubtitleEntry, build_ass, build_srt
from ..utils.timeline import remap_chapters, remap_turn_starts
from .base import Stage, StageContext

log = logging.getLogger(__name__)

MIX_SR = 44100


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def compute_alignment_plan(
    turns: list[TranslatedTurn],
    actual_durations: dict[int, float],
    cfg: Settings,
) -> AlignmentPlan:
    """纯函数：按中文实测时长顺序拼接，句间只保留原英文停顿（夹在配置区间内）。

    v0.3.0 起不再把中文钉在英文起点上、也不再为凑时间窗变速：
    中文比英文短是正常的，多出来的时间不会变成句间静音。
    """
    if not turns:
        return AlignmentPlan()

    m = cfg.mastering
    ordered = sorted(turns, key=lambda t: t.start)
    items: list[AlignmentItem] = []
    cursor = 0.0
    for idx, turn in enumerate(ordered):
        duration = max(actual_durations.get(turn.turn_id, turn.target_duration), 0.0)
        place_start = cursor
        place_end = place_start + duration
        items.append(
            AlignmentItem(
                turn_id=turn.turn_id,
                place_start=round(place_start, 4),
                place_end=round(place_end, 4),
            )
        )
        cursor = place_end
        if idx + 1 < len(ordered):
            original_pause = ordered[idx + 1].start - turn.end
            cursor = place_end + _clamp(original_pause, m.min_turn_gap_sec, m.max_turn_gap_sec)

    total = round(items[-1].place_end + m.tail_pad_sec, 3)
    english_span = round(max(t.end for t in ordered) - min(t.start for t in ordered), 3)
    ratio = round(total / english_span, 4) if english_span > 0 else 1.0
    return AlignmentPlan(
        items=items,
        total_duration=total,
        english_span_sec=max(english_span, 0.0),
        length_ratio=ratio,
    )


# --------------------------------------------------------------------------
# 时间轴拼装
# --------------------------------------------------------------------------
def _build_voice_track(
    ctx: StageContext,
    doc: TranslatedDocument,
    durations: dict[int, float],
    plan: AlignmentPlan,
) -> Path:
    import soundfile as sf

    out = ctx.work / "voice_track.wav"
    total_sec = max(plan.total_duration, 0.0) + 0.1
    total_frames = int(total_sec * MIX_SR) + 1

    with sf.SoundFile(
        str(out), mode="w", samplerate=MIX_SR, channels=2, subtype="FLOAT"
    ) as handle:
        handle.seek(total_frames - 1)
        handle.write(np.zeros((1, 2), dtype=np.float32))
        handle.seek(0)
        for item in plan.items:
            src = ctx.work / "tts" / f"{item.turn_id}.wav"
            if not src.exists():
                continue
            audio, sr = read_wav_mono(src)
            if sr != MIX_SR:
                audio = resample_linear(audio, sr, MIX_SR)
            start_frame = int(item.place_start * MIX_SR)
            if start_frame >= total_frames:
                continue
            block = np.repeat(audio.reshape(-1, 1), 2, axis=1).astype(np.float32)
            block = block[: total_frames - start_frame]
            handle.seek(start_frame)
            handle.write(block)
    return out


def _mix_background(ctx: StageContext, voice: Path) -> Path:
    bg = ctx.work / "audio_bg.wav"
    if not bg.exists():
        return voice
    mixed = ctx.work / "mix.wav"
    ffmpeg(
        [
            "-i",
            str(voice),
            "-i",
            str(bg),
            "-filter_complex",
            f"[1:a]volume={ctx.cfg.mastering.bg_duck_db}dB[bg];"
            f"[0:a][bg]amix=inputs=2:duration=first:normalize=0[mix]",
            "-map",
            "[mix]",
            "-ar",
            str(MIX_SR),
            "-ac",
            "2",
            str(mixed),
        ],
        ffmpeg_path=ctx.cfg.tools.ffmpeg_path,
    )
    return mixed


def _loudnorm_two_pass(ctx: StageContext, src: Path, dst_mp3: Path) -> None:
    m = ctx.cfg.mastering
    probe = ffmpeg(
        [
            "-i",
            str(src),
            "-af",
            f"loudnorm=I={m.target_lufs}:TP={m.true_peak_db}:LRA={m.loudness_range}:print_format=json",
            "-f",
            "null",
            "-",
        ],
        ffmpeg_path=ctx.cfg.tools.ffmpeg_path,
        check=False,
    )
    # ffmpeg 的 loudnorm JSON 每行都带 "[Parsed_loudnorm_0 @ 0x..]" 前缀，无法直接 json.loads
    stderr = probe.stderr or ""
    stats: dict[str, str] = {}
    for key in ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset"):
        match = re.search(rf'"{key}"\s*:\s*"?(-?[0-9.]+)"?', stderr)
        if match:
            stats[key] = match.group(1)
    if "input_i" not in stats:
        log.warning("loudnorm 测量失败，退化为单遍动态归一化")
    measured = {
        "measured_I": stats.get("input_i", ""),
        "measured_TP": stats.get("input_tp", ""),
        "measured_LRA": stats.get("input_lra", ""),
        "measured_thresh": stats.get("input_thresh", ""),
        "offset": stats.get("target_offset", "0.0"),
    }
    base = f"loudnorm=I={m.target_lufs}:TP={m.true_peak_db}:LRA={m.loudness_range}"
    if all(measured[k] for k in ("measured_I", "measured_TP", "measured_LRA", "measured_thresh")):
        chain = (
            f"{base}:measured_I={measured['measured_I']}:measured_TP={measured['measured_TP']}"
            f":measured_LRA={measured['measured_LRA']}:measured_thresh={measured['measured_thresh']}"
            f":offset={measured['offset']}:linear=true"
        )
    else:
        chain = base
    ffmpeg(
        [
            "-i",
            str(src),
            "-af",
            chain,
            "-c:a",
            "libmp3lame",
            "-b:a",
            m.mp3_bitrate,
            "-ar",
            str(MIX_SR),
            str(dst_mp3),
        ],
        ffmpeg_path=ctx.cfg.tools.ffmpeg_path,
    )


def _integrated_lufs(ctx: StageContext, path: Path) -> float | None:
    probe = ffmpeg(
        ["-i", str(path), "-af", "loudnorm=print_format=json", "-f", "null", "-"],
        ffmpeg_path=ctx.cfg.tools.ffmpeg_path,
        check=False,
    )
    match = re.search(r'"input_i"\s*:\s*"?(-?[0-9.]+)"?', probe.stderr or "")
    return float(match.group(1)) if match else None


def _write_id3(
    ctx: StageContext, mp3: Path, doc: TranslatedDocument, chapters: list[Chapter]
) -> None:
    from mutagen.id3 import APIC, CHAP, CTOC, ID3, TALB, TIT2, TPE1, TXXX
    from mutagen.mp3 import MP3

    audio = MP3(str(mp3))
    if audio.tags is None:
        audio.add_tags()
    tags = audio.tags
    tags.add(TIT2(encoding=3, text=doc.title_zh or ctx.meta.title_en))
    tags.add(TPE1(encoding=3, text=ctx.meta.channel_name or "PodcastDub"))
    tags.add(TALB(encoding=3, text=ctx.cfg.publisher.podcast_title or "PodcastDub"))
    tags.add(TXXX(encoding=3, desc="episode_id", text=[ctx.meta.episode_id]))
    if chapters:
        children: list[str] = []
        for i, chapter in enumerate(chapters):
            element_id = f"ch{i}"
            children.append(element_id)
            tags.add(
                CHAP(
                    element_id=element_id,
                    start_time=int(chapter.start_sec * 1000),
                    end_time=int(chapter.end_sec * 1000),
                    sub_frames=[
                        TIT2(encoding=3, text=chapter.title),
                    ],
                )
            )
        tags.add(CTOC(element_id="toc", flags=3, child_element_ids=children, sub_frames=[TIT2(encoding=3, text="TOC")]))
    if ctx.meta.cover_path and Path(ctx.meta.cover_path).exists():
        data = Path(ctx.meta.cover_path).read_bytes()
        mime = "image/png" if data[:8] == b"\x89PNG\r\n\x1a\n" else "image/jpeg"
        tags.add(APIC(encoding=3, mime=mime, type=3, desc="Cover", data=data))
    audio.save()


def _subtitle_entries(doc: TranslatedDocument, plan: AlignmentPlan) -> list[SubtitleEntry]:
    by_id = {t.turn_id: t for t in doc.turns}
    out: list[SubtitleEntry] = []
    for item in plan.items:
        turn = by_id.get(item.turn_id)
        if turn is None:
            continue
        out.append(
            SubtitleEntry(
                start=item.place_start,
                end=item.place_end,
                zh=turn.text_zh,
                en=turn.text_en,
            )
        )
    return out


class MasteringStage(Stage):
    name = "s6_mastering"

    def is_complete(self, ctx: StageContext) -> bool:
        return (ctx.dist / "episode_zh.mp3").exists() and (ctx.dist / "subtitles_bilingual.srt").exists()

    def run(self, ctx: StageContext) -> dict:
        started = time.time()
        cfg = ctx.cfg
        ctx.dist.mkdir(parents=True, exist_ok=True)
        doc = TranslatedDocument.model_validate(
            json.loads((ctx.work / "translated_zh.json").read_text(encoding="utf-8"))
        )
        manifest = TTSManifest.model_validate(
            json.loads((ctx.work / "tts_manifest.json").read_text(encoding="utf-8"))
        )
        durations = {item.turn_id: item.actual_duration for item in manifest.items}
        progress = ProgressWriter(ctx.progress_path, "s6", total=4, interval=cfg.pipeline.heartbeat_sec)

        plan = compute_alignment_plan(doc.turns, durations, cfg)
        atomic_write_json(ctx.work / "alignment_plan.json", plan)
        # 中文轴与英文轴时长不同是正常的；只在明显偏长时提示，不介入
        if plan.length_ratio > cfg.mastering.length_ratio_warn:
            log.warning(
                "中文配音比原节目长 %.0f%%（阈值 %.0f%%），语速/翻译可能偏冗长",
                (plan.length_ratio - 1.0) * 100,
                (cfg.mastering.length_ratio_warn - 1.0) * 100,
            )
        elif plan.length_ratio < 0.5:
            log.info("中文配音仅为原节目时长的 %.0f%%（中文信息密度高，正常）", plan.length_ratio * 100)
        progress.tick(1, note="alignment plan")

        voice = _build_voice_track(ctx, doc, durations, plan)
        mix = _mix_background(ctx, voice)
        progress.tick(1, note="voice track + bg mix")

        chapters = remap_chapters(doc.chapters_zh, doc.turns, plan, plan.total_duration)
        atomic_write_json(
            ctx.work / "timeline.json",
            {
                "total_duration": plan.total_duration,
                "english_span_sec": plan.english_span_sec,
                "length_ratio": plan.length_ratio,
                "chapters": [c.model_dump() for c in chapters],
                "turns": {
                    str(k): round(v, 4) for k, v in remap_turn_starts(plan).items()
                },
            },
        )

        mp3 = ctx.dist / "episode_zh.mp3"
        _loudnorm_two_pass(ctx, mix, mp3)
        _write_id3(ctx, mp3, doc, chapters)
        audio_dur = media_duration(mp3)
        measured_lufs = _integrated_lufs(ctx, mp3)
        if measured_lufs is not None and abs(measured_lufs - cfg.mastering.target_lufs) > 2.0:
            log.warning(
                "成品响度 %.1f LUFS 偏离目标 %.1f LUFS",
                measured_lufs,
                cfg.mastering.target_lufs,
            )
        progress.tick(1, note=f"mp3 {audio_dur:.1f}s")

        entries = _subtitle_entries(doc, plan)
        build_srt(entries, ctx.dist / "subtitles_bilingual.srt", "bilingual")
        build_srt(entries, ctx.dist / "subtitles_zh.srt", "zh")
        build_srt(entries, ctx.dist / "subtitles_en.srt", "en")
        build_ass(
            entries,
            ctx.dist / "subtitles_bilingual.ass",
            cfg.mastering.subtitle_font,
            cfg.mastering.subtitle_max_zh_chars_per_line,
            cfg.mastering.subtitle_zh_offset_sec,
            cfg.mastering.subtitle_max_en_chars_per_line,
        )
        progress.tick(1, note="subtitles")

        log.info(
            "Stage6 完成：mp3=%.1fs total=%.1fs 原轴=%.1fs 比例=%.2f",
            audio_dur,
            plan.total_duration,
            plan.english_span_sec,
            plan.length_ratio,
        )
        return {
            "elapsed_sec": round(time.time() - started, 2),
            "turns": len(doc.turns),
            "length_ratio": plan.length_ratio,
            "device": None,
        }
