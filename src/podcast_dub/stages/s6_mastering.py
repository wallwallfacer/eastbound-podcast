"""Stage 6：三级时间轴对齐 + 混音 + 双语字幕 + 视频封装（SPEC Stage 6）。"""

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
    TTSManifest,
    TranslatedDocument,
    TranslatedTurn,
)
from ..utils.io import atomic_write_json, human_ts
from ..utils.media import (
    build_static_cover_canvas,
    ffmpeg,
    ffmpeg_has,
    media_duration,
    read_wav_mono,
    resample_linear,
    time_stretch,
)
from ..utils.progress import ProgressWriter
from ..utils.subtitles import SubtitleEntry, build_ass, build_srt
from .base import Stage, StageContext

log = logging.getLogger(__name__)

MIX_SR = 44100


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _assign(
    turns: list[TranslatedTurn],
    actual_durations: dict[int, float],
    cfg: Settings,
    global_speed: float,
) -> tuple[list[AlignmentItem], float]:
    m = cfg.mastering
    items: list[AlignmentItem] = []
    prev_end = 0.0
    for turn in sorted(turns, key=lambda t: t.start):
        duration = actual_durations.get(turn.turn_id, turn.target_duration)
        place_start = max(turn.start, prev_end + m.turn_gap_sec)
        avail = max(0.0, turn.end - place_start)
        borrowed = 0.0
        needs_compress = False
        speed = 1.0
        if duration > avail:
            deficit = duration - avail
            borrowed = min(deficit, m.max_silence_borrow_sec)
            avail_eff = avail + borrowed
            if duration > avail_eff and avail_eff > 0:
                speed_raw = duration / avail_eff * global_speed
                if speed_raw > m.max_speed_ratio:
                    needs_compress = True
                    speed = m.max_speed_ratio
                else:
                    speed = speed_raw
            else:
                speed = global_speed
        else:
            # 音频短于时间窗：保持原速，余量留作静音（不为了填满窗口而放慢语速）
            speed = global_speed
        speed = _clamp(speed, m.min_speed_ratio, m.max_speed_ratio)
        place_end = place_start + duration / speed
        items.append(
            AlignmentItem(
                turn_id=turn.turn_id,
                place_start=round(place_start, 4),
                speed_ratio=round(speed, 4),
                borrowed_sec=round(borrowed, 4),
                needs_compress=needs_compress,
            )
        )
        prev_end = place_end
    reference_end = max((t.end for t in turns), default=0.0)
    drift = prev_end - reference_end
    return items, drift


def compute_alignment_plan(
    turns: list[TranslatedTurn],
    actual_durations: dict[int, float],
    cfg: Settings,
) -> AlignmentPlan:
    """纯函数：静音借用 + 变速 + 全局 drift 校正（不读写文件、不调用 ffmpeg/模型）。"""
    if not turns:
        return AlignmentPlan()
    items, drift = _assign(turns, actual_durations, cfg, 1.0)
    g = 1.0
    if abs(drift) > cfg.mastering.drift_warn_sec:
        reference_end = max((t.end for t in turns), default=0.0)
        planned_end = items[-1].place_start + actual_durations.get(items[-1].turn_id, 0.0) / items[-1].speed_ratio
        # 只在“超时”方向做全局加速；比原时间轴更短是合法的（余量留静音）
        if reference_end > 0 and planned_end > reference_end:
            g = min(planned_end / reference_end, cfg.mastering.drift_global_speed_cap)
            items, drift = _assign(turns, actual_durations, cfg, g)
    total = items[-1].place_start + actual_durations.get(items[-1].turn_id, 0.0) / items[-1].speed_ratio
    return AlignmentPlan(
        items=items,
        global_speed_ratio=round(g, 4),
        drift_sec=round(drift, 3),
        total_duration=round(total, 3),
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
    stretch_dir = ctx.work / "stretch"
    stretch_dir.mkdir(parents=True, exist_ok=True)
    total_sec = max(plan.total_duration, 0.0) + 0.5
    total_frames = int(total_sec * MIX_SR) + 1

    entries: dict[int, Path] = {}
    for item in plan.items:
        wav = ctx.work / "tts" / f"{item.turn_id}.wav"
        if abs(item.speed_ratio - 1.0) < 1e-3:
            entries[item.turn_id] = wav
        else:
            dst = stretch_dir / f"{item.turn_id}.wav"
            if not dst.exists():
                time_stretch(wav, dst, item.speed_ratio, ctx.cfg.tools.ffmpeg_path)
            entries[item.turn_id] = dst

    with sf.SoundFile(
        str(out), mode="w", samplerate=MIX_SR, channels=2, subtype="FLOAT"
    ) as handle:
        handle.seek(total_frames - 1)
        handle.write(np.zeros((1, 2), dtype=np.float32))
        handle.seek(0)
        for item in plan.items:
            src = entries.get(item.turn_id)
            if src is None or not Path(src).exists():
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


def _write_id3(ctx: StageContext, mp3: Path, doc: TranslatedDocument) -> None:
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
    if doc.chapters_zh:
        children: list[str] = []
        for i, chapter in enumerate(doc.chapters_zh):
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


def _subtitle_entries(
    doc: TranslatedDocument, durations: dict[int, float], plan: AlignmentPlan
) -> list[SubtitleEntry]:
    by_id = {t.turn_id: t for t in doc.turns}
    out: list[SubtitleEntry] = []
    for item in plan.items:
        turn = by_id.get(item.turn_id)
        if turn is None:
            continue
        duration = durations.get(item.turn_id, turn.target_duration) / max(item.speed_ratio, 1e-6)
        out.append(
            SubtitleEntry(
                start=item.place_start,
                end=item.place_start + duration,
                zh=turn.text_zh,
                en=turn.text_en,
            )
        )
    return out


def _render_video(ctx: StageContext, audio: Path, ass_path: Path, audio_dur: float) -> Path | None:
    cfg = ctx.cfg
    meta = ctx.meta
    if not meta.render_video:
        log.info("render_video=false，跳过视频封装")
        return None
    out = ctx.dist / "episode_zh.mp4"
    m = cfg.mastering
    has_ass = ffmpeg_has(cfg.tools.ffmpeg_path, "filter", "ass")
    if not has_ass:
        log.warning("当前 ffmpeg 缺少 ass/subtitles 滤镜，无法烧录字幕；将输出无字幕视频")
    vf_parts: list[str] = []
    if has_ass:
        vf_parts.append(f"ass={ass_path}")
    vf_parts.append("format=yuv420p")

    if meta.has_video:
        video_dur = media_duration(meta.raw_media_path)
        diff = audio_dur - video_dur
        if diff > 0.05:
            vf_parts.insert(0, f"tpad=stop_mode=clone:stop_duration={diff:.3f}")
        limit = []
        if video_dur > audio_dur + 0.05:
            limit = ["-t", f"{audio_dur:.3f}"]
            log.warning("原视频比配音长 %.2fs，按配音时长截断", video_dur - audio_dur)
        ffmpeg(
            [
                "-i",
                str(meta.raw_media_path),
                "-i",
                str(audio),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-vf",
                ",".join(vf_parts),
                "-c:v",
                m.video_codec,
                "-b:v",
                m.video_bitrate,
                "-c:a",
                m.video_audio_codec,
                "-b:a",
                m.video_audio_bitrate,
                *limit,
                "-shortest",
                "-movflags",
                "+faststart",
                str(out),
            ],
            ffmpeg_path=cfg.tools.ffmpeg_path,
        )
    else:
        bg = build_static_cover_canvas(
            meta.cover_path,
            ctx.work / "video_bg_1080p.png",
            m.audio_only_video_resolution,
            m.cover_canvas_color,
            cfg.tools.ffmpeg_path,
        )
        ffmpeg(
            [
                "-loop",
                "1",
                "-framerate",
                str(m.audio_only_video_fps),
                "-i",
                str(bg),
                "-i",
                str(audio),
                "-vf",
                ",".join(vf_parts),
                "-c:v",
                m.video_codec,
                "-b:v",
                m.video_bitrate,
                "-r",
                str(m.audio_only_video_fps),
                "-c:a",
                m.video_audio_codec,
                "-b:a",
                m.video_audio_bitrate,
                "-t",
                f"{audio_dur:.3f}",
                "-shortest",
                "-movflags",
                "+faststart",
                str(out),
            ],
            ffmpeg_path=cfg.tools.ffmpeg_path,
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
        if abs(plan.drift_sec) > cfg.mastering.drift_warn_sec:
            if plan.global_speed_ratio > 1.0001:
                log.warning(
                    "全局时间轴超时 %.2fs（阈值 %.1fs），已应用 %.3fx 全局加速",
                    plan.drift_sec,
                    cfg.mastering.drift_warn_sec,
                    plan.global_speed_ratio,
                )
            else:
                log.warning(
                    "配音总长比原轴短 %.2fs（阈值 %.1fs），保持原速、差额留静音",
                    abs(plan.drift_sec),
                    cfg.mastering.drift_warn_sec,
                )
        progress.tick(1, note="alignment plan")

        voice = _build_voice_track(ctx, doc, durations, plan)
        mix = _mix_background(ctx, voice)
        progress.tick(1, note="voice track + bg mix")

        mp3 = ctx.dist / "episode_zh.mp3"
        _loudnorm_two_pass(ctx, mix, mp3)
        _write_id3(ctx, mp3, doc)
        audio_dur = media_duration(mp3)
        measured_lufs = _integrated_lufs(ctx, mp3)
        if measured_lufs is not None and abs(measured_lufs - cfg.mastering.target_lufs) > 2.0:
            log.warning(
                "成品响度 %.1f LUFS 偏离目标 %.1f LUFS",
                measured_lufs,
                cfg.mastering.target_lufs,
            )
        progress.tick(1, note=f"mp3 {audio_dur:.1f}s")

        entries = _subtitle_entries(doc, durations, plan)
        build_srt(entries, ctx.dist / "subtitles_bilingual.srt", "bilingual")
        build_srt(entries, ctx.dist / "subtitles_zh.srt", "zh")
        build_srt(entries, ctx.dist / "subtitles_en.srt", "en")
        ass = build_ass(
            entries,
            ctx.work / "subtitles_bilingual.ass",
            cfg.mastering.subtitle_font,
            cfg.mastering.subtitle_max_zh_chars_per_line,
            cfg.mastering.subtitle_zh_offset_sec,
            cfg.mastering.subtitle_max_en_chars_per_line,
        )
        progress.tick(1, note="subtitles")

        video = _render_video(ctx, mp3, ass, audio_dur)
        log.info(
            "Stage6 完成：mp3=%.1fs drift=%.2fs video=%s",
            audio_dur,
            plan.drift_sec,
            video.name if video else "skipped",
        )
        return {
            "elapsed_sec": round(time.time() - started, 2),
            "turns": len(doc.turns),
            "drift_sec": plan.drift_sec,
            "device": None,
        }
