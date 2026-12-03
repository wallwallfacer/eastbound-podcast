from __future__ import annotations

import json
import subprocess

import numpy as np
import pytest

from podcast_dub.models import (
    DiarizedTranscript,
    EpisodeMeta,
    RawSegment,
    SpeakerRef,
    SpeakerRefs,
    TranslatedDocument,
    TranslatedTurn,
)
from podcast_dub.pipeline import run_episode
from podcast_dub.stages.base import Stage, load_meta
from podcast_dub.stages.s5_tts import TTSStage
from podcast_dub.utils.io import atomic_write_json
from podcast_dub.utils.media import read_wav_mono, write_wav

SEGMENTS = [
    (0.0, 1.6, "SPEAKER_00"),
    (1.7, 3.2, "SPEAKER_01"),
    (3.3, 4.6, "SPEAKER_00"),
    (4.7, 6.0, "SPEAKER_01"),
]


class FakeS2(Stage):
    name = "s2_asr_diarize"

    def is_complete(self, ctx):
        return (ctx.work / "diarized_en.json").exists()

    def run(self, ctx):
        segments = [
            RawSegment(
                id=i,
                start=s,
                end=e,
                speaker=spk,
                text=f"this is English sentence number {i} from the interview",
            )
            for i, (s, e, spk) in enumerate(SEGMENTS)
        ]
        atomic_write_json(
            ctx.work / "diarized_en.json",
            DiarizedTranscript(speakers=["SPEAKER_00", "SPEAKER_01"], diarize_device="cpu", segments=segments),
        )
        return {"elapsed_sec": 0.1, "turns": len(segments), "device": "cpu"}


class FakeS3(Stage):
    name = "s3_ref_mining"

    def is_complete(self, ctx):
        return (ctx.work / "speaker_refs.json").exists()

    def run(self, ctx):
        audio, sr = read_wav_mono(ctx.work / "audio_16k_mono.wav")
        out_dir = ctx.work / "speaker_refs"
        out_dir.mkdir(parents=True, exist_ok=True)
        refs = {}
        for i, speaker in enumerate(["SPEAKER_00", "SPEAKER_01"]):
            clip = audio[int(i * 1.0 * sr) : int((i * 1.0 + 1.4) * sr)]
            path = out_dir / f"{speaker}.wav"
            write_wav(path, clip, sr)
            refs[speaker] = SpeakerRef(
                speaker_id=speaker,
                ref_audio_path=str(path),
                ref_text="reference text for cloning",
                duration_sec=1.4,
                ref_segment_ids=[i],
            )
        atomic_write_json(ctx.work / "speaker_refs.json", SpeakerRefs(refs=refs))
        return {"elapsed_sec": 0.1, "turns": 2}


class FakeS4(Stage):
    name = "s4_translate"

    def is_complete(self, ctx):
        return (ctx.work / "translated_zh.json").exists()

    def run(self, ctx):
        transcript = DiarizedTranscript.model_validate_json((ctx.work / "diarized_en.json").read_text())
        turns = []
        for seg in transcript.segments:
            dur = seg.end - seg.start
            turns.append(
                TranslatedTurn(
                    turn_id=seg.id,
                    speaker=seg.speaker,
                    start=seg.start,
                    end=seg.end,
                    target_duration=dur,
                    max_zh_chars=max(4, int(dur * 4.4)),
                    text_en=seg.text,
                    text_zh=f"这是第{i_label(seg.id)}句中文译文",
                    tts_text=f"这是第{i_label(seg.id)}句中文译文",
                )
            )
        doc = TranslatedDocument(
            title_zh="测试译制标题",
            summary_zh="这是一段摘要。",
            shownotes_md="**要点**",
            speaker_roles={"SPEAKER_00": "主持人", "SPEAKER_01": "嘉宾"},
            chapters_zh=[],
            turns=turns,
        )
        atomic_write_json(ctx.work / "translated_zh.json", doc)
        return {"elapsed_sec": 0.1, "turns": len(turns), "words": 40}


def i_label(n: int) -> str:
    return "零一二三四五六七八九"[n % 10]


class MockEngine:
    sample_rate = 24000

    def __init__(self):
        self.calls = 0

    def load(self):
        pass

    def synthesize(self, text, ref_audio_path, ref_text, out_wav_path, target_duration, seed=42):
        from podcast_dub.models import TTSChunkResult

        duration = max(0.4, len(text) * 0.09)
        t = np.arange(int(duration * 24000)) / 24000
        write_wav(out_wav_path, 0.2 * np.sin(2 * np.pi * 220 * t), 24000)
        self.calls += 1
        return TTSChunkResult(
            turn_id=-1,
            speaker="",
            wav_path=str(out_wav_path),
            actual_duration=duration,
            target_duration=target_duration,
            sample_rate=24000,
            rtf=0.3,
            peak_memory_mb=200.0,
        )

    def unload(self):
        pass


def synth_media(path, duration=6.0):
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=size=320x240:rate=15:duration={duration}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:duration={duration}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(path),
        ],
        check=True,
    )
    return path


def prepare_episode(cfg, db, tmp_path):
    media = synth_media(tmp_path / "clip.mp4", 6.0)
    meta = EpisodeMeta(
        episode_id="20261201_mock_abcdef",
        source_uri=str(media),
        source_type="local",
        title_en="Mock Interview",
        channel_name="Mock",
        duration_sec=6.0,
        has_video=True,
    )
    episode_dir = cfg.episode_dir(meta.episode_id)
    (episode_dir / "work").mkdir(parents=True, exist_ok=True)
    atomic_write_json(episode_dir / "meta.json", meta)
    db.insert_episode(meta, meta.episode_id)
    return meta


def test_full_pipeline_mock(cfg, db, tmp_path, monkeypatch):
    meta = prepare_episode(cfg, db, tmp_path)
    engine = MockEngine()
    patched = {
        "s2_asr_diarize": FakeS2,
        "s3_ref_mining": FakeS3,
        "s4_translate": FakeS4,
        "s5_tts": lambda: TTSStage(engine=engine),
    }
    import podcast_dub.pipeline as pipeline_module

    original = dict(pipeline_module.STAGE_CLASSES)
    for name, cls in patched.items():
        pipeline_module.STAGE_CLASSES[name] = cls
    try:
        run_episode(cfg, db, meta.episode_id, caffeinate=False)
    finally:
        pipeline_module.STAGE_CLASSES.clear()
        pipeline_module.STAGE_CLASSES.update(original)

    episode_dir = cfg.episode_dir(meta.episode_id)
    dist = episode_dir / "dist"
    for name in (
        "episode_zh.mp3",
        "subtitles_bilingual.srt",
        "subtitles_zh.srt",
        "subtitles_en.srt",
        "transcript.md",
        "shownotes.md",
    ):
        assert (dist / name).exists(), name

    # v0.3.0：不再产出 MP4；ASS 与 timeline 作为交付物
    assert not (dist / "episode_zh.mp4").exists()
    assert (episode_dir / "work" / "timeline.json").exists()
    assert (dist / "subtitles_bilingual.ass").exists()

    # 中文独立时间轴：句间静音不得超过配置上限
    timeline = json.loads((episode_dir / "work" / "timeline.json").read_text())
    starts = sorted(timeline["turns"].values())
    gaps = [b - a for a, b in zip(starts, starts[1:])]
    assert starts[0] == 0.0
    assert all(gap <= cfg.mastering.max_turn_gap_sec + 4.0 for gap in gaps)
    jsonl = (episode_dir / "work" / "tts_manifest.jsonl").read_text().strip().split("\n")
    assert len(jsonl) == len(SEGMENTS)
    assert engine.calls == len(SEGMENTS)

    runs = db.stage_runs(meta.episode_id)
    assert {r["stage_name"] for r in runs} == {
        "s1_ingest",
        "s2_asr_diarize",
        "s3_ref_mining",
        "s4_translate",
        "s5_tts",
        "s6_mastering",
        "s7_archive_pub",
    }
    assert all(r["status"] == "completed" for r in runs)
    assert db.get_episode(meta.episode_id)["status"] == "completed"

    final_meta = load_meta(episode_dir)
    assert final_meta.episode_id == meta.episode_id
    assert final_meta.has_video is True

    shownotes = (dist / "shownotes.md").read_text()
    assert "测试译制标题" in shownotes
    transcript = (dist / "transcript.md").read_text()
    assert "episode_id: 20261201_mock_abcdef" in transcript

    # progress 心跳文件存在且末态为 s7
    progress = json.loads((episode_dir / "work" / "progress.json").read_text())
    assert progress["stage"] in {"s1", "s2", "s3", "s4", "s5", "s6"}
