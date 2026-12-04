"""音质指标（utils/quality.py）单元测试。"""

from __future__ import annotations

import json

import numpy as np
import pytest

from podcast_dub.models import SpeakerRef, TTSChunkResult
from podcast_dub.utils.media import write_wav
from podcast_dub.utils.quality import (
    cosine,
    evaluate_tts_quality,
    frame_f0,
    iqr,
    median_f0,
)


def sine(freq: float, seconds: float = 1.0, sr: int = 24000, amp: float = 0.3) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_median_f0_detects_pitch():
    assert median_f0(sine(220.0), 24000) == pytest.approx(220.0, abs=4.0)
    assert median_f0(sine(120.0), 24000) == pytest.approx(120.0, abs=4.0)


def test_median_f0_separates_two_voices():
    male = median_f0(sine(130.0), 24000)
    female = median_f0(sine(210.0), 24000)
    assert male is not None and female is not None
    assert female - male > 50


def test_median_f0_on_silence_returns_none():
    assert median_f0(np.zeros(24000, dtype=np.float32), 24000) is None
    assert median_f0(np.zeros(10, dtype=np.float32), 24000) is None


def test_frame_f0_skips_quiet_frames():
    audio = np.concatenate([np.zeros(12000, dtype=np.float32), sine(200.0, 0.5)])
    values = frame_f0(audio, 24000)
    assert values and all(150 < v < 260 for v in values)


def test_iqr_and_cosine():
    assert iqr([1, 2, 3, 4]) == pytest.approx(1.5)
    assert iqr([]) == 0.0
    a = np.array([1.0, 2.0, 3.0])
    assert cosine(a, a) == pytest.approx(1.0)
    assert cosine(a, -a) == pytest.approx(-1.0)
    assert cosine(a, np.zeros(3)) == 0.0


class FakeEmbedder:
    """频率即声纹：同频相似度 1，异频相似度低。"""

    def __init__(self):
        self.calls = 0

    def embed(self, audio: np.ndarray, sr: int) -> np.ndarray:
        self.calls += 1
        f0 = median_f0(audio, sr) or 0.0
        return np.array([f0, 1.0 - abs(f0 - 200.0) / 200.0], dtype=np.float32)

    def unload(self) -> None:
        pass


def test_evaluate_quality_writes_json(cfg, tmp_path):
    work = tmp_path / "work"
    (work / "tts").mkdir(parents=True)
    ref_path = work / "SPEAKER_00.wav"
    write_wav(ref_path, sine(140.0, 1.5), 24000)
    refs = {
        "SPEAKER_00": SpeakerRef(
            speaker_id="SPEAKER_00",
            display_name="主持人",
            ref_audio_path=str(ref_path),
            ref_text="hello",
            duration_sec=1.5,
        )
    }
    results: dict[int, TTSChunkResult] = {}
    for turn_id in range(6):
        path = work / "tts" / f"{turn_id}.wav"
        write_wav(path, sine(140.0, 0.6), 24000)
        results[turn_id] = TTSChunkResult(
            turn_id=turn_id,
            speaker="SPEAKER_00",
            wav_path=str(path),
            actual_duration=0.6,
            target_duration=0.6,
            sample_rate=24000,
        )

    payload = evaluate_tts_quality(
        work, cfg, results, refs, mode="batch4", embedder=FakeEmbedder()
    )

    assert payload["mode"] == "batch4"
    entry = payload["per_speaker"]["SPEAKER_00"]
    assert entry["n"] == 6
    assert entry["f0_median"] == pytest.approx(140.0, abs=5.0)
    assert entry["sim_mean"] > 0.9
    on_disk = json.loads((work / "tts_quality.json").read_text())
    assert on_disk["per_speaker"]["SPEAKER_00"]["n"] == 6
    assert all(results[i].f0_median is not None for i in results)


def test_evaluate_quality_disabled_writes_nothing(cfg, tmp_path):
    cfg.tts.quality.enabled = False
    work = tmp_path / "work"
    work.mkdir()
    assert evaluate_tts_quality(work, cfg, {}, {}, mode="single") == {}
    assert not (work / "tts_quality.json").exists()


def test_evaluate_quality_samples_by_limit(cfg, tmp_path):
    cfg.tts.quality.sample_turns = 3
    work = tmp_path / "work"
    (work / "tts").mkdir(parents=True)
    ref_path = work / "r.wav"
    write_wav(ref_path, sine(150.0, 1.0), 24000)
    refs = {
        "SPEAKER_00": SpeakerRef(
            speaker_id="SPEAKER_00",
            display_name="A",
            ref_audio_path=str(ref_path),
            ref_text="x",
            duration_sec=1.0,
        )
    }
    results = {}
    for turn_id in range(20):
        path = work / "tts" / f"{turn_id}.wav"
        write_wav(path, sine(150.0, 0.4), 24000)
        results[turn_id] = TTSChunkResult(
            turn_id=turn_id,
            speaker="SPEAKER_00",
            wav_path=str(path),
            actual_duration=0.4,
            target_duration=0.4,
            sample_rate=24000,
        )
    payload = evaluate_tts_quality(work, cfg, results, refs, mode="single", embedder=FakeEmbedder())
    assert payload["per_speaker"]["SPEAKER_00"]["n"] == 3


# ------------------- v0.4.0：native 模式音色漂移门禁 -------------------
def _env(tmp_path, freqs):
    work = tmp_path / "work"
    (work / "tts").mkdir(parents=True)
    ref_path = work / "SPEAKER_00.wav"
    write_wav(ref_path, sine(140.0, 1.5), 24000)  # 英文原声（与输出不同音高）
    refs = {
        "SPEAKER_00": SpeakerRef(
            speaker_id="SPEAKER_00",
            ref_audio_path=str(ref_path),
            ref_text="hello",
            duration_sec=1.5,
        )
    }
    results = {}
    for turn_id, freq in enumerate(freqs):
        path = work / "tts" / f"{turn_id}.wav"
        write_wav(path, sine(freq, 0.6), 24000)
        results[turn_id] = TTSChunkResult(
            turn_id=turn_id,
            speaker="SPEAKER_00",
            wav_path=str(path),
            actual_duration=0.6,
            target_duration=0.6,
            sample_rate=24000,
        )
    return work, refs, results


def test_native_mode_does_not_warn_on_ref_similarity(cfg, tmp_path):
    """native 模式用内置中文音色，与英文原声的 sim_mean 天然偏低 —— 不能误报。"""
    work, refs, results = _env(tmp_path, [200.0] * 6)
    payload = evaluate_tts_quality(
        work, cfg, results, refs, mode="native", embedder=FakeEmbedder(), native=True
    )
    entry = payload["per_speaker"]["SPEAKER_00"]
    assert payload["native"] is True
    assert "sim_mean" not in entry  # 不再与英文原声比
    assert entry["self_sim_mean"] > 0.99  # 音色稳定
    assert payload["flags"] == []


class BucketEmbedder:
    """把音高分成两桶、返回近乎正交的向量，模拟「音色换了个人」。"""

    def embed(self, audio: np.ndarray, sr: int) -> np.ndarray:
        f0 = median_f0(audio, sr) or 0.0
        return np.array([1.0, 0.0, 0.0], dtype=np.float32) if f0 >= 160 else np.array(
            [0.0, 1.0, 0.0], dtype=np.float32
        )

    def unload(self) -> None:
        pass


def test_native_mode_flags_voice_drift(cfg, tmp_path):
    """半集 200Hz、半集 120Hz：自相似度掉下来时必须告警。"""
    cfg.tts.quality.self_similarity_warn = 0.95
    work, refs, results = _env(tmp_path, [200.0] * 3 + [120.0] * 3)
    payload = evaluate_tts_quality(
        work, cfg, results, refs, mode="native", embedder=BucketEmbedder(), native=True
    )
    entry = payload["per_speaker"]["SPEAKER_00"]
    assert entry["self_sim_mean"] < cfg.tts.quality.self_similarity_warn
    assert any(flag.startswith("self_sim_low") for flag in payload["flags"])
