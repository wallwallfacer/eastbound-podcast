"""v0.4.0 音频 DSP 基础层：抗混叠重采样 / 静音裁剪 / 淡入淡出 / 能量度量。

这些函数是「金属味、阶梯感、咔嗒声」三个听感缺陷的直接修复点，
因此测试都以可度量的频谱/能量指标为断言，不依赖听感。
"""

from __future__ import annotations

import numpy as np
import pytest

from podcast_dub.utils.media import (
    active_rms_db,
    apply_fade,
    estimate_noise_floor_db,
    read_wav_mono,
    resample_audio,
    resample_linear,
    trim_edge_silence,
    write_wav,
)

SR_HI = 44100
SR_LO = 24000


def tone(freq: float, seconds: float, sr: int, amp: float = 0.3) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def band_energy(x: np.ndarray, sr: int, freq: float, half_width_bins: int = 3) -> float:
    """频点附近的窄带能量（Hann 窗 + rFFT）。"""
    n = len(x)
    if n == 0:
        return 0.0
    window = np.hanning(n)
    spectrum = np.abs(np.fft.rfft(x * window))
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    idx = int(np.argmin(np.abs(freqs - freq)))
    band = spectrum[max(0, idx - half_width_bins) : idx + half_width_bins + 1]
    return float(np.sum(band**2))


# --------------------------------------------------------------------------
# resample_audio
# --------------------------------------------------------------------------
def test_resample_audio_downsample_preserves_tone():
    x = tone(1000.0, 0.5, SR_HI, amp=0.5)
    y = resample_audio(x, SR_HI, SR_LO)
    assert y.dtype == np.float32
    assert len(y) == pytest.approx(len(x) * SR_LO / SR_HI, rel=1e-3, abs=2)
    # 1kHz 远低于 12kHz Nyquist：幅值必须保持（RMS ≈ 0.5/√2）
    rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2)))
    assert rms == pytest.approx(0.5 / np.sqrt(2), abs=0.02)


def test_resample_audio_suppresses_aliasing():
    """16kHz 音在 44.1k→24k 时越过 Nyquist，必须被抗混叠滤波挡住（线性插值会折到 8kHz）。"""
    x = tone(16000.0, 0.5, SR_HI, amp=0.5)
    poly = resample_audio(x, SR_HI, SR_LO)
    linear = resample_linear(x, SR_HI, SR_LO)
    alias_poly = band_energy(poly, SR_LO, 8000.0)
    alias_linear = band_energy(linear, SR_LO, 8000.0)
    assert alias_linear > 0.0
    assert alias_poly < alias_linear / 100.0  # 至少 20dB 以上的额外抑制


def test_resample_audio_upsample_length_exact():
    x = tone(440.0, 0.25, 48000)
    y = resample_audio(x, 48000, 44100)
    assert len(y) == int(len(x) * 44100 / 48000)  # 精确整除长度


def test_resample_audio_noop_and_empty():
    x = tone(220.0, 0.1, SR_LO)
    assert resample_audio(x, SR_LO, SR_LO) is x or np.array_equal(resample_audio(x, SR_LO, SR_LO), x)
    empty = resample_audio(np.zeros(0, dtype=np.float32), SR_HI, SR_LO)
    assert empty.size == 0


# --------------------------------------------------------------------------
# trim_edge_silence / apply_fade
# --------------------------------------------------------------------------
def test_trim_edge_silence_removes_padding_and_keeps_pad_ms():
    sr = SR_LO
    core = tone(300.0, 1.0, sr)
    pad = np.zeros(int(0.4 * sr), dtype=np.float32)
    audio = np.concatenate([pad, core, pad])
    out = trim_edge_silence(audio, sr, threshold_db=-45.0, pad_ms=30.0)
    pad_samples = int(0.03 * sr)
    assert len(out) == pytest.approx(len(core) + 2 * pad_samples, abs=pad_samples)
    assert len(out) < len(audio)


def test_trim_edge_silence_keeps_all_silent_input():
    sr = SR_LO
    audio = np.zeros(int(0.5 * sr), dtype=np.float32)
    assert len(trim_edge_silence(audio, sr)) == len(audio)


def test_apply_fade_zeroes_edges_without_touching_body():
    sr = SR_LO
    audio = np.full(int(1.0 * sr), 0.5, dtype=np.float32)
    out = apply_fade(audio, sr, fade_in_ms=10.0, fade_out_ms=15.0)
    assert out[0] == pytest.approx(0.0)
    assert out[-1] == pytest.approx(0.0)
    # 中段不被改动
    assert out[len(out) // 2] == pytest.approx(0.5)
    # 单调上升/下降，无跳变
    assert np.all(np.diff(out[: int(0.01 * sr)]) >= -1e-6)
    assert np.all(np.diff(out[-int(0.015 * sr) :]) <= 1e-6)
    assert out.dtype == np.float32


def test_apply_fade_on_very_short_clip_does_not_explode():
    audio = np.full(40, 0.5, dtype=np.float32)
    out = apply_fade(audio, 24000, fade_in_ms=10.0, fade_out_ms=15.0)
    assert len(out) == len(audio)


# --------------------------------------------------------------------------
# active_rms_db / estimate_noise_floor_db
# --------------------------------------------------------------------------
def test_active_rms_db_ignores_silence():
    sr = SR_LO
    audio = np.concatenate([np.zeros(sr, dtype=np.float32), tone(440.0, 1.0, sr, amp=0.5)])
    # 整体 RMS 会因前半段静音低约 3dB；有声帧 RMS 应≈ -9dB
    assert active_rms_db(audio, sr) == pytest.approx(-9.03, abs=1.0)


def test_active_rms_db_on_pure_silence():
    assert active_rms_db(np.zeros(SR_LO, dtype=np.float32), SR_LO) <= -60.0


def test_estimate_noise_floor_separates_clean_and_noisy():
    sr = SR_LO
    clean = np.concatenate([np.zeros(int(0.5 * sr), dtype=np.float32), tone(300.0, 1.0, sr)])
    noisy_bed = 0.02 * np.random.RandomState(0).randn(int(1.5 * sr)).astype(np.float32)
    noisy = noisy_bed + np.concatenate(
        [np.zeros(int(0.5 * sr), dtype=np.float32), tone(300.0, 1.0, sr)]
    )
    assert estimate_noise_floor_db(clean, sr) < -50.0
    assert estimate_noise_floor_db(noisy, sr) > -40.0


def test_estimate_noise_floor_on_silence_is_very_low():
    assert estimate_noise_floor_db(np.zeros(SR_LO, dtype=np.float32), SR_LO) < -80.0


# --------------------------------------------------------------------------
# 与 WAV 读写联动（S6 实际调用路径）
# --------------------------------------------------------------------------
def test_dsp_pipeline_on_wav_roundtrip(tmp_path):
    sr = 24000
    src = tmp_path / "src.wav"
    audio = np.concatenate(
        [np.zeros(2400, dtype=np.float32), tone(220.0, 0.5, sr), np.zeros(2400, dtype=np.float32)]
    )
    write_wav(src, audio, sr)
    back, back_sr = read_wav_mono(src)
    assert back_sr == sr

    trimmed = trim_edge_silence(back, back_sr, pad_ms=10.0)
    faded = apply_fade(trimmed, back_sr, 10.0, 15.0)
    up = resample_audio(faded, back_sr, 44100)
    out = tmp_path / "out.wav"
    write_wav(out, up, 44100)
    final, final_sr = read_wav_mono(out)
    assert final_sr == 44100
    assert len(final) == pytest.approx(len(faded) * 44100 / 24000, rel=1e-3, abs=2)
    assert active_rms_db(final, final_sr) == pytest.approx(-13.5, abs=1.0)  # amp=0.3 -> -13.5dB
