"""ffmpeg/ffprobe 封装与音频分析（SPEC §3 utils/media.py、Stage 1/2/6）。"""

from __future__ import annotations

import json
import logging
import math
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# ffmpeg 二进制解析：优先选择同时具备 ass 滤镜与 h264_videotoolbox 的构建
# --------------------------------------------------------------------------
def _filter_names(binary: str) -> set[str]:
    try:
        out = subprocess.run(
            [binary, "-hide_banner", "-filters"], capture_output=True, text=True, timeout=60
        ).stdout
    except Exception:
        return set()
    names = set()
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 3 and ("->" in parts[2]):
            names.add(parts[1])
    return names


def _encoder_names(binary: str) -> set[str]:
    try:
        out = subprocess.run(
            [binary, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=60
        ).stdout
    except Exception:
        return set()
    names = set()
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 2 and len(parts[0]) == 6:
            names.add(parts[1])
    return names


@lru_cache(maxsize=8)
def resolve_ffmpeg(configured: str = "auto") -> str:
    """返回可用的 ffmpeg 路径；auto 时要求具备 ass 滤镜与 h264_videotoolbox。"""
    if configured and configured != "auto":
        return configured
    candidates: list[str] = []
    if shutil.which("ffmpeg"):
        candidates.append(shutil.which("ffmpeg") or "ffmpeg")
    try:
        import imageio_ffmpeg

        candidates.append(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        pass
    fallback = candidates[0] if candidates else "ffmpeg"
    for binary in candidates:
        filters = _filter_names(binary)
        if {"ass", "subtitles"} & filters and "h264_videotoolbox" in _encoder_names(binary):
            return binary
    return fallback


def ffmpeg_has(configured: str, kind: str, name: str) -> bool:
    binary = resolve_ffmpeg(configured)
    if kind == "filter":
        return name in _filter_names(binary)
    return name in _encoder_names(binary)


def ffmpeg_toolchain_dir(workspace_dir: str | Path, configured: str = "auto") -> Path:
    """准备一个含 `ffmpeg`/`ffprobe` 的目录给 yt-dlp 用。

    imageio-ffmpeg 的二进制文件名不是 `ffmpeg`，yt-dlp 只认 `<dir>/ffmpeg`，
    因此这里在 workspace/.bin 下建立稳定软链（SPEC Stage 1 / yt-dlp 集成）。
    """
    bin_dir = Path(workspace_dir).expanduser() / ".bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = Path(resolve_ffmpeg(configured))
    link = bin_dir / "ffmpeg"
    if link.is_symlink() or link.exists():
        try:
            same = link.resolve() == ffmpeg_bin.resolve()
        except OSError:
            same = False
        if not same:
            link.unlink(missing_ok=True)
    if not link.exists():
        link.symlink_to(ffmpeg_bin)
    probe = shutil.which("ffprobe")
    probe_link = bin_dir / "ffprobe"
    if probe and (not probe_link.exists()):
        probe_link.symlink_to(probe)
    return bin_dir


def run(cmd: list[str], check: bool = True, timeout: int | None = None) -> subprocess.CompletedProcess:
    log.debug("run: %s", " ".join(str(c) for c in cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if check and proc.returncode != 0:
        tail = "\n".join((proc.stderr or "").strip().splitlines()[-30:])
        raise RuntimeError(f"命令失败({proc.returncode}): {' '.join(cmd[:6])} ...\n{tail}")
    return proc


def ffmpeg(args: list[str], ffmpeg_path: str = "auto", check: bool = True) -> subprocess.CompletedProcess:
    return run([resolve_ffmpeg(ffmpeg_path), "-hide_banner", "-nostdin", "-y", *args], check=check)


# --------------------------------------------------------------------------
# 探测
# --------------------------------------------------------------------------
def probe(path: str | Path) -> dict:
    out = run(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_streams",
            "-show_format",
            str(path),
        ]
    ).stdout
    return json.loads(out or "{}")


def probe_media_streams(path: str | Path) -> dict:
    """返回 {has_video, has_audio, duration_sec, width, height}；ID3 内嵌封面不算视频轨。"""
    data = probe(path)
    duration = float(data.get("format", {}).get("duration") or 0.0)
    has_video = False
    has_audio = False
    width = height = 0
    for stream in data.get("streams", []):
        if stream.get("codec_type") == "audio":
            has_audio = True
        if stream.get("codec_type") != "video":
            continue
        codec = (stream.get("codec_name") or "").lower()
        if codec in {"mjpeg", "png", "webp", "bmp", "gif"}:
            continue
        if stream.get("disposition", {}).get("attached_pic") == 1:
            continue
        if (stream.get("avg_frame_rate") or "0/0") in {"0/0", "0/1"}:
            continue
        frames = stream.get("nb_frames")
        if frames is not None:
            try:
                if int(frames) <= 1:
                    continue
            except (TypeError, ValueError):
                pass
        has_video = True
        width = int(stream.get("width") or 0)
        height = int(stream.get("height") or 0)
        if not duration:
            try:
                duration = float(stream.get("duration") or 0.0)
            except (TypeError, ValueError):
                duration = 0.0
        break
    return {
        "has_video": has_video,
        "has_audio": has_audio,
        "duration_sec": duration,
        "width": width,
        "height": height,
    }


def media_duration(path: str | Path) -> float:
    return probe_media_streams(path)["duration_sec"]


# --------------------------------------------------------------------------
# 音频抽取 / 解码
# --------------------------------------------------------------------------
def extract_wav(src: str | Path, dst: str | Path, rate: int, channels: int, ffmpeg_path: str = "auto") -> Path:
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg(
        ["-i", str(src), "-vn", "-ac", str(channels), "-ar", str(rate), "-c:a", "pcm_s16le", str(dst)],
        ffmpeg_path=ffmpeg_path,
    )
    return dst


def extract_wav_16k_mono(src: str | Path, dst: str | Path, ffmpeg_path: str = "auto") -> Path:
    return extract_wav(src, dst, 16000, 1, ffmpeg_path)


def extract_wav_44k_stereo(src: str | Path, dst: str | Path, ffmpeg_path: str = "auto") -> Path:
    return extract_wav(src, dst, 44100, 2, ffmpeg_path)


def decode_audio(path: str | Path, sample_rate: int = 16000, ffmpeg_path: str = "auto") -> np.ndarray:
    """解码为单声道 float32 numpy 数组。"""
    import soundfile as sf

    path = Path(path)
    if path.suffix.lower() == ".wav":
        try:
            data, sr = sf.read(str(path), dtype="float32", always_2d=True)
            mono = data.mean(axis=1)
            if sr == sample_rate:
                return mono.astype(np.float32)
            return resample_audio(mono, sr, sample_rate)
        except Exception:
            pass
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "decoded.wav"
        extract_wav(path, tmp, sample_rate, 1, ffmpeg_path)
        data, _ = sf.read(str(tmp), dtype="float32", always_2d=True)
        return data.mean(axis=1).astype(np.float32)


def resample_audio(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """多相抗混叠重采样（scipy `resample_poly`，线性相位 FIR）。

    v0.4.0 起所有正式路径（S2 参考音 / S3 参考音 / S6 上混到 44.1k）都用它：
    `np.interp` 线性插值既不抗混叠（44.1k→24k 会把 12kHz 以上折回可听频段，
    产生「金属味」）又会在上采样时留下阶梯（24k→44.1k 的谐波镜像）。
    """
    arr = np.asarray(x, dtype=np.float32).reshape(-1)
    if arr.size == 0 or sr_in <= 0 or sr_out <= 0 or int(sr_in) == int(sr_out):
        return arr
    from scipy.signal import resample_poly

    g = math.gcd(int(sr_in), int(sr_out))
    out = resample_poly(arr, int(sr_out) // g, int(sr_in) // g)
    return np.asarray(out, dtype=np.float32)


def resample_linear(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """线性插值重采样（保留给极少数需要「最快、最糙」的旁路，正式链路一律用 resample_audio）。"""
    if sr_in == sr_out or x.size == 0:
        return x.astype(np.float32)
    n_out = int(round(len(x) * sr_out / sr_in))
    idx = np.linspace(0, len(x) - 1, n_out, dtype=np.float64)
    return np.interp(idx, np.arange(len(x)), x).astype(np.float32)


def read_wav_sample(path: str | Path, max_seconds: float = 180.0) -> tuple[np.ndarray, int]:
    """读取有限长度的音频样本（长文件取 4 个等距窗口），供底噪/能量评估用。

    整集 1 小时的 44.1kHz 单声道 float32 有 635MB，全量读进内存只为估一个 dB
    不值得；这里最多读 `max_seconds` 秒。
    """
    import soundfile as sf

    with sf.SoundFile(str(path)) as handle:
        sr = int(handle.samplerate)
        total = int(handle.frames)
        want = int(max_seconds * sr)
        if total <= want:
            data = handle.read(dtype="float32", always_2d=True)
        else:
            per = max(1, want // 4)
            chunks = []
            for i in range(4):
                handle.seek(int(i * (total - per) / 3))
                chunks.append(handle.read(per, dtype="float32", always_2d=True))
            data = np.concatenate(chunks, axis=0)
    return data.mean(axis=1).astype(np.float32), sr


def read_wav_mono(path: str | Path) -> tuple[np.ndarray, int]:
    import soundfile as sf

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return data.mean(axis=1).astype(np.float32), sr


def write_wav(path: str | Path, audio: np.ndarray, sample_rate: int) -> Path:
    import soundfile as sf

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    sf.write(str(path), audio, samplerate=sample_rate, subtype="PCM_16")
    return path


# --------------------------------------------------------------------------
# 音频度量
# --------------------------------------------------------------------------
def rms_db(x: np.ndarray) -> float:
    if x.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
    return 20.0 * math.log10(max(rms, 1e-8))


def peak_db(x: np.ndarray) -> float:
    if x.size == 0:
        return -120.0
    return 20.0 * math.log10(max(float(np.max(np.abs(x))), 1e-8))


def _frame_rms_db(x: np.ndarray, sr: int, frame_sec: float = 0.02) -> np.ndarray:
    """按 20ms 帧计算逐帧 RMS(dB)；不足一帧时退化为整段 RMS。"""
    frame = max(1, int(sr * frame_sec))
    n = len(x) // frame
    if n == 0:
        return np.asarray([rms_db(x)], dtype=np.float64)
    frames = x[: n * frame].astype(np.float64).reshape(n, frame)
    return 20 * np.log10(np.maximum(np.sqrt(np.mean(frames**2, axis=1)), 1e-8))


def active_rms_db(x: np.ndarray, sr: int, threshold_db: float = -45.0) -> float:
    """只统计有声帧的能量均方值（dB）——用于跨说话人响度对齐。

    整段 RMS 会被句间静音拉低（长停顿的句子看起来「更轻」），
    按有声帧计算才能对齐说话人真实音量。
    """
    audio = np.asarray(x, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        return -120.0
    frames = _frame_rms_db(audio, sr)
    voiced = frames[frames > threshold_db]
    if voiced.size == 0:
        return rms_db(audio)
    return float(10.0 * np.log10(np.mean(np.power(10.0, voiced / 10.0))))


def estimate_noise_floor_db(x: np.ndarray, sr: int) -> float:
    """静音底噪估计：取能量最低的 15% 帧的中位 RMS(dB)。

    用于 S2 判断「干净棚录播客」——干净人声的底噪通常 < -50dB，
    含音乐的成品节目底噪普遍 > -30dB。
    """
    audio = np.asarray(x, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        return -120.0
    frames = _frame_rms_db(audio, sr)
    if frames.size == 0:
        return rms_db(audio)
    k = max(1, int(round(frames.size * 0.15)))
    lowest = np.sort(frames)[:k]
    return float(np.median(lowest))


def trim_edge_silence(
    x: np.ndarray,
    sr: int,
    threshold_db: float = -45.0,
    pad_ms: float = 30.0,
) -> np.ndarray:
    """裁掉首尾死寂静音，保留 `pad_ms` 自然气息（TTS 产物前后常带 0.3-0.8s 空响）。"""
    audio = np.asarray(x, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        return audio
    frames = _frame_rms_db(audio, sr)
    voiced = np.flatnonzero(frames > threshold_db)
    if voiced.size == 0:
        return audio  # 全静音：交给 QC 判 silent，这里不改长度
    frame = max(1, int(sr * 0.02))
    pad = int(sr * pad_ms / 1000.0)
    start = max(0, int(voiced[0]) * frame - pad)
    end = min(audio.size, (int(voiced[-1]) + 1) * frame + pad)
    return audio[start:end]


def apply_fade(
    x: np.ndarray,
    sr: int,
    fade_in_ms: float = 10.0,
    fade_out_ms: float = 15.0,
) -> np.ndarray:
    """余弦无关的线性短淡入淡出，消除拼接处的波形跳变（咔嗒声）。"""
    audio = np.array(x, dtype=np.float32, copy=True).reshape(-1)
    if audio.size == 0:
        return audio
    n_in = min(audio.size // 2, int(sr * fade_in_ms / 1000.0))
    n_out = min(audio.size // 2, int(sr * fade_out_ms / 1000.0))
    if n_in > 0:
        audio[:n_in] *= np.linspace(0.0, 1.0, n_in, dtype=np.float32)
    if n_out > 0:
        audio[-n_out:] *= np.linspace(1.0, 0.0, n_out, dtype=np.float32)
    return audio


def effective_speech_sec(x: np.ndarray, sr: int, threshold_db: float = -45.0) -> float:
    """去静音后的有效语音时长。"""
    if x.size == 0:
        return 0.0
    frame = max(1, int(sr * 0.02))
    n = len(x) // frame
    if n == 0:
        return 0.0
    frames = x[: n * frame].reshape(n, frame)
    fr_rms = 20 * np.log10(np.maximum(np.sqrt(np.mean(frames**2, axis=1)), 1e-8))
    return float(np.count_nonzero(fr_rms > threshold_db) * frame / sr)


def longest_internal_silence_sec(x: np.ndarray, sr: int, threshold_db: float = -45.0) -> float:
    if x.size == 0:
        return 0.0
    frame = max(1, int(sr * 0.02))
    n = len(x) // frame
    if n == 0:
        return 0.0
    frames = x[: n * frame].reshape(n, frame)
    fr_rms = 20 * np.log10(np.maximum(np.sqrt(np.mean(frames**2, axis=1)), 1e-8))
    longest = cur = 0
    for value in fr_rms:
        if value <= threshold_db:
            cur += 1
            longest = max(longest, cur)
        else:
            cur = 0
    return float(longest * frame / sr)


# --------------------------------------------------------------------------
# 变速 / 静音 / 封面画布
# --------------------------------------------------------------------------
def atempo_chain(ratio: float) -> list[str]:
    """把任意速度比拆成 ffmpeg atempo 支持的单级区间（0.5–2.0）。"""
    ratio = max(0.25, min(4.0, float(ratio)))
    parts: list[str] = []
    while ratio > 2.0:
        parts.append("atempo=2.0")
        ratio /= 2.0
    while ratio < 0.5:
        parts.append("atempo=0.5")
        ratio /= 0.5
    parts.append(f"atempo={ratio:.6f}")
    return parts


def make_silence(dst: str | Path, duration: float, sample_rate: int = 44100) -> Path:
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    n = max(1, int(duration * sample_rate))
    write_wav(dst, np.zeros(n, dtype=np.float32), sample_rate)
    return dst


