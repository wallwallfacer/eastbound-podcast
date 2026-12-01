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
    """返回 {has_video, duration_sec, width, height}；ID3 内嵌封面不算视频轨。"""
    data = probe(path)
    duration = float(data.get("format", {}).get("duration") or 0.0)
    has_video = False
    width = height = 0
    for stream in data.get("streams", []):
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
    return {"has_video": has_video, "duration_sec": duration, "width": width, "height": height}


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
            return resample_linear(mono, sr, sample_rate)
        except Exception:
            pass
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "decoded.wav"
        extract_wav(path, tmp, sample_rate, 1, ffmpeg_path)
        data, _ = sf.read(str(tmp), dtype="float32", always_2d=True)
        return data.mean(axis=1).astype(np.float32)


def resample_linear(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out or x.size == 0:
        return x.astype(np.float32)
    n_out = int(round(len(x) * sr_out / sr_in))
    idx = np.linspace(0, len(x) - 1, n_out, dtype=np.float64)
    return np.interp(idx, np.arange(len(x)), x).astype(np.float32)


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


def time_stretch(src: str | Path, dst: str | Path, ratio: float, ffmpeg_path: str = "auto") -> Path:
    """保音调变速：优先 rubberband CLI，缺失时降级 ffmpeg atempo（SPEC Stage 6 6.1）。"""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if abs(ratio - 1.0) < 1e-4:
        shutil.copyfile(src, dst)
        return dst
    if shutil.which("rubberband"):
        run(
            [
                "rubberband",
                "--tempo",
                f"{ratio:.6f}",
                "-q",
                str(src),
                str(dst),
            ]
        )
        return dst
    ffmpeg(
        ["-i", str(src), "-filter:a", ",".join(atempo_chain(ratio)), "-ar", "44100", "-ac", "1", str(dst)],
        ffmpeg_path=ffmpeg_path,
    )
    return dst


def make_silence(dst: str | Path, duration: float, sample_rate: int = 44100) -> Path:
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    n = max(1, int(duration * sample_rate))
    write_wav(dst, np.zeros(n, dtype=np.float32), sample_rate)
    return dst


def build_static_cover_canvas(
    cover: str | Path | None,
    out: str | Path,
    resolution: str = "1920x1080",
    color: str = "#111827",
    ffmpeg_path: str = "auto",
) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    w, h = resolution.lower().split("x")
    if cover and Path(cover).exists():
        ffmpeg(
            [
                "-i",
                str(cover),
                "-vf",
                f"scale={w}:{h}:force_original_aspect_ratio=decrease,"
                f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color={color}",
                "-frames:v",
                "1",
                str(out),
            ],
            ffmpeg_path=ffmpeg_path,
        )
    else:
        ffmpeg(
            ["-f", "lavfi", "-i", f"color=c={color}:s={resolution}:d=1", "-frames:v", "1", str(out)],
            ffmpeg_path=ffmpeg_path,
        )
    return out
