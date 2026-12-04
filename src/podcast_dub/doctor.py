"""`dub doctor` 环境自检（SPEC §10.2）。"""

from __future__ import annotations

import importlib
import os
import platform
import shutil
from dataclasses import dataclass
from pathlib import Path

from .config import Settings
from .utils.media import _encoder_names, _filter_names, resolve_ffmpeg

PASS = "PASS"
WARN = "WARN"
FAIL = "FAIL"
SKIP = "SKIP"


@dataclass
class CheckResult:
    name: str
    status: str
    detail: str = ""


def check_platform() -> CheckResult:
    system = platform.system()
    machine = platform.machine()
    if system == "Darwin" and machine == "arm64":
        return CheckResult("平台与架构", PASS, f"{system}/{machine}")
    return CheckResult("平台与架构", WARN, f"{system}/{machine}（MLX 需要 Apple Silicon）")


def check_ffmpeg(cfg: Settings) -> CheckResult:
    binary = resolve_ffmpeg(cfg.tools.ffmpeg_path)
    if not binary or not Path(binary).exists():
        return CheckResult("ffmpeg", FAIL, "未找到 ffmpeg")
    encoders = _encoder_names(binary)
    filters = _filter_names(binary)
    missing = []
    if "h264_videotoolbox" not in encoders:
        missing.append("h264_videotoolbox")
    for name in ("loudnorm", "ass", "subtitles"):
        if name not in filters:
            missing.append(name)
    if missing:
        return CheckResult("ffmpeg", FAIL, f"{binary} 缺少 {', '.join(missing)}")
    return CheckResult("ffmpeg", PASS, binary)


def check_rubberband() -> CheckResult:
    if shutil.which("rubberband"):
        return CheckResult("rubberband", PASS, shutil.which("rubberband") or "")
    return CheckResult("rubberband", WARN, "缺失，将降级为 ffmpeg atempo（brew install rubberband）")


def check_ytdlp() -> CheckResult:
    from .sources.ytdlp_source import ytdlp_version

    try:
        importlib.import_module("yt_dlp")
    except Exception as exc:  # noqa: BLE001
        return CheckResult("yt_dlp", FAIL, f"未安装：{str(exc)[:100]}")
    version = ytdlp_version()
    if not version:
        return CheckResult("yt_dlp", FAIL, "模块可导入但 `-m yt_dlp --version` 失败")
    return CheckResult("yt_dlp", PASS, version)


def check_download_auth(cfg: Settings) -> CheckResult:
    """反爬凭证状态：未配置是 WARN（不影响普通 URL），配置了但文件不存在是 FAIL。"""
    ing = cfg.ingest
    if ing.cookies_from_browser:
        return CheckResult("下载凭证", PASS, f"browser:{ing.cookies_from_browser}")
    if ing.cookies_file:
        path = Path(ing.cookies_file).expanduser()
        if not path.exists():
            return CheckResult("下载凭证", FAIL, f"cookie 文件不存在：{path}")
        return CheckResult("下载凭证", PASS, f"file:{path}")
    return CheckResult(
        "下载凭证",
        WARN,
        "未配置 cookie（YouTube 反爬时加 --cookies-from-browser chrome）",
    )


def check_imports() -> CheckResult:
    modules = ["mlx.core", "mlx_whisper", "mlx_audio", "demucs", "pyannote.audio", "sklearn", "feedparser"]
    missing: list[str] = []
    for name in modules:
        try:
            importlib.import_module(name)
        except Exception:  # noqa: BLE001
            missing.append(name)
    if missing:
        return CheckResult("核心库导入", FAIL, "缺少 " + ", ".join(missing))
    return CheckResult("核心库导入", PASS, ", ".join(modules))


def check_env(cfg: Settings) -> CheckResult:
    missing = [name for name in ("LLM_API_KEY", "HF_TOKEN") if not os.environ.get(name)]
    llm_ok = bool(cfg.llm.api_key)
    if llm_ok and "LLM_API_KEY" in missing:
        missing.remove("LLM_API_KEY")
    if missing:
        hint = ""
        if "HF_TOKEN" in missing:
            hint = "（pyannote 官方管线需要 HF_TOKEN；缺失时自动回退声纹嵌入路径）"
        return CheckResult("必需环境变量", FAIL if "LLM_API_KEY" in missing else WARN, f"缺少 {', '.join(missing)}{hint}")
    return CheckResult("必需环境变量", PASS, "LLM_API_KEY / HF_TOKEN 均已设置")


def check_disk(cfg: Settings) -> CheckResult:
    cfg.workspace.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(cfg.workspace)
    free_gb = usage.free / (1024**3)
    if free_gb < cfg.doctor.min_free_disk_gb:
        return CheckResult("workspace 磁盘", WARN, f"剩余 {free_gb:.1f} GB < {cfg.doctor.min_free_disk_gb} GB")
    return CheckResult("workspace 磁盘", PASS, f"剩余 {free_gb:.1f} GB")


def check_config(cfg: Settings) -> CheckResult:
    problems = []
    if not (0.0 <= cfg.mastering.min_turn_gap_sec <= cfg.mastering.max_turn_gap_sec <= 5.0):
        problems.append("min_turn_gap_sec/max_turn_gap_sec 必须满足 0 <= min <= max <= 5")
    if not (0.0 <= cfg.mastering.tail_pad_sec <= 2.0):
        problems.append("tail_pad_sec 必须在 0..2")
    if cfg.diarization.num_speakers not in {2, 3}:
        problems.append("diarization.num_speakers 必须是 2 或 3")
    if problems:
        return CheckResult("配置合法性", FAIL, "; ".join(problems))
    return CheckResult("配置合法性", PASS, "阈值区间合法")


def check_publisher(cfg: Settings) -> CheckResult:
    if not cfg.publisher.enabled:
        return CheckResult("发布器凭证", SKIP, "SKIP (publisher disabled)")
    missing = [
        name
        for name in ("S3_ACCESS_KEY_ID", "S3_SECRET_ACCESS_KEY")
        if not os.environ.get(name)
    ]
    if not cfg.publisher.public_base_url:
        missing.append("public_base_url")
    if missing:
        return CheckResult("发布器凭证", FAIL, "缺少 " + ", ".join(missing))
    return CheckResult("发布器凭证", PASS, "凭证齐备")


def check_deep(cfg: Settings) -> CheckResult:
    try:
        from pyannote.audio import Model

        model = Model.from_pretrained(cfg.diarization.embedding_model)
        del model
    except Exception as exc:  # noqa: BLE001
        return CheckResult("--deep 模型加载", FAIL, f"pyannote: {str(exc)[:200]}")
    try:
        from mlx_audio.tts.utils import load_model

        for model_id in cfg.tts.active_model_ids:
            model = load_model(model_id)
            del model
        from .utils.memory import release_memory

        release_memory()
    except Exception as exc:  # noqa: BLE001
        return CheckResult("--deep 模型加载", FAIL, f"TTS: {str(exc)[:200]}")
    return CheckResult("--deep 模型加载", PASS, "pyannote + TTS 权重可加载")


def run_checks(cfg: Settings, deep: bool = False) -> list[CheckResult]:
    results = [
        check_platform(),
        check_ffmpeg(cfg),
        check_rubberband(),
        check_ytdlp(),
        check_download_auth(cfg),
        check_imports(),
        check_env(cfg),
        check_disk(cfg),
        check_config(cfg),
        check_publisher(cfg),
    ]
    if deep:
        results.append(check_deep(cfg))
    return results
