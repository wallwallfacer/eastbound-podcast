"""yt-dlp 适配器：YouTube / X / Apple Podcasts 单集页 / 音频直链（SPEC §5.2 第 3 条）。

下载走子进程 `sys.executable -m yt_dlp`，理由（v0.2.2）：
  * 可设真实超时并 kill，避免卡死的下载挂住整条流水线；
  * stderr 可读，失败原因能原样上抛；
  * argv 是纯数据，可离线单测。

下载后一律经过 `validate_download()` 硬校验（时长/音轨/体积/片段覆盖率），
让失败点在 S1 就暴露，而不是拖到 S2 才报一句看不懂的 Demucs 错误。
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import time
from pathlib import Path

from ..config import Settings
from ..interfaces.source import SourceAdapter
from ..models import Chapter, EpisodeMeta, SourceCandidate
from ..utils.captions import (
    CAPTION_SUFFIXES,
    caption_lang,
    caption_stats,
    captions_usable,
    find_caption_file,
    load_words,
    words_to_segments,
)
from ..utils.io import make_episode_id, parse_section, utcnow_iso
from ..utils.media import ffmpeg, ffmpeg_toolchain_dir, probe_media_streams

log = logging.getLogger(__name__)

__all__ = [
    "DOWNLOAD_HINTS",
    "IMAGE_EXTS",
    "YtdlpSource",
    "apply_cookies_mode",
    "build_args",
    "cookies_mode_label",
    "parse_section",
    "validate_download",
    "write_download_meta",
    "ytdlp_version",
]

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

DOWNLOAD_HINTS = """常见原因与处理：
  1. 平台反爬（YouTube: "Sign in to confirm you're not a bot"）
     → dub add <url> --cookies-from-browser chrome
  2. 网络/代理不稳 → 配置 ingest.use_system_proxy: false
  3. yt-dlp 过旧 → uv pip install -U yt-dlp
  仍失败可先用 video-download skill 手动下载，再 dub add <本地文件>"""


def ytdlp_version() -> str:
    """返回 `yt-dlp --version` 的版本号；不可用时返回空串。"""
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "yt_dlp", "--version"],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return (proc.stdout or "").strip() if proc.returncode == 0 else ""


def build_args(cfg: Settings, uri: str, output_dir: Path, section: str | None = None) -> list[str]:
    """构造 `python -m yt_dlp` 的参数（纯函数，可离线单测）。"""
    ing = cfg.ingest
    args: list[str] = [
        "-f",
        ing.ytdlp_format,
        "-o",
        str(Path(output_dir) / "raw_media.%(ext)s"),
        "--no-playlist",
        "--write-thumbnail",
        "--write-info-json",
        "--no-warnings",
        "--quiet",
        "--retries",
        str(ing.download_retries),
        "--socket-timeout",
        str(ing.socket_timeout_sec),
        "--ffmpeg-location",
        str(ffmpeg_toolchain_dir(cfg.workspace_dir, cfg.tools.ffmpeg_path)),
    ]
    if ing.user_agent:
        args += ["--user-agent", ing.user_agent]
    if ing.fetch_subtitles:
        # 不传 --convert-subs：保留 json3 的逐词时间戳；字幕落独立子目录，不参与 _find_media
        args += [
            "--write-subs",
            "--write-auto-subs",
            "--sub-langs",
            ing.subtitle_langs,
            "--sub-format",
            ing.subtitle_format,
            "-o",
            f"subtitle:{Path(output_dir) / 'captions' / 'raw_media.%(ext)s'}",
        ]
    if not ing.use_system_proxy:
        args += ["--proxy", ""]
    if ing.cookies_from_browser:
        args += ["--cookies-from-browser", ing.cookies_from_browser]
    if ing.cookies_file:
        args += ["--cookies", ing.cookies_file]
    rng = parse_section(section or ing.section)
    if rng:
        start, end = rng
        args += ["--download-sections", f"*{start}-{end}", "--force-keyframes-at-cuts"]
    args.append(uri)
    return args


def validate_download(media: Path, cfg: Settings, section: str | None = None) -> dict:
    """下载后硬校验；返回 {size_bytes, has_video, has_audio, duration_sec, width, height}。"""
    size = media.stat().st_size
    try:
        probe = probe_media_streams(media)
    except Exception as exc:  # noqa: BLE001  ffprobe 读不了 = 不是媒体文件
        raise RuntimeError(
            f"下载不完整：{media.name} 无法解析为媒体文件（{str(exc).splitlines()[0][:120]}）\n"
            f"{DOWNLOAD_HINTS}"
        ) from None
    if probe["duration_sec"] <= 0:
        raise RuntimeError(
            f"下载不完整：{media.name} 时长 {probe['duration_sec']:.1f}s，疑似 CDN 返回了错误页\n"
            f"{DOWNLOAD_HINTS}"
        )
    if not probe["has_audio"]:
        raise RuntimeError(f"下载结果缺少音轨：{media.name}\n{DOWNLOAD_HINTS}")
    rng = parse_section(section or cfg.ingest.section)
    if rng:
        want = (rng[1] - rng[0]) * cfg.ingest.section_duration_ratio_min
        if probe["duration_sec"] < want:
            raise RuntimeError(
                f"片段下载时长不足：期望 ≥{want:.1f}s，实际 {probe['duration_sec']:.1f}s"
                f"（下载范围未生效或源不完整）"
            )
    elif size < cfg.ingest.min_media_bytes:
        raise RuntimeError(
            f"下载文件过小：{size} 字节 < 下限 {cfg.ingest.min_media_bytes} 字节\n{DOWNLOAD_HINTS}"
        )
    return {"size_bytes": size, **probe}


def write_download_meta(output_dir: Path, record: dict) -> Path:
    """写 `download_meta.json`：下载溯源（体积/时长/凭证/版本），便于事后排障。"""
    path = Path(output_dir) / "download_meta.json"
    payload = {"created_at": utcnow_iso(), **record}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


class YtdlpSource(SourceAdapter):  # type: ignore[misc]
    def __init__(self, cfg: Settings):
        self.cfg = cfg

    def can_handle(self, uri: str) -> bool:
        return uri.lower().startswith(("http://", "https://")) and not uri.startswith("rss+")

    def discover(self, uri: str, latest: int = 1, match: str | None = None) -> list[SourceCandidate]:
        import yt_dlp

        opts = {
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "socket_timeout": self.cfg.ingest.socket_timeout_sec,
        }
        if self.cfg.ingest.cookies_from_browser:
            opts["cookiesfrombrowser"] = (self.cfg.ingest.cookies_from_browser,)
        if self.cfg.ingest.cookies_file:
            opts["cookiefile"] = self.cfg.ingest.cookies_file
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(uri, download=False)
        if info.get("_type") == "playlist":
            entries = [e for e in info.get("entries") or [] if e]
        else:
            entries = [info]
        out: list[SourceCandidate] = []
        for entry in entries[:latest]:
            title = entry.get("title") or entry.get("id") or uri
            if match and match.lower() not in title.lower():
                continue
            out.append(
                SourceCandidate(
                    source_type="url",
                    source_uri=entry.get("webpage_url") or uri,
                    title_en=title,
                    channel_name=entry.get("uploader") or entry.get("channel") or "",
                    upload_date=entry.get("upload_date"),
                    duration_sec=entry.get("duration"),
                    description_en=entry.get("description") or "",
                    cover_url=entry.get("thumbnail"),
                )
            )
        return out

    def fetch(self, candidate: SourceCandidate, output_dir: Path) -> EpisodeMeta:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        elapsed = 0.0
        argv = [
            sys.executable,
            "-m",
            "yt_dlp",
            *build_args(self.cfg, candidate.source_uri, output_dir),
        ]
        self._clear_captions(output_dir)
        started = time.time()
        try:
            proc = subprocess.run(
                argv,
                capture_output=True,
                text=True,
                timeout=self.cfg.ingest.download_timeout_sec,
                cwd=str(output_dir),
            )
        except subprocess.TimeoutExpired:
            self._cleanup_partials(output_dir)
            raise RuntimeError(
                f"下载超时（>{self.cfg.ingest.download_timeout_sec}s）：{candidate.source_uri}\n"
                f"{DOWNLOAD_HINTS}"
            ) from None
        media = self._find_media(output_dir)
        if proc.returncode != 0:
            # 字幕/缩略图后处理失败不能拖倒主流程：媒体已完整落盘就继续（v0.3.2）
            if media is not None and self._media_ok(media):
                tail = "\n".join((proc.stderr or "").strip().splitlines()[-3:])
                log.warning(
                    "yt-dlp 退出码 %s，但媒体已完整落盘，继续（字幕/缩略图可能缺失）：%s",
                    proc.returncode,
                    tail.replace("\n", " ")[:300],
                )
            else:
                self._cleanup_partials(output_dir)
                tail = "\n".join((proc.stderr or "").strip().splitlines()[-12:])
                raise RuntimeError(f"yt-dlp 下载失败（退出码 {proc.returncode}）：\n{tail}\n{DOWNLOAD_HINTS}")

        elapsed = time.time() - started
        if media is None:
            raise RuntimeError(f"yt-dlp 未产出媒体文件：{output_dir}\n{DOWNLOAD_HINTS}")
        probe = validate_download(media, self.cfg)
        info = self._load_info(output_dir)
        captions_path, captions_record = self._captions(output_dir, probe["duration_sec"])
        captions_kind = self._captions_kind(info, captions_record.get("lang") or "")

        cover = self._ensure_cover(output_dir)
        title = candidate.title_en or info.get("title") or media.stem
        upload_date = candidate.upload_date or info.get("upload_date")
        if upload_date and len(upload_date) == 8:
            upload_date = f"{upload_date[:4]}-{upload_date[4:6]}-{upload_date[6:]}"

        meta = EpisodeMeta(
            episode_id=make_episode_id(title, candidate.source_uri, upload_date),
            source_uri=candidate.source_uri,
            source_type="url",
            feed_url=candidate.feed_url,
            rss_item_guid=candidate.rss_item_guid,
            title_en=title,
            channel_name=candidate.channel_name or info.get("uploader") or "",
            upload_date=upload_date,
            duration_sec=float(probe["duration_sec"] or candidate.duration_sec or info.get("duration") or 0.0),
            description_en=candidate.description_en or info.get("description") or "",
            original_chapters=self._chapters(info),
            has_video=bool(probe["has_video"]),
            raw_media_path=str(media),
            cover_path=str(cover) if cover else None,
            captions_path=str(captions_path) if captions_path else None,
            captions_kind=captions_kind,
        )
        write_download_meta(
            output_dir,
            {
                "adapter": "ytdlp",
                "source_uri": candidate.source_uri,
                "section": (self.cfg.ingest.section or None),
                "format": self.cfg.ingest.ytdlp_format,
                "cookies_mode": cookies_mode_label(self.cfg),
                "ytdlp_version": ytdlp_version(),
                "size_bytes": probe["size_bytes"],
                "duration_sec": probe["duration_sec"],
                "has_audio": probe["has_audio"],
                "has_video": probe["has_video"],
                "elapsed_sec": round(elapsed, 2),
                "captions": captions_record or None,
            },
        )
        log.info(
            "下载完成：%s（%.1f MiB，%.1fs，凭证=%s）",
            media.name,
            probe["size_bytes"] / 1024 / 1024,
            elapsed,
            cookies_mode_label(self.cfg),
        )
        if captions_path is not None:
            log.info(
                "字幕：%s（kind=%s 覆盖率=%.2f 可用=%s）",
                captions_path.name,
                captions_kind or "unknown",
                captions_record.get("coverage_ratio", 0.0),
                captions_record.get("usable"),
            )
        return meta

    # -- helpers --------------------------------------------------------
    @staticmethod
    def _clear_captions(output_dir: Path) -> None:
        """清掉上一次尝试残留的字幕，避免不同 lang 的旧文件被选中。"""
        import shutil

        captions = Path(output_dir) / "captions"
        if captions.is_dir():
            shutil.rmtree(captions, ignore_errors=True)

    def _media_ok(self, media: Path) -> bool:
        """非零退出后的保底判定：媒体能过硬校验就当下载成功。"""
        try:
            validate_download(media, self.cfg)
        except Exception:  # noqa: BLE001
            return False
        return True

    @staticmethod
    def _cleanup_partials(output_dir: Path) -> None:
        for part in output_dir.glob("raw_media.*.part"):
            part.unlink(missing_ok=True)

    @staticmethod
    def _load_info(output_dir: Path) -> dict:
        for path in sorted(output_dir.glob("raw_media*.info.json")):
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
        return {}

    @staticmethod
    def _find_media(output_dir: Path) -> Path | None:
        candidates = [
            p
            for p in sorted(output_dir.glob("raw_media.*"))
            if p.suffix.lower() not in IMAGE_EXTS
            and not p.name.endswith(".info.json")
            and not p.name.endswith(".part")
            and p.suffix.lower() not in {'.json', '.txt'}
            and p.suffix.lower() not in CAPTION_SUFFIXES
        ]
        if not candidates:
            return None
        # 优先真实音视频后缀，其次体积最大者
        audio_video = [p for p in candidates if p.suffix.lower() in {".mp4", ".m4a", ".mkv", ".webm", ".mp3", ".wav"}]
        pool = audio_video or candidates
        return max(pool, key=lambda p: p.stat().st_size)

    def _captions(self, output_dir: Path, media_duration: float) -> tuple[Path | None, dict]:
        """下载后扫描字幕并做离线统计（供 S2 决定是否跳过 Whisper）。"""
        path = find_caption_file(output_dir)
        if path is None:
            return None, {}
        rng = parse_section(self.cfg.ingest.section)
        offset = rng[0] if rng else 0.0
        words = load_words(path)
        segments = words_to_segments(
            words, self.cfg, offset_sec=offset, media_duration=media_duration or None
        )
        stats = caption_stats(segments, media_duration)
        usable, problems = captions_usable(stats, self.cfg)
        record = {
            "path": str(path),
            "lang": caption_lang(path),
            "offset_sec": round(offset, 3),
            "usable": usable,
            "problems": problems,
            **stats,
        }
        return path, record

    @staticmethod
    def _captions_kind(info: dict, lang: str) -> str | None:
        """`subtitles` -> manual；`automatic_captions` -> auto（SPEC Stage 2）。

        先用精确 lang 匹配两个字典，再做前缀匹配：否则「人工 en-US + 自动 en」
        会把自动轨误标成 manual。
        """
        key = (lang or "").lower()
        if not key:
            return None
        manual = {str(item).lower() for item in (info.get("subtitles") or {})}
        auto = {str(item).lower() for item in (info.get("automatic_captions") or {})}
        if key in manual:
            return "manual"
        if key in auto:
            return "auto"
        for languages, kind in ((manual, "manual"), (auto, "auto")):
            if any(item.startswith(key) for item in languages):
                return kind
        return None

    def _ensure_cover(self, output_dir: Path) -> Path | None:
        for img in sorted(output_dir.glob("raw_media.*")):
            if img.suffix.lower() not in IMAGE_EXTS:
                continue
            cover = output_dir / "cover.jpg"
            if img.suffix.lower() in {".jpg", ".jpeg"}:
                if img != cover:
                    img.replace(cover)
            else:
                ffmpeg(["-i", str(img), "-frames:v", "1", str(cover)], ffmpeg_path=self.cfg.tools.ffmpeg_path)
                img.unlink(missing_ok=True)
            return cover
        return None

    @staticmethod
    def _chapters(info: dict) -> list[Chapter]:
        chapters = []
        for item in info.get("chapters") or []:
            try:
                chapters.append(
                    Chapter(
                        start_sec=float(item.get("start_time") or 0.0),
                        end_sec=float(item.get("end_time") or 0.0),
                        title=str(item.get("title") or ""),
                    )
                )
            except Exception:  # noqa: BLE001
                continue
        return chapters


def cookies_mode_label(cfg: Settings) -> str:
    """凭证的人类可读标签，写进日志与 download_meta.json。"""
    if cfg.ingest.cookies_from_browser:
        return f"browser:{cfg.ingest.cookies_from_browser}"
    if cfg.ingest.cookies_file:
        return f"file:{cfg.ingest.cookies_file}"
    return "none"


def apply_cookies_mode(cfg: Settings, mode: str | None) -> None:
    """把 episode 级的 cookies_mode 覆盖到运行时配置（`browser:x` / `file:/p`）。"""
    if not mode:
        return
    kind, _, value = mode.partition(":")
    if not value:
        return
    if kind == "browser":
        cfg.ingest.cookies_from_browser = value
        cfg.ingest.cookies_file = None
    elif kind == "file":
        cfg.ingest.cookies_file = value
        cfg.ingest.cookies_from_browser = None
