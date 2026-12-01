"""双语 SRT（三份）与 ASS 生成（SPEC Stage 6 6.3）。"""

from __future__ import annotations

import math
import textwrap
from dataclasses import dataclass
from pathlib import Path

from .io import atomic_write_text


@dataclass
class SubtitleEntry:
    start: float
    end: float
    zh: str
    en: str


def _srt_time(sec: float) -> str:
    ms = int(round(max(0.0, sec) * 1000))
    h, rem = divmod(ms, 3600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _ass_time(sec: float) -> str:
    cs = int(round(max(0.0, sec) * 100))
    h, rem = divmod(cs, 360_000)
    m, rem = divmod(rem, 6000)
    s, cs = divmod(rem, 100)
    return f"{h:d}:{m:02d}:{s:02d}.{cs:02d}"


def _wrap_zh(text: str, limit: int) -> list[str]:
    """按字数均分折行（避免出现最后一行只剩 1 个字）。"""
    if limit <= 0 or len(text) <= limit:
        return [text]
    lines = math.ceil(len(text) / limit)
    width = math.ceil(len(text) / lines)
    return [text[i : i + width] for i in range(0, len(text), width)]


def build_srt(entries: list[SubtitleEntry], path: str | Path, mode: str = "bilingual") -> Path:
    blocks: list[str] = []
    for i, entry in enumerate(entries, start=1):
        if mode == "bilingual":
            body = f"{entry.zh}\n{entry.en}" if entry.en else entry.zh
        elif mode == "zh":
            body = entry.zh
        else:
            body = entry.en
        blocks.append(f"{i}\n{_srt_time(entry.start)} --> {_srt_time(entry.end)}\n{body}\n")
    return atomic_write_text(path, "\n".join(blocks))


def build_ass(
    entries: list[SubtitleEntry],
    path: str | Path,
    font: str = "PingFang SC",
    max_zh_chars_per_line: int = 18,
    offset_sec: float = 0.0,
    max_en_chars_per_line: int = 72,
) -> Path:
    header = f"""[Script Info]
; PodcastDub bilingual subtitles
ScriptType: v4.00+
WrapStyle: 0
ScaledBorderAndShadow: yes
PlayResX: 1920
PlayResY: 1080

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: ZH,{font},56,&H00FFFFFF,&H000000FF,&H00101010,&H64000000,0,0,0,0,100,100,0,0,1,3,1,2,120,120,150,1
Style: EN,{font},38,&H00E8E8E8,&H000000FF,&H00101010,&H64000000,0,0,0,0,100,100,0,0,1,2,1,2,120,120,45,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header.rstrip("\n")]
    for entry in entries:
        start = entry.start + offset_sec
        end = max(start + 0.2, entry.end + offset_sec)
        zh_lines = _wrap_zh(entry.zh, max_zh_chars_per_line) if entry.zh else []
        zh_text = "\\N".join(zh_lines)
        if zh_text:
            lines.append(
                f"Dialogue: 0,{_ass_time(start)},{_ass_time(end)},ZH,,0,0,0,,{_ass_escape(zh_text)}"
            )
        if entry.en:
            en_text = "\\N".join(textwrap.wrap(entry.en, width=max(20, max_en_chars_per_line)) or [entry.en])
            lines.append(
                f"Dialogue: 1,{_ass_time(start)},{_ass_time(end)},EN,,0,0,0,,{_ass_escape(en_text)}"
            )
    return atomic_write_text(path, "\n".join(lines) + "\n")


def _ass_escape(text: str) -> str:
    return text.replace("{", "(").replace("}", ")").strip()
