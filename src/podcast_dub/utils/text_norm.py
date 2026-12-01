"""中英混读 TTS 文本正则化（SPEC Stage 4 4.6）。"""

from __future__ import annotations

import re

_PAREN_RE = re.compile(r"[（(【\[][^）)】\]]*[）)】\]]")
_MD_RE = re.compile(r"[*_#`>~]+")
_WS_RE = re.compile(r"[ \t\u3000]+")
_ACR_RE_CACHE: dict[tuple[str, ...], re.Pattern[str]] = {}


def _acronym_pattern(acronyms: tuple[str, ...]) -> re.Pattern[str] | None:
    if not acronyms:
        return None
    if acronyms not in _ACR_RE_CACHE:
        ordered = sorted(acronyms, key=len, reverse=True)
        _ACR_RE_CACHE[acronyms] = re.compile(
            r"(?<![A-Za-z])(" + "|".join(re.escape(a) for a in ordered) + r")(?![A-Za-z])"
        )
    return _ACR_RE_CACHE[acronyms]


def normalize_tts_text(text: str, acronyms: tuple[str, ...] = (), spell_out: bool = False) -> str:
    """去除 Markdown/括号注释/换行，规范空白；可选把缩写拆成逐字母读法。"""
    out = (text or "").replace("\r", " ").replace("\n", " ").replace("\t", " ")
    out = _PAREN_RE.sub("", out)
    out = _MD_RE.sub("", out)
    out = _WS_RE.sub(" ", out).strip()
    if spell_out and acronyms:
        pattern = _acronym_pattern(acronyms)
        if pattern is not None:
            out = pattern.sub(lambda m: " ".join(m.group(1)), out)
    # 朗读不需要结尾的空白或孤立标点
    out = re.sub(r"^[\s，。、；：,.;:]+", "", out)
    out = re.sub(r"[\s，、；：,;:]+$", "", out)
    return out.strip()


def ensure_single_line(text: str) -> str:
    return text.replace("\n", " ").replace("\t", " ").strip()
