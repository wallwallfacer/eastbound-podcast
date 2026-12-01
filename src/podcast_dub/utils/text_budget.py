"""字数额度计算与从句裁剪（SPEC §4.5，纯函数）。"""

from __future__ import annotations

import re

ZH_PUNCT = set("，。、；：？！“”‘’（）《》…—·「」『』,.;:?!\"'()[]{}<>-—～~%")
_ZH_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_EN_WORD_RE = re.compile(r"[A-Za-z]+(?:[-'][A-Za-z]+)*")
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[、，；：])")


def _strip_punct(text: str) -> str:
    return "".join(ch for ch in text if ch not in ZH_PUNCT)


def count_zh_budget(text: str, chars_per_han: float = 1.0, chars_per_en_word: float = 1.5) -> float:
    """汉字数 * chars_per_han + 英文单词数 * chars_per_en_word，标点与空白不计。"""
    cleaned = _strip_punct(text or "")
    han = len(_ZH_CHAR_RE.findall(cleaned))
    words = len(_EN_WORD_RE.findall(cleaned))
    return han * chars_per_han + words * chars_per_en_word


def char_budget(max_zh_chars: int, chars_per_han: float = 1.0) -> int:
    """把预算折算成“一个汉字 = 1”的整数上限，用于硬切兜底。"""
    return max(1, int(max_zh_chars / max(chars_per_han, 1e-6)))


def trim_to_budget(
    text: str,
    limit: float,
    chars_per_han: float = 1.0,
    chars_per_en_word: float = 1.5,
) -> str:
    """按从句从尾部裁剪至预算内；单句仍超限时按字符硬切并补句号。"""
    text = (text or "").strip()
    if count_zh_budget(text, chars_per_han, chars_per_en_word) <= limit:
        return text

    clauses = [c for c in _CLAUSE_SPLIT_RE.split(text) if c.strip()]
    kept: list[str] = []
    for clause in clauses:
        candidate = "".join(kept) + clause
        if count_zh_budget(candidate, chars_per_han, chars_per_en_word) > limit:
            break
        kept.append(clause)
    if kept:
        out = "".join(kept).rstrip("、，；： ")
        return out + "。"

    # 单句也超限 -> 按字符硬切
    hard = char_budget(limit, chars_per_han)
    out = text[:hard].rstrip("、，；： ")
    return out + "。"
