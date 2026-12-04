"""中英混读 TTS 文本正则化（SPEC Stage 4 4.6）。

v0.4.0 新增「朗读口语化」：阿拉伯数字/年份/百分比/货币/小数/范围一律转成
中文读法，清掉汉字与英文之间的多余空格，把省略号与破折号规范成中文停顿。
这些都是纯正则 + 纯函数，可以完整单测，不需要额外的 NLP 依赖。
"""

from __future__ import annotations

import re

_PAREN_RE = re.compile(r"[（(【\[][^）)】\]]*[）)】\]]")
_MD_RE = re.compile(r"[*_#`>~]+")
_WS_RE = re.compile(r"[ \t\u3000]+")
_ACR_RE_CACHE: dict[tuple[str, ...], re.Pattern[str]] = {}

_CN_DIGITS = "零一二三四五六七八九"
_CN_SECTION_UNITS = ("千", "百", "十", "")

# 金额：$100 / $3.5M / $10B
_MONEY_RE = re.compile(r"\$\s?(\d+(?:\.\d+)?)\s?([BMK])?")
# 百分比：50% / 3.5 %
_PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s?%")
# 年份：2026年（逐位读）
_YEAR_RE = re.compile(r"(?<!\d)((?:1[89]|20)\d{2})\s?年")
# 范围：10-20 / 3~5
_RANGE_RE = re.compile(r"(?<![\d.])(\d+)\s?[-–~]\s?(\d+)(?![\d.])")
# 小数：3.5
_DECIMAL_RE = re.compile(r"(?<![\d.])(\d+)\.(\d+)(?![\d.])")
# 整数 + 量词：23岁 / 5个 / 100万
_INT_MEASURE_RE = re.compile(r"(?<![\d.])(\d+)\s?(?=[岁个只位条天次年月日周万亿千百块元秒分点度号层人])")

# 汉字与全角标点（含中文逗号、句号）
_CJK = r"\u4e00-\u9fff\u3000-\u303f\uff00-\uffef"
_CJK_LATIN_SPACE_RE = re.compile(rf"(?<=[{_CJK}])[ \t]+(?=[A-Za-z0-9])")
_LATIN_CJK_SPACE_RE = re.compile(rf"(?<=[A-Za-z0-9])[ \t]+(?=[{_CJK}])")
_CJK_CJK_SPACE_RE = re.compile(rf"(?<=[{_CJK}])[ \t]+(?=[{_CJK}])")

_ELLIPSIS_RE = re.compile(r"(?:…+|\.{3,})")
_DASH_RE = re.compile(r"[—–]+|-{2,}")


def _acronym_pattern(acronyms: tuple[str, ...]) -> re.Pattern[str] | None:
    if not acronyms:
        return None
    if acronyms not in _ACR_RE_CACHE:
        ordered = sorted(acronyms, key=len, reverse=True)
        _ACR_RE_CACHE[acronyms] = re.compile(
            r"(?<![A-Za-z])(" + "|".join(re.escape(a) for a in ordered) + r")(?![A-Za-z])"
        )
    return _ACR_RE_CACHE[acronyms]


# --------------------------------------------------------------------------
# 数字 -> 中文读法
# --------------------------------------------------------------------------
def _section_cn(n: int) -> str:
    """0..9999 -> 中文（不含「万/亿」级单位）。"""
    out = ""
    pending_zero = False
    for i, unit in enumerate(_CN_SECTION_UNITS):
        digit = n // (10 ** (3 - i)) % 10
        if digit == 0:
            pending_zero = bool(out)
            continue
        if pending_zero:
            out += "零"
            pending_zero = False
        out += _CN_DIGITS[digit] + unit
    return out


def int_to_cn(n: int) -> str:
    """整数读法：12000 -> 一万二千，12 -> 十二。"""
    if n == 0:
        return "零"
    groups: list[int] = []
    while n > 0:
        groups.append(n % 10000)
        n //= 10000
    names = ("", "万", "亿", "万亿")
    parts: list[str] = []
    for idx in range(len(groups) - 1, -1, -1):
        group = groups[idx]
        if group == 0:
            continue
        if parts and group < 1000:
            parts.append("零")
        parts.append(_section_cn(group) + names[idx])
    out = "".join(parts)
    if out.startswith("一十"):
        out = out[1:]
    return out


def number_to_cn(raw: str) -> str:
    """数字字符串读法：整数走 int_to_cn，小数逐位读（3.5 -> 三点五）。"""
    if "." in raw:
        whole, frac = raw.split(".", 1)
        head = int_to_cn(int(whole)) if whole else "零"
        return head + "点" + "".join(_CN_DIGITS[int(c)] for c in frac if c.isdigit())
    return int_to_cn(int(raw))


def _money_sub(match: re.Match[str]) -> str:
    value, unit = match.group(1), (match.group(2) or "").upper()
    amount = float(value)
    if unit == "B":
        return int_to_cn(int(round(amount * 10))) + "亿美元"
    if unit == "M":
        return int_to_cn(int(round(amount * 100))) + "万美元"
    if unit == "K":
        return int_to_cn(int(round(amount * 1000))) + "美元"
    return number_to_cn(value) + "美元"


def normalize_spoken_numbers(text: str) -> str:
    """把阿拉伯数字/符号转成中文朗读形式（顺序敏感：金额 -> 百分比 -> 年份 -> 范围 -> 小数 -> 量词）。"""
    if not text:
        return text
    out = _MONEY_RE.sub(_money_sub, text)
    out = _PERCENT_RE.sub(lambda m: "百分之" + number_to_cn(m.group(1)), out)
    out = _YEAR_RE.sub(
        lambda m: "".join(_CN_DIGITS[int(c)] for c in m.group(1)) + "年", out
    )
    out = _RANGE_RE.sub(
        lambda m: f"{int_to_cn(int(m.group(1)))}到{int_to_cn(int(m.group(2)))}", out
    )
    out = _DECIMAL_RE.sub(lambda m: number_to_cn(f"{m.group(1)}.{m.group(2)}"), out)
    out = _INT_MEASURE_RE.sub(lambda m: int_to_cn(int(m.group(1))), out)
    return out


def tidy_mixed_spacing(text: str) -> str:
    """去掉汉字与英文/数字之间的多余空格，但保留英文词间空格（`Scaling Law`）。"""
    out = _CJK_LATIN_SPACE_RE.sub("", text)
    out = _LATIN_CJK_SPACE_RE.sub("", out)
    return _CJK_CJK_SPACE_RE.sub("", out)


def normalize_punctuation(text: str) -> str:
    """省略号/破折号统一成中文停顿；句尾停顿用句号收尾。"""
    out = _ELLIPSIS_RE.sub("，", text)
    out = _DASH_RE.sub("，", out)
    out = re.sub(r"[，,]{2,}", "，", out)
    out = re.sub(r"：\s*，", "，", out)
    out = re.sub(r"[，,]\s*$", "。", out.strip())
    return out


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
    out = normalize_spoken_numbers(out)
    out = tidy_mixed_spacing(out)
    out = normalize_punctuation(out)
    # 朗读不需要结尾的空白或孤立标点
    out = re.sub(r"^[\s，。、；：,.;:]+", "", out)
    out = re.sub(r"[\s，、；：,;:]+$", "", out)
    return out.strip()


def ensure_single_line(text: str) -> str:
    return text.replace("\n", " ").replace("\t", " ").strip()
