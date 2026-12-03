"""源码字幕解析与归一（v0.3.2 字幕优先通道，SPEC Stage 2）。

只做纯数据变换：字幕文件 -> 逐词时间轴 -> 段 -> 统计/门槛。
不碰网络、不调模型、不写文件，因此可以和 S2 共用同一批函数与单测。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

# yt-dlp 可能写出的字幕后缀（ttml/srv* 仅作识别用，解析走通用时间轴分支）
CAPTION_SUFFIXES = {".json3", ".vtt", ".srt", ".ttml", ".srv1", ".srv2", ".srv3"}
_SUFFIX_PREFERENCE = {".json3": 0, ".vtt": 1, ".srt": 2}
SENTENCE_END = ".?!。？！"
DEDUPE_BUCKET_SEC = 0.05
ROLLING_OVERLAP_TOLERANCE_SEC = 0.5
MIN_SENTENCE_SEGMENT_SEC = 1.0
MIN_WORDS_BEFORE_SENTENCE_SPLIT = 2
MAX_WORDS_PER_SEGMENT = 120

_TAG_RE = re.compile(r"</?(?:c|v|ruby|rt|lang|i|b|u)[^>]*>")
_MARKER_RE = re.compile(r"<(\d+):(\d{2}):(\d{2})[.,](\d{3})>")
_TIMING_RE = re.compile(
    r"^\s*(\d+):(\d{2}):(\d{2})[.,](\d{3})\s*-->\s*(\d+):(\d{2}):(\d{2})[.,](\d{3})"
)


@dataclass
class Word:
    start: float
    end: float
    text: str


# --------------------------------------------------------------------------
# 时间解析
# --------------------------------------------------------------------------
def _secs(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def _distribute(text: str, start: float, end: float) -> list[Word]:
    """把一段无逐词时间戳的文本按词数均分到 [start, end]。"""
    tokens = [tok for tok in re.split(r"\s+", (text or "").strip()) if tok]
    if not tokens:
        return []
    span = max(end - start, 1e-3)
    per = span / len(tokens)
    return [Word(start + i * per, start + (i + 1) * per, tok) for i, tok in enumerate(tokens)]


# --------------------------------------------------------------------------
# 各格式解析
# --------------------------------------------------------------------------
def _parse_json3(text: str) -> list[list[Word]]:
    """YouTube json3：event.tStartMs + segs[].tOffsetMs，天然带逐词时间。按 event 分组返回。"""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return []
    groups: list[list[Word]] = []
    for event in data.get("events") or []:
        segs = event.get("segs") or []
        if not segs:
            continue
        base = float(event.get("tStartMs") or 0) / 1000.0
        duration = float(event.get("dDurationMs") or 0) / 1000.0
        event_end = base + duration if duration > 0 else None
        offsets = [float(seg.get("tOffsetMs") or 0) / 1000.0 for seg in segs]
        group: list[Word] = []
        for index, seg in enumerate(segs):
            chunk = seg.get("utf8") or ""
            if not chunk.strip():
                continue
            start = base + offsets[index]
            if index + 1 < len(segs):
                stop = base + offsets[index + 1]
            elif event_end is not None and event_end > start:
                stop = event_end
            else:
                stop = start + 0.3
            group.extend(_distribute(chunk, start, max(stop, start + 1e-3)))
        if group:
            groups.append(group)
    return groups


def read_cues(text: str) -> list[tuple[float, float, str]]:
    """从 vtt/srt 文本提取 (start, end, 原始块文本)；自动跳过 WEBVTT 头、NOTE 与序号行。"""
    cues: list[tuple[float, float, str]] = []
    lines = (text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    index = 0
    while index < len(lines):
        match = _TIMING_RE.match(lines[index])
        if not match:
            index += 1
            continue
        start = _secs(*match.groups()[:4])
        end = _secs(*match.groups()[4:])
        index += 1
        block: list[str] = []
        while index < len(lines) and lines[index].strip():
            block.append(lines[index])
            index += 1
        cues.append((start, end, "\n".join(block)))
    return cues


def _parse_timed_text(text: str) -> list[list[Word]]:
    """vtt/srt：有内联 <HH:MM:SS.mmm> 词级标记就用它，否则在 cue 内按词数均分。按 cue 分组。"""
    groups: list[list[Word]] = []
    for cue_start, cue_end, block in read_cues(text):
        raw = _TAG_RE.sub("", block)
        markers = list(_MARKER_RE.finditer(raw))
        if not markers:
            group = _distribute(raw, cue_start, cue_end)
            if group:
                groups.append(group)
            continue
        # YouTube 自动字幕的 cue 常见 "整行 + 滚动行"；带时间戳的那部分才是真正的增量
        group = []
        for index, marker in enumerate(markers):
            chunk_start = min(max(_secs(*marker.groups()), cue_start), cue_end)
            if index + 1 < len(markers):
                next_marker = markers[index + 1]
                chunk_end = min(max(_secs(*next_marker.groups()), chunk_start), cue_end)
                chunk = raw[marker.end() : next_marker.start()]
            else:
                chunk_end = cue_end
                chunk = raw[marker.end() :]
            group.extend(_distribute(chunk, chunk_start, max(chunk_end, chunk_start + 1e-3)))
        if group:
            groups.append(group)
    return groups


def _norm(text: str) -> str:
    return re.sub(r"[^0-9a-z']+", "", (text or "").lower())


def _suffix_prefix_overlap(emitted: list[Word], incoming: list[Word]) -> int:
    """滚动字幕：新一组词开头重复了上一组末尾多少个词。

    必须带时间证据（重叠词真的指向同一段发声），否则会误删后面真实的重复词。
    """
    max_k = min(len(emitted), len(incoming))
    for k in range(max_k, 0, -1):
        tail = emitted[-k:]
        head = incoming[:k]
        if [_norm(w.text) for w in tail] != [_norm(w.text) for w in head]:
            continue
        if head[0].start <= tail[-1].end + ROLLING_OVERLAP_TOLERANCE_SEC:
            return k
    return 0


def dedupe_words(groups: list[list[Word]]) -> list[Word]:
    """去掉滚动字幕的重复：① 组间前缀重叠；② 同一绝对时间同一词（容差 50ms）。"""
    emitted: list[Word] = []
    seen: set[tuple[int, str]] = set()
    for group in groups:
        words = [word for word in group if word.text.strip()]
        if not words:
            continue
        overlap = _suffix_prefix_overlap(emitted, words)
        for word in words[overlap:]:
            key = (int(round(word.start / DEDUPE_BUCKET_SEC)), _norm(word.text))
            if key in seen:
                continue
            seen.add(key)
            emitted.append(word)
    return sorted(emitted, key=lambda w: (w.start, w.end))


def load_words(path: str | Path) -> list[Word]:
    """读取任意支持格式的字幕文件，返回去重后的逐词时间轴。"""
    file = Path(path)
    text = file.read_text(encoding="utf-8", errors="replace")
    if file.suffix.lower() == ".json3":
        return dedupe_words(_parse_json3(text))
    return dedupe_words(_parse_timed_text(text))


# --------------------------------------------------------------------------
# 词 -> 段
# --------------------------------------------------------------------------
def _make_segment(words: list[Word]) -> dict:
    return {
        "start": round(words[0].start, 3),
        "end": round(max(w.end for w in words), 3),
        "text": " ".join(w.text.strip() for w in words).strip(),
    }


def words_to_segments(
    words: list[Word],
    cfg,
    offset_sec: float = 0.0,
    media_duration: float | None = None,
) -> list[dict]:
    """逐词时间轴 -> 段（切点：句末标点 / 长停顿 / 单段上限）。

    `offset_sec` 用于 `--section` 片段：字幕是整集绝对时间，媒体从 offset 起算。
    """
    if not words:
        return []
    sg = cfg.segmenting
    limit = float(media_duration) if media_duration and media_duration > 0 else None
    shifted: list[Word] = []
    for word in words:
        start = word.start - offset_sec
        end = word.end - offset_sec
        if end <= 0:
            continue
        if limit is not None:
            if start >= limit:
                continue
            start = max(0.0, start)
            end = min(limit, end)
        shifted.append(Word(start, max(end, start + 1e-3), word.text))
    if not shifted:
        return []

    segments: list[dict] = []
    current: list[Word] = []
    for word in shifted:
        if current:
            gap = word.start - current[-1].end
            span = word.end - current[0].start
            ends_sentence = current[-1].text.strip()[-1:] in SENTENCE_END
            if (
                gap > sg.split_gap_sec
                or span >= sg.hard_max_turn_sec
                or len(current) >= MAX_WORDS_PER_SEGMENT
                or (
                    ends_sentence
                    and span >= MIN_SENTENCE_SEGMENT_SEC
                    and len(current) >= MIN_WORDS_BEFORE_SENTENCE_SPLIT
                )
            ):
                segments.append(_make_segment(current))
                current = []
        current.append(word)
    if current:
        segments.append(_make_segment(current))
    return [seg for seg in segments if seg["text"]]


def resplit_on_punctuation(segments: list[dict], max_sec: float) -> list[dict]:
    """LLM 补出标点后按字符比例把超长段再切开（时间线性插值，不改总跨度）。"""
    out: list[dict] = []
    for seg in segments:
        text = (seg.get("text") or "").strip()
        span = float(seg["end"]) - float(seg["start"])
        if not text or span <= max_sec:
            out.append(seg)
            continue
        parts = [p.strip() for p in re.findall(rf"[^{SENTENCE_END}]+[{SENTENCE_END}]*", text) if p.strip()]
        if len(parts) < 2:
            out.append(seg)
            continue
        total = sum(len(p) for p in parts) or 1
        cursor = float(seg["start"])
        for part in parts:
            stop = min(float(seg["end"]), cursor + span * len(part) / total)
            out.append({"start": round(cursor, 3), "end": round(stop, 3), "text": part})
            cursor = stop
    return out


# --------------------------------------------------------------------------
# 统计与门槛
# --------------------------------------------------------------------------
def caption_stats(segments: list[dict], media_duration: float) -> dict:
    duration = max(float(media_duration or 0.0), 1e-6)
    speech = sum(max(0.0, float(s["end"]) - float(s["start"])) for s in segments)
    joined = " ".join((s.get("text") or "").strip() for s in segments).strip()
    words = len(joined.split())
    letters = [c for c in joined if c.isalpha()]
    latin = [c for c in letters if c.isascii()]
    punctuation = sum(1 for c in joined if c in SENTENCE_END)
    return {
        "segments": len(segments),
        "words": words,
        "duration_sec": round(duration, 3),
        "coverage_ratio": round(min(1.0, speech / duration), 3),
        "wpm": round(words / duration * 60.0, 1),
        "punct_ratio": round(punctuation / max(1, words) * 100.0, 2),
        "latin_ratio": round(len(latin) / max(1, len(letters)), 3),
        "mean_seg_sec": round(speech / max(1, len(segments)), 2),
    }


def captions_usable(stats: dict, cfg) -> tuple[bool, list[str]]:
    """确定性门槛：只判"这批字幕是不是垃圾"，标点质量交给 LLM 修复。"""
    ac = cfg.asr
    reasons: list[str] = []
    if stats.get("coverage_ratio", 0.0) < ac.captions_min_coverage:
        reasons.append(
            f"覆盖率 {stats.get('coverage_ratio', 0.0)} < {ac.captions_min_coverage}"
        )
    if stats.get("wpm", 0.0) < ac.captions_min_words_per_min:
        reasons.append(f"词密度 {stats.get('wpm', 0.0)} wpm < {ac.captions_min_words_per_min}")
    if stats.get("latin_ratio", 0.0) < ac.captions_min_latin_ratio:
        reasons.append(
            f"拉丁字母占比 {stats.get('latin_ratio', 0.0)} < {ac.captions_min_latin_ratio}"
        )
    return (not reasons, reasons)


# --------------------------------------------------------------------------
# 定位与命名
# --------------------------------------------------------------------------
def caption_lang(path: str | Path) -> str:
    """`raw_media.en-US.vtt` -> `en-US`。"""
    name = Path(path).name
    for suffix in sorted(CAPTION_SUFFIXES, key=len, reverse=True):
        if name.lower().endswith(suffix):
            name = name[: -len(suffix)]
            break
    return name.rsplit(".", 1)[-1] if "." in name else ""


def _caption_sort_key(path: Path) -> tuple:
    lang = caption_lang(path).lower()
    return (
        _SUFFIX_PREFERENCE.get(path.suffix.lower(), 9),
        0 if lang.startswith("en") else 1,
        len(lang),
        path.name,
    )


def find_caption_file(work_dir: str | Path) -> Path | None:
    """在 `work/captions/` 或 `work/` 里找首选字幕（json3 > vtt > srt，英文优先）。"""
    work = Path(work_dir)
    pools = [work / "captions", work] if work.name != "captions" else [work]
    for pool in pools:
        if not pool.is_dir():
            continue
        found = [
            path
            for path in pool.iterdir()
            if path.is_file() and path.suffix.lower() in CAPTION_SUFFIXES
        ]
        if found:
            return min(found, key=_caption_sort_key)
    return None
