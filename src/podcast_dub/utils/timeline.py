"""中文独立时间轴的派生工具（SPEC §5 Stage 6）。

纯计算：把「原英文时间轴上的章节 / 句子时间」映射到「新的中文时间轴」。
不读文件、不调用 ffmpeg，便于单测。
"""

from __future__ import annotations

import re

from ..models import AlignmentPlan, Chapter, TranslatedTurn

# LLM 自造时间戳：形如 "00:12:34" / "2:05"，可能带列表前缀
_TS_LINE = re.compile(r"^\s*(?:[-*+]\s*)?\d{1,2}:\d{2}(?::\d{2})?\b")
_TS_HEADING = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:\*\*)?\s*(?:章节?时间戳|章节?时间轴|章节目录|时间戳|timestamps?|chapters?)\s*(?:\*\*)?\s*[:：]?\s*$",
    re.IGNORECASE,
)
_ANY_HEADING = re.compile(r"^\s*(?:#{1,6}\s|\*\*)")


def remap_chapters(
    chapters: list[Chapter],
    turns: list[TranslatedTurn],
    plan: AlignmentPlan,
    total_duration: float,
) -> list[Chapter]:
    """把英文轴的章节边界搬到中文轴。

    章节起点 = 覆盖该英文时刻的那一句在新时间轴上的起点；若章节起点落在
    第一句之前，则取 0.0。章节终点 = 下一章起点，末章终点 = ``total_duration``。
    结果严格单调、落在 [0, total] 内；没有可用 turn/plan 时返回空列表。
    """
    if not chapters or not plan.items or total_duration <= 0:
        return []

    by_id = {item.turn_id: item for item in plan.items}
    ordered = [t for t in sorted(turns, key=lambda t: t.start) if t.turn_id in by_id]
    if not ordered:
        return []

    starts = [by_id[t.turn_id].place_start for t in ordered]
    anchors: list[float] = []
    prev = 0.0
    for chapter in sorted(chapters, key=lambda c: c.start_sec):
        anchor = prev
        for turn in ordered:
            if turn.end > chapter.start_sec:
                anchor = max(by_id[turn.turn_id].place_start, prev)
                break
        # 句子粒度可能让相邻章节落到同一点：顺延到下一个更晚的句子起点，
        # 避免多个章节撞在同一个时间戳上（章节折叠）。
        if anchor <= prev and anchors:
            later = [s for s in starts if s > prev]
            anchor = later[0] if later else prev
        anchors.append(anchor)
        prev = anchor
    anchors[0] = 0.0

    out: list[Chapter] = []
    for idx, chapter in enumerate(sorted(chapters, key=lambda c: c.start_sec)):
        start = anchors[idx]
        if out and start <= out[-1].start_sec:
            start = out[-1].start_sec
        end = anchors[idx + 1] if idx + 1 < len(anchors) else total_duration
        end = min(max(end, start + 0.001), total_duration)
        out.append(
            Chapter(
                start_sec=round(start, 3),
                end_sec=round(end, 3),
                title=chapter.title,
            )
        )
    return out


def remap_turn_starts(plan: AlignmentPlan) -> dict[int, float]:
    """``turn_id -> place_start``，供 transcript 打时间戳。"""
    return {item.turn_id: item.place_start for item in plan.items}


def strip_llm_timestamps(text: str) -> str:
    """删掉 LLM 在 shownotes 里自造的时间戳（它看到的时长经常是错的）。"""
    if not text:
        return ""
    kept: list[str] = []
    skipping_section = False
    for line in text.splitlines():
        if _TS_HEADING.match(line):
            skipping_section = True
            continue
        if skipping_section:
            if _ANY_HEADING.match(line) and not _TS_HEADING.match(line):
                skipping_section = False
            else:
                continue
        if _TS_LINE.match(line):
            continue
        kept.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()
