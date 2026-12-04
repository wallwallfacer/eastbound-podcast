"""Stage 4：两阶段语义翻译、字数预算闭环与中英混读正则化（SPEC Stage 4）。"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass

from ..config import Settings
from ..engines.llm_client import LLMClient, LLMError
from ..models import Chapter, DiarizedTranscript, RawSegment, TranslatedDocument, TranslatedTurn
from ..utils.io import atomic_write_json
from ..utils.progress import ProgressWriter
from ..utils.text_budget import count_zh_budget, trim_to_budget
from ..utils.text_norm import normalize_tts_text
from .base import Stage, StageContext

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# 意群合并与预算
# --------------------------------------------------------------------------
@dataclass
class MergedTurn:
    index: int
    speaker: str
    start: float
    end: float
    text: str
    segment_ids: list[int]


def merge_segments(segments: list[RawSegment], cfg: Settings) -> list[MergedTurn]:
    sg = cfg.segmenting
    merged: list[list[RawSegment]] = []
    current: list[RawSegment] = []
    for seg in segments:
        if current:
            gap = seg.start - current[-1].end
            combined = seg.end - current[0].start
            ends_sentence = current[-1].text.rstrip().endswith((".", "?", "!"))
            if (
                seg.speaker != current[-1].speaker
                or gap > sg.split_gap_sec
                or combined > sg.hard_max_turn_sec
                or (combined > sg.max_turn_sec and ends_sentence)
            ):
                merged.append(current)
                current = []
        current.append(seg)
    if current:
        merged.append(current)
    return [
        MergedTurn(
            index=i,
            speaker=group[0].speaker,
            start=group[0].start,
            end=group[-1].end,
            text=" ".join(s.text.strip() for s in group).strip(),
            segment_ids=[s.id for s in group],
        )
        for i, group in enumerate(merged)
    ]


def max_zh_chars_for(duration: float, cfg: Settings) -> int:
    """字数预算（v0.4.0）：`zh_chars_per_sec` 给上限、`min_zh_chars` 保下限。

    v0.3.x 的硬红线 4.4 字/秒 + 下限 4 字会把 1-2s 的短句压成「电报体」
    （例如 `人类时代终结。`），中文听众听到的就是抖、不自然。
    """
    return max(cfg.llm.min_zh_chars, int(duration * cfg.llm.zh_chars_per_sec))


def sample_turns(turns: list[MergedTurn], cfg: Settings) -> list[MergedTurn]:
    """前 3 条 + 等距抽样，总量受 pass1_sample_max_turns / pass1_sample_max_chars 约束。"""
    if not turns:
        return []
    limit = cfg.llm.pass1_sample_max_turns
    head = turns[:3]
    rest = turns[3:]
    picks: list[MergedTurn] = list(head)
    if rest and len(picks) < limit:
        remaining = limit - len(picks)
        step = max(1, len(rest) // remaining)
        picks.extend(rest[::step][:remaining])
    # 字符预算裁剪：超限时优先丢弃最长样本（保留首尾）
    while len(" ".join(t.text for t in picks)) > cfg.llm.pass1_sample_max_chars and len(picks) > 3:
        longest = max(range(1, len(picks)), key=lambda i: len(picks[i].text))
        picks.pop(longest)
    return sorted(picks, key=lambda t: t.index)


# --------------------------------------------------------------------------
# 翻译闭环
# --------------------------------------------------------------------------
def translate_turn_with_budget(
    llm: LLMClient,
    system: str,
    turn: MergedTurn,
    max_zh_chars: int,
    glossary_block: str,
    readonly_context: list[str],
    cfg: Settings,
) -> tuple[str, list[str]]:
    """字数额度闭环（v0.4.0 双模式）。

    - `budget_mode=soft`（默认）：预算只是参考——口语冗余在 `budget_soft_factor`
      倍以内直接放行，只有超过 `budget_hard_factor` 倍才在重试后裁剪；
    - `budget_mode=strict`：v0.3.x 的旧行为（超一字就重写，再超就裁到预算）。
    """
    flags: list[str] = []
    han, en = cfg.llm.chars_per_zh_han, cfg.llm.chars_per_zh_en_word
    soft_limit = max_zh_chars * max(1.0, cfg.llm.budget_soft_factor)
    hard_limit = max_zh_chars * max(1.0, cfg.llm.budget_hard_factor)
    soft = cfg.llm.budget_mode == "soft"
    # soft 模式下 soft_limit 就是「放行线」，hard_limit 是「必须裁剪线」
    pass_limit = soft_limit if soft else max_zh_chars

    payload = {
        "glossary": glossary_block,
        "readonly_context": readonly_context,
        "turns_to_translate": [
            {
                "turn_id": turn.index,
                "speaker": turn.speaker,
                "text_en": turn.text,
                "max_zh_chars": max_zh_chars,
            }
        ],
    }
    user = json.dumps(payload, ensure_ascii=False)
    text = _translate_once(llm, system, user, turn.index)
    if text is None:
        flags.append("llm_missing")
        return _placeholder(turn.text), flags

    if count_zh_budget(text, han, en) <= pass_limit:
        return text, flags

    for _ in range(max(0, cfg.llm.budget_retry)):
        current = count_zh_budget(text, han, en)
        # 反馈里的口标仍然是软上限（软模式），不让模型为了凑字数写成电报体
        target = int(round(pass_limit))
        deficit = int(round(current - target))
        retry_user = json.dumps(
            {
                "glossary": glossary_block,
                "readonly_context": readonly_context,
                "turns_to_translate": [
                    {
                        "turn_id": turn.index,
                        "speaker": turn.speaker,
                        "text_en": turn.text,
                        "max_zh_chars": target if soft else max_zh_chars,
                    }
                ],
                "budget_feedback": (
                    f"上一版译文 {int(round(current))} 字，超过参考上限 {target} 字，"
                    f"请删减约 {max(deficit, 1)} 字后重译（优先删含信息量低的语气词，不要改成电报体）。"
                ),
            },
            ensure_ascii=False,
        )
        retry = _translate_once(llm, system, retry_user, turn.index)
        if retry is not None:
            text = retry
            flags.append("budget_retried")
        if count_zh_budget(text, han, en) <= pass_limit:
            return text, flags

    if soft and count_zh_budget(text, han, en) <= hard_limit:
        # 只比软上限略长：宁可自然也不要电报体
        return text, flags

    limit = hard_limit if soft else max_zh_chars
    trimmed = trim_to_budget(text, limit, han, en)
    if "budget_retried" not in flags:
        flags.append("budget_retried")
    flags.append("trimmed")
    return trimmed, flags


def _translate_once(llm: LLMClient, system: str, user: str, turn_id: int) -> str | None:
    try:
        data = llm.chat_json(system, user)
    except LLMError as exc:
        log.warning("翻译失败：%s", str(exc)[:200])
        return None
    items = data.get("translations")
    if isinstance(items, list):
        for item in items:
            if int(item.get("turn_id", -1)) == turn_id:
                text = (item.get("text_zh") or "").strip()
                return text or None
    if isinstance(data.get("text_zh"), str):
        return data["text_zh"].strip() or None
    return None


def _placeholder(text_en: str) -> str:
    base = (text_en or "").strip()
    return (base[:40] or "这里先略过") + "。"


def sanitize_chapters(raw: list, duration: float) -> list[Chapter]:
    out: list[Chapter] = []
    for item in raw or []:
        try:
            ch = Chapter(
                start_sec=float(item.get("start_sec") or 0.0),
                end_sec=float(item.get("end_sec") or 0.0),
                title=str(item.get("title") or "").strip(),
            )
        except Exception:  # noqa: BLE001
            continue
        if not ch.title:
            continue
        if out and ch.start_sec <= out[-1].start_sec:
            continue
        out.append(ch)
    for i, ch in enumerate(out):
        next_start = out[i + 1].start_sec if i + 1 < len(out) else None
        if ch.end_sec <= ch.start_sec:
            ch.end_sec = next_start if next_start is not None else max(ch.start_sec + 1.0, duration)
        if next_start is not None and ch.end_sec > next_start:
            ch.end_sec = next_start
    return out


class TranslateStage(Stage):
    name = "s4_translate"

    def is_complete(self, ctx: StageContext) -> bool:
        path = ctx.work / "translated_zh.json"
        if not path.exists():
            return False
        try:
            doc = TranslatedDocument.model_validate(
                json.loads(path.read_text(encoding="utf-8"))
            )
        except Exception:  # noqa: BLE001
            return False
        return bool(doc.turns)

    def run(self, ctx: StageContext) -> dict:
        started = time.time()
        cfg = ctx.cfg
        transcript = DiarizedTranscript.model_validate(
            json.loads((ctx.work / "diarized_en.json").read_text(encoding="utf-8"))
        )
        merged = merge_segments(transcript.segments, cfg)
        log.info("意群合并：%d 段 -> %d turn", len(transcript.segments), len(merged))
        llm = LLMClient(cfg)

        # ---- Pass 1：全局建档 ----
        profile = self._pass1(ctx, llm, merged, transcript)
        speaker_roles: dict[str, str] = profile.get("speaker_roles") or {}
        for speaker in transcript.speakers:
            speaker_roles.setdefault(speaker, speaker)

        # ---- Pass 2：批翻译 ----
        system = ctx.cfg.prompt_text("pass2_translate.md")
        glossary_block = ctx.glossary.prompt_block()
        if profile.get("episode_glossary"):
            extra = "; ".join(f"{k} -> {v}" for k, v in profile["episode_glossary"].items())
            glossary_block = f"{glossary_block}\nepisode_glossary: {extra}"

        progress = ProgressWriter(ctx.progress_path, "s4", total=len(merged), interval=cfg.pipeline.heartbeat_sec)
        turns: list[TranslatedTurn] = []
        retries = 0
        batch_size = max(1, cfg.llm.batch_turns)
        for batch_start in range(0, len(merged), batch_size):
            batch = merged[batch_start : batch_start + batch_size]
            done = self._translate_batch(ctx, llm, system, glossary_block, merged, batch)
            retries += done["retries"]
            for turn, text, flags in zip(batch, done["texts"], done["flags"]):
                max_chars = max_zh_chars_for(turn.end - turn.start, cfg)
                final_text, final_flags = translate_turn_with_budget(
                    llm,
                    system,
                    turn,
                    max_chars,
                    glossary_block,
                    done["context"],
                    cfg,
                ) if text is None else (text, flags)
                turns.append(
                    TranslatedTurn(
                        turn_id=turn.index,
                        speaker=turn.speaker,
                        start=round(turn.start, 3),
                        end=round(turn.end, 3),
                        target_duration=round(turn.end - turn.start, 3),
                        max_zh_chars=max_chars,
                        text_en=turn.text,
                        text_zh=final_text,
                        tts_text=normalize_tts_text(
                            final_text,
                            tuple(ctx.glossary.spell_out_acronyms),
                            spell_out=cfg.tts.spell_out_acronyms,
                        ),
                        qc_flags=final_flags,
                    )
                )
            progress.tick(len(batch))

        doc = TranslatedDocument(
            title_zh=profile.get("title_zh") or ctx.meta.title_en,
            summary_zh=profile.get("summary_zh") or "",
            shownotes_md=profile.get("shownotes_md") or "",
            speaker_roles=speaker_roles,
            episode_glossary=profile.get("episode_glossary") or {},
            chapters_zh=sanitize_chapters(profile.get("chapters_zh"), ctx.meta.duration_sec),
            turns=turns,
        )
        atomic_write_json(ctx.work / "translated_zh.json", doc)
        words = sum(len(t.text_zh) for t in turns)
        log.info("Stage4 完成：%d turn / %d 字", len(turns), words)
        return {
            "elapsed_sec": round(time.time() - started, 2),
            "turns": len(turns),
            "words": words,
            "retries": retries,
        }

    # -- Pass 1 --------------------------------------------------------
    def _pass1(
        self,
        ctx: StageContext,
        llm: LLMClient,
        merged: list[MergedTurn],
        transcript: DiarizedTranscript,
    ) -> dict:
        system = ctx.cfg.prompt_text("pass1_profile.md")
        samples = sample_turns(merged, ctx.cfg)
        payload = {
            "metadata": {
                "title_en": ctx.meta.title_en,
                "channel_name": ctx.meta.channel_name,
                "duration_sec": ctx.meta.duration_sec,
                "description_en": (ctx.meta.description_en or "")[:4000],
            },
            "original_chapters": [c.model_dump() for c in ctx.meta.original_chapters],
            "sampled_turns": [
                {
                    "turn_id": t.index,
                    "start": round(t.start, 1),
                    "speaker": t.speaker,
                    "text_en": t.text,
                }
                for t in samples
            ],
            "glossary": ctx.glossary.prompt_block(),
            "speakers": transcript.speakers,
        }
        try:
            data = llm.chat_json(system, json.dumps(payload, ensure_ascii=False))
            log.info("Pass1 建档完成：%s", (data.get("title_zh") or "")[:40])
            return data
        except Exception as exc:  # noqa: BLE001
            log.warning("Pass1 失败，使用兜底元数据：%s", str(exc)[:200])
            return {
                "title_zh": ctx.meta.title_en,
                "summary_zh": (ctx.meta.description_en or "")[:200],
                "shownotes_md": "",
                "speaker_roles": {s: s for s in transcript.speakers},
                "episode_glossary": {},
                "chapters_zh": [],
            }

    # -- Pass 2 --------------------------------------------------------
    def _translate_batch(
        self,
        ctx: StageContext,
        llm: LLMClient,
        system: str,
        glossary_block: str,
        merged: list[MergedTurn],
        batch: list[MergedTurn],
    ) -> dict:
        cfg = ctx.cfg
        first_index = batch[0].index
        context_turns = merged[max(0, first_index - cfg.llm.context_turns) : first_index]
        context = [t.text for t in context_turns]
        payload = {
            "glossary": glossary_block,
            "readonly_context": context,
            "turns_to_translate": [
                {
                    "turn_id": t.index,
                    "speaker": t.speaker,
                    "text_en": t.text,
                    "max_zh_chars": max_zh_chars_for(t.end - t.start, cfg),
                }
                for t in batch
            ],
        }
        texts: list[str | None] = [None] * len(batch)
        flags: list[list[str]] = [[] for _ in batch]
        retries = 0
        for attempt in range(max(1, cfg.llm.max_retries)):
            try:
                data = llm.chat_json(system, json.dumps(payload, ensure_ascii=False))
            except LLMError as exc:
                retries += 1
                log.warning("批翻译失败（第 %d 次）：%s", attempt + 1, str(exc)[:200])
                continue
            items = data.get("translations") or []
            index_of = {t.index: i for i, t in enumerate(batch)}
            for item in items:
                try:
                    idx = index_of.get(int(item.get("turn_id")))
                except (TypeError, ValueError):
                    continue
                if idx is None:
                    continue
                text = (item.get("text_zh") or "").strip()
                if text:
                    texts[idx] = text
            if all(t is not None for t in texts):
                break
            retries += 1
        # 兜底由调用方按 turn 级闭环处理（texts 中为 None 的走单条流程）
        return {"texts": texts, "flags": flags, "context": context, "retries": retries}
