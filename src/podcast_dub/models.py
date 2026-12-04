"""全链路 Pydantic v2 数据契约（SPEC §4.4）。"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

SourceType = Literal["url", "podcast_rss", "local"]
QCFlag = Literal["budget_retried", "trimmed", "llm_missing"]


class Chapter(BaseModel):
    start_sec: float
    end_sec: float
    title: str


class EpisodeMeta(BaseModel):
    episode_id: str
    source_uri: str
    source_type: SourceType
    feed_url: str | None = None
    rss_item_guid: str | None = None
    title_en: str
    channel_name: str = ""
    upload_date: str | None = None
    duration_sec: float = 0.0
    description_en: str = ""
    original_chapters: list[Chapter] = Field(default_factory=list)
    has_video: bool = False
    raw_media_path: str = ""
    cover_path: str | None = None
    # v0.3.2：源码字幕（json3/vtt/srt）。旧 meta.json 缺这两列时按无字幕处理
    captions_path: str | None = None
    captions_kind: Literal["manual", "auto"] | None = None


class RawSegment(BaseModel):
    id: int
    start: float
    end: float
    speaker: str
    text: str


class DiarizedTranscript(BaseModel):
    language: str = "en"
    speakers: list[str] = Field(default_factory=list)
    diarize_device: Literal["mps", "cpu"] = "cpu"
    segments: list[RawSegment] = Field(default_factory=list)


class SpeakerRef(BaseModel):
    speaker_id: str
    display_name: str = ""
    ref_audio_path: str
    ref_text: str
    duration_sec: float
    quality_score: float = 0.0
    ref_segment_ids: list[int] = Field(default_factory=list)
    qc_flags: list[str] = Field(default_factory=list)
    # v0.4.0 声学画像（旧 speaker_refs.json 缺失时为 None/unknown，不影响解析）
    f0_median_hz: float | None = None
    gender_guess: Literal["male", "female", "unknown"] = "unknown"


class SpeakerRefs(BaseModel):
    refs: dict[str, SpeakerRef] = Field(default_factory=dict)


class VoiceCasting(BaseModel):
    """一个说话人分到的「配音演员」（v0.4.0 自动配音决策的产物）。

    同时记录两套引擎所需信息，`work/voice_cast.json` 可反复审阅与续跑复用：
    Qwen3 CustomVoice 用 `voice` + `instruct`；VoxCPM2 VoiceDesign 用
    `voxcpm2_slot` + `voxcpm2_description`（槽位名同时充当锚点音文件名）。
    """

    speaker_id: str
    gender: Literal["male", "female", "unknown"] = "unknown"
    voice: str | None = None
    instruct: str | None = None
    voxcpm2_slot: str | None = None
    voxcpm2_description: str | None = None
    source: Literal["manual", "auto"] = "auto"


class VoiceCast(BaseModel):
    engine: str = ""
    voice_mode: str = ""
    cast: dict[str, VoiceCasting] = Field(default_factory=dict)


class TranslatedTurn(BaseModel):
    turn_id: int
    speaker: str
    start: float
    end: float
    target_duration: float
    max_zh_chars: int
    text_en: str
    text_zh: str = ""
    tts_text: str = ""
    qc_flags: list[QCFlag] = Field(default_factory=list)


class TranslatedDocument(BaseModel):
    title_zh: str = ""
    summary_zh: str = ""
    shownotes_md: str = ""
    speaker_roles: dict[str, str] = Field(default_factory=dict)
    episode_glossary: dict[str, str] = Field(default_factory=dict)
    chapters_zh: list[Chapter] = Field(default_factory=list)
    turns: list[TranslatedTurn] = Field(default_factory=list)


class TTSChunkResult(BaseModel):
    turn_id: int
    speaker: str
    wav_path: str
    actual_duration: float
    target_duration: float
    sample_rate: int
    rtf: float | None = None
    peak_memory_mb: float | None = None
    token_count: int | None = None
    attempts: int = 1
    # "compressed" 是 v0.2.x 遗留值（v0.3.0 起不再产生），保留以兼容旧 workspace 的续跑
    qc_status: Literal["pass", "regen", "compressed", "failed"] = "pass"
    qc_flags: list[str] = Field(default_factory=list)
    # 音质客观指标（v0.3.3 起，抽样计算；旧清单缺失时为 None）
    speaker_similarity: float | None = None
    f0_median: float | None = None


class TTSManifest(BaseModel):
    items: list[TTSChunkResult] = Field(default_factory=list)


class AlignmentItem(BaseModel):
    """单个 turn 在中文独立时间轴上的位置（无变速、无补静音）。"""

    turn_id: int
    place_start: float
    place_end: float


class AlignmentPlan(BaseModel):
    items: list[AlignmentItem] = Field(default_factory=list)
    total_duration: float = 0.0
    english_span_sec: float = 0.0
    length_ratio: float = 1.0


class ProgressSnapshot(BaseModel):
    stage: str = "none"
    done: int = 0
    total: int = 0
    pct: float = 0.0
    eta_sec: float | None = None
    updated_at: str = ""


class SourceCandidate(BaseModel):
    source_type: SourceType
    source_uri: str
    feed_url: str | None = None
    rss_item_guid: str | None = None
    title_en: str | None = None
    channel_name: str | None = None
    upload_date: str | None = None
    duration_sec: float | None = None
    description_en: str = ""
    cover_url: str | None = None
