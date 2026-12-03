"""配置加载（SPEC §4.1）：YAML + 环境变量，未知键直接报错。"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PipelineCfg(Strict):
    heartbeat_sec: int = 30


class ToolsCfg(Strict):
    ffmpeg_path: str = "auto"


class IngestCfg(Strict):
    ytdlp_format: str
    http_timeout_sec: int = 60
    # null = 不传 --user-agent，由 yt-dlp 按平台选择（覆盖 UA 反而容易被判异常）
    user_agent: str | None = None
    section: str | None = None
    # 反爬凭证：默认全关，只有显式配置/CLI 旗标才读取
    cookies_from_browser: str | None = None
    cookies_file: str | None = None
    download_timeout_sec: int = 1800
    download_retries: int = 3
    socket_timeout_sec: int = 30
    use_system_proxy: bool = True
    min_media_bytes: int = 1048576
    section_duration_ratio_min: float = 0.9
    # v0.3.2 源码字幕：下载音频时顺带拉字幕（json3 保留逐词时间戳）
    fetch_subtitles: bool = True
    subtitle_langs: str = "en.*"
    subtitle_format: str = "json3/vtt/srt/best"


class AsrCfg(Strict):
    whisper_model: str = "mlx-community/whisper-large-v3-turbo"
    language: str = "en"
    vad_min_silence_ms: int = 300
    initial_prompt_mode: Literal["off", "glossary"] = "glossary"
    initial_prompt_max_tokens: int = 200
    drop_no_speech_prob: float = 0.6
    drop_avg_logprob: float = -1.0
    # --- v0.3.2 字幕优先通道（有可用字幕则跳过 Whisper）---
    source: Literal["auto", "captions", "whisper"] = "auto"
    captions_min_coverage: float = 0.45
    captions_min_words_per_min: float = 60.0
    captions_min_latin_ratio: float = 0.55
    captions_repair: bool = True
    captions_repair_batch: int = 40


class DiarizationCfg(Strict):
    enabled: bool = True
    engine: Literal["auto", "pyannote", "embedding"] = "auto"
    model_id: str = "pyannote/speaker-diarization-3.1"
    device: Literal["auto", "mps", "cpu"] = "auto"
    num_speakers: int = 2
    chunk_sec: int = 600
    chunk_overlap_sec: int = 30
    embedding_model: str = "pyannote/wespeaker-voxceleb-resnet34-LM"
    embedding_device: Literal["mps", "cpu"] = "cpu"
    embed_window_sec: float = 2.0
    embed_windows_per_turn: int = 1
    min_turn_sec: float = 0.30
    global_cluster_min_chunks: int = 2


class SeparationCfg(Strict):
    enabled: bool = True
    demucs_model: str = "htdemucs"
    device: Literal["mps", "cpu"] = "mps"


class SegmentingCfg(Strict):
    split_gap_sec: float = 0.8
    max_turn_sec: float = 14.0
    hard_max_turn_sec: float = 20.0


class RefMiningCfg(Strict):
    min_duration_sec: float = 10.0
    max_duration_sec: float = 15.0
    fallback_min_duration_sec: float = 5.0
    fallback_max_duration_sec: float = 18.0
    target_duration_sec: float = 12.0
    duration_tolerance_sec: float = 5.0
    min_words: int = 18
    max_words: int = 45
    max_internal_gap_sec: float = 0.8
    min_rms_db: float = -35.0
    hard_min_rms_db: float = -48.0
    max_peak_db: float = -1.0


class LLMCfg(Strict):
    base_url: str = "https://api.deepseek.com/v1"
    model: str = "deepseek-flash"
    temperature: float = 0.2
    max_retries: int = 3
    timeout_sec: int = 180
    zh_chars_per_sec: float = 4.4
    chars_per_zh_han: float = 1.0
    chars_per_zh_en_word: float = 1.5
    budget_retry: int = 1
    pass1_sample_max_turns: int = 60
    pass1_sample_max_chars: int = 12000
    batch_turns: int = 15
    context_turns: int = 3
    api_key: str = Field(default="", exclude=True)


class TTSQualityCfg(Strict):
    """音质客观指标（只告警、不阻断）。"""

    enabled: bool = True
    sample_turns: int = 40
    similarity_warn: float = 0.45
    f0_iqr_warn_hz: float = 30.0


class TTSCfg(Strict):
    engine: str = "qwen3_mlx"
    model_id: str = "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16"
    sample_rate: int = 24000
    lang_code: str = "Chinese"
    split_guard: bool = True
    max_retries_per_segment: int = 2
    duration_deviation_tolerance: float = 0.40
    duration_undershoot_tolerance: float = 0.50
    silence_rms_db: float = -45.0
    min_effective_speech_sec: float = 0.3
    max_internal_silence_sec: float = 2.0
    cache_clear_interval: int = 50
    seed: int = 42
    # 提速旋钮（v0.3.3）：同说话人批处理 + 说话人级并行进程
    batch_size: int = 4
    parallel_workers: int = 2
    batch_fallback_to_single: bool = True
    worker_stall_timeout_sec: int = 600
    quality: TTSQualityCfg = Field(default_factory=TTSQualityCfg)


class MasteringCfg(Strict):
    # --- 中文独立时间轴（SPEC §5 Stage 6）---
    min_turn_gap_sec: float = 0.20
    max_turn_gap_sec: float = 1.50
    tail_pad_sec: float = 0.30
    length_ratio_warn: float = 1.35
    # --- 混音与响度 ---
    bg_duck_db: float = -20.0
    target_lufs: float = -16.0
    true_peak_db: float = -1.5
    loudness_range: float = 11.0
    mp3_bitrate: str = "192k"
    # --- 字幕 ---
    subtitle_font: str = "PingFang SC"
    subtitle_max_zh_chars_per_line: int = 18
    subtitle_max_en_chars_per_line: int = 72
    subtitle_zh_offset_sec: float = 0.0


class PublisherCfg(Strict):
    enabled: bool = False
    type: str = "s3_rss"
    bucket_name: str = ""
    endpoint_url: str = ""
    region_name: str = "auto"
    public_base_url: str = ""
    podcast_title: str = ""
    podcast_description: str = ""
    podcast_author: str = ""
    podcast_email: str = ""
    podcast_language: str = "zh-cn"
    podcast_category: str = "Technology"
    podcast_cover_url: str = ""
    disclaimer_footer: str = ""


class DoctorCfg(Strict):
    min_free_disk_gb: float = 20


class Settings(Strict):
    workspace_dir: str = "./workspace"
    db_path: str = "./db/jobs.sqlite"
    glossary_path: str = "./config/global_glossary.yaml"
    prompts_dir: str = "./prompts"

    pipeline: PipelineCfg = Field(default_factory=PipelineCfg)
    tools: ToolsCfg = Field(default_factory=ToolsCfg)
    ingest: IngestCfg
    asr: AsrCfg = Field(default_factory=AsrCfg)
    diarization: DiarizationCfg = Field(default_factory=DiarizationCfg)
    separation: SeparationCfg = Field(default_factory=SeparationCfg)
    segmenting: SegmentingCfg = Field(default_factory=SegmentingCfg)
    ref_mining: RefMiningCfg = Field(default_factory=RefMiningCfg)
    llm: LLMCfg = Field(default_factory=LLMCfg)
    tts: TTSCfg = Field(default_factory=TTSCfg)
    mastering: MasteringCfg = Field(default_factory=MasteringCfg)
    publisher: PublisherCfg = Field(default_factory=PublisherCfg)
    doctor: DoctorCfg = Field(default_factory=DoctorCfg)

    # --- helpers -------------------------------------------------------
    @property
    def workspace(self) -> Path:
        return Path(self.workspace_dir).expanduser().resolve()

    @property
    def prompts(self) -> Path:
        return Path(self.prompts_dir).expanduser().resolve()

    def episode_dir(self, workspace_path: str) -> Path:
        """`episodes.workspace_path` 恒为相对 workspace_dir 的路径（SPEC §4.5）。"""
        return self.workspace / workspace_path

    def prompt_text(self, name: str) -> str:
        return (self.prompts / name).read_text(encoding="utf-8")


class Glossary(Strict):
    keep_english: list[str] = Field(default_factory=list)
    preferred_translations: dict[str, str] = Field(default_factory=dict)
    spell_out_acronyms: list[str] = Field(default_factory=list)

    def prompt_block(self) -> str:
        lines = ["keep_english（保持英文）: " + ", ".join(self.keep_english)]
        if self.preferred_translations:
            pairs = "; ".join(f"{k} -> {v}" for k, v in self.preferred_translations.items())
            lines.append("preferred_translations: " + pairs)
        return "\n".join(lines)


def _settings_path(explicit: str | Path | None = None) -> Path:
    if explicit is not None:
        return Path(explicit).expanduser()
    env = os.environ.get("PODCAST_DUB_SETTINGS")
    if env:
        return Path(env).expanduser()
    # ① 当前目录优先（显式在原仓库内操作时赢）→ ② 源码树锚定（链接到 ~/.local/bin 的 dub 任意 cwd 可用）
    search_roots = [Path.cwd(), Path(__file__).resolve().parents[2]]
    for root in search_roots:
        for candidate in (root / "config" / "settings.yaml", root / "config" / "settings.example.yaml"):
            if candidate.exists():
                return candidate
    raise FileNotFoundError(
        "找不到 config/settings.yaml（在项目根执行，或设置 PODCAST_DUB_SETTINGS 指向它）"
    )


def _project_root(cfg_path: Path) -> Path:
    """settings.yaml 位于 `<root>/config/` 时取 `<root>`，否则取 settings 自身所在目录。"""
    parent = cfg_path.resolve().parent
    return parent.parent if parent.name == "config" else parent


def _anchor(value: str, root: Path) -> str:
    """相对路径一律锚定到项目根，使 `dub` 在任意 cwd 下都能找到同一份 workspace/db。"""
    p = Path(value).expanduser()
    return str(p) if p.is_absolute() else str(root / p)


def load_settings(path: str | Path | None = None) -> Settings:
    cfg_path = _settings_path(path)
    root = _project_root(cfg_path)
    load_dotenv(root / ".env", override=False)
    load_dotenv(".env", override=False)
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    cfg = Settings.model_validate(raw)

    # 环境变量覆盖（密钥只从环境读取，SPEC §2.2 铁律 4）
    if os.environ.get("LLM_BASE_URL"):
        cfg.llm.base_url = os.environ["LLM_BASE_URL"]
    if os.environ.get("LLM_MODEL"):
        cfg.llm.model = os.environ["LLM_MODEL"]
    cfg.llm.api_key = (
        os.environ.get("LLM_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or os.environ.get("GRABGPT_API_KEY")
        or ""
    )
    # 相对路径锚定项目根（否则在别的目录执行 `dub` 会另起一套 workspace/db）
    cfg.workspace_dir = _anchor(cfg.workspace_dir, root)
    cfg.db_path = _anchor(cfg.db_path, root)
    cfg.glossary_path = _anchor(cfg.glossary_path, root)
    cfg.prompts_dir = _anchor(cfg.prompts_dir, root)

    cfg.workspace.mkdir(parents=True, exist_ok=True)
    Path(cfg.db_path).expanduser().parent.mkdir(parents=True, exist_ok=True)
    return cfg


def load_glossary(path: str | Path) -> Glossary:
    data = yaml.safe_load(Path(path).expanduser().read_text(encoding="utf-8")) or {}
    return Glossary.model_validate(data)


def settings_root(cfg: Settings) -> Path:
    """配置里相对路径的基准目录 = settings.yaml 所在的工程根。"""
    return _settings_path().parent.parent
