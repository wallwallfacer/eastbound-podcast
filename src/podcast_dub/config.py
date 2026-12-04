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
    """人声分离门控（v0.4.0）。

    `mode=auto` 时先用底噪判断：干净棚录纯对话播客直接跳过 Demucs ——
    Demucs 对纯人声会留下「发虚」的声底，并把英文人声残影塞进 audio_bg.wav，
    后者在 S6 被垫在中文下面造成串音。
    """

    enabled: bool = True
    mode: Literal["auto", "always", "off"] = "auto"
    demucs_model: str = "htdemucs"
    device: Literal["mps", "cpu"] = "mps"
    # auto 模式下：底噪低于该值即判定为干净人声，跳过分离
    clean_floor_db: float = -42.0

    @property
    def effective_mode(self) -> Literal["auto", "always", "off"]:
        """向后兼容：旧配置只写了 `enabled: false` 时等价于 `mode: off`。"""
        return self.mode if self.enabled else "off"


class SegmentingCfg(Strict):
    split_gap_sec: float = 0.8
    # v0.4.0：窗口放宽，减少同一说话人长段落被反复切碎导致的语调重置
    max_turn_sec: float = 18.0
    hard_max_turn_sec: float = 26.0


class RefMiningCfg(Strict):
    """黄金参考音（v0.4.0 收紧到 6-10s / 8s 目标，适配 Qwen3-TTS 与 VoxCPM2）。"""

    min_duration_sec: float = 6.0
    max_duration_sec: float = 10.0
    fallback_min_duration_sec: float = 5.0
    fallback_max_duration_sec: float = 18.0
    target_duration_sec: float = 8.0
    duration_tolerance_sec: float = 5.0
    min_words: int = 12
    max_words: int = 35
    max_internal_gap_sec: float = 0.8
    min_rms_db: float = -35.0
    hard_min_rms_db: float = -48.0
    max_peak_db: float = -1.0
    # v0.4.0：完整句边界 + 口癖惩罚
    sentence_bonus: float = 0.25
    clean_start_bonus: float = 0.15
    broken_boundary_penalty: float = 0.4
    disfluency_penalty_max: float = 0.6
    # 性别判定阈值（中位基频）
    gender_male_max_hz: float = 165.0


class LLMCfg(Strict):
    base_url: str = "https://api.deepseek.com/v1"
    model: str = "deepseek-flash"
    temperature: float = 0.2
    max_retries: int = 3
    timeout_sec: int = 180
    # v0.4.0：5.5 字/秒的软上限 —— 旧 4.4 字/秒硬红线会把短句压成电报体
    zh_chars_per_sec: float = 5.5
    chars_per_zh_han: float = 1.0
    chars_per_zh_en_word: float = 1.5
    budget_retry: int = 1
    # soft：优先保自然口语，只拦明显冗长；strict：v0.3.x 的硬压榨行为
    budget_mode: Literal["soft", "strict"] = "soft"
    min_zh_chars: int = 14
    budget_soft_factor: float = 1.35
    budget_hard_factor: float = 2.0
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
    # native（无参考音）模式下的音色稳定性门禁：抽样句与其质心的余弦相似度
    self_similarity_warn: float = 0.65


# 内置 VoxCPM2 VoiceDesign 描述：2 男 2 女标准普通话播客音色
DEFAULT_VOXCPM2_VOICES: dict[str, str] = {
    "male_1": "一位四十岁左右的中文男性播客主持人，声音沉稳、低沉、语速适中，发音清晰标准",
    "male_2": "一位三十岁左右的中文男性科技嘉宾，声音清亮自然、有活力，标准普通话",
    "female_1": "一位三十岁左右的中文女性播客主持人，声音温和亲切、明亮清晰，标准普通话",
    "female_2": "一位三十五岁左右的中文女性科技从业者，声音干净利落、沉稳专业，标准普通话",
}


class TTSCfg(Strict):
    """TTS 引擎配置（v0.4.0：原生中文优先 + 多引擎本地 MLX）。"""

    engine: Literal["qwen3_mlx", "voxcpm2"] = "qwen3_mlx"
    # native = 用模型自带中文音色（零参考音、无 ICL 洋腔）；clone = 克隆英文原声
    voice_mode: Literal["native", "clone"] = "native"
    # clone 模式下的参考音用法：xvector 只给声纹（无英文韵律、避开库内 1.5 惩罚）/ icl 完整 ICL
    clone_mode: Literal["xvector", "icl"] = "xvector"
    model_id: str = "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16"
    # voice_mode=clone 时改用 Base 模型（CustomVoice 没有 ref_audio 克隆路径）
    clone_model_id: str = "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16"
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
    # --- 采样参数（v0.4.0：显式传入，不依赖模型 generation_config）---
    temperature: float = 0.7
    top_k: int = 40
    top_p: float = 0.85
    repetition_penalty: float = 1.05
    # --- 原生中文音色池与风格 ---
    native_male_voices: list[str] = Field(default_factory=lambda: ["Uncle_Fu", "Dylan", "Eric"])
    native_female_voices: list[str] = Field(default_factory=lambda: ["Serena", "Vivian"])
    speaker_voices: dict[str, str] = Field(default_factory=dict)
    speaker_instruct_overrides: dict[str, str] = Field(default_factory=dict)
    speaker_instruct: str = "像播客里随口聊天那样说，语速自然偏快一点，不要播音腔"
    # 可选：用自带中文参考音覆盖 S3 挖出的英文原声（仅 clone 模式有意义）
    speaker_ref_overrides: dict[str, dict[str, str]] = Field(default_factory=dict)
    spell_out_acronyms: bool = False
    # --- VoxCPM2 ---
    voxcpm2_model_id: str = "mlx-community/VoxCPM2-8bit"
    voxcpm2_cfg_value: float = 2.0
    voxcpm2_timesteps: int = 10
    voxcpm2_anchor_text: str = "大家好，欢迎收听今天的节目，我们聊一聊人工智能领域最近发生的变化。"
    voxcpm2_voice_descriptions: dict[str, str] = Field(
        default_factory=lambda: dict(DEFAULT_VOXCPM2_VOICES)
    )
    quality: TTSQualityCfg = Field(default_factory=TTSQualityCfg)

    @property
    def active_model_ids(self) -> list[str]:
        """启动时实际会加载的模型（供校验与提示）。"""
        if self.engine == "voxcpm2":
            return [self.voxcpm2_model_id]
        return [self.model_id if self.voice_mode == "native" else self.clone_model_id]


class MasteringCfg(Strict):
    # --- 中文独立时间轴（SPEC §5 Stage 6）---
    # 同一说话人连续分块之间（句内接续，停顿更短）
    same_speaker_min_gap_sec: float = 0.15
    same_speaker_max_gap_sec: float = 0.60
    # 换人停顿（对话呼吸感，需要更长的间隔）
    min_turn_gap_sec: float = 0.25
    max_turn_gap_sec: float = 1.20
    tail_pad_sec: float = 0.30
    length_ratio_warn: float = 1.35
    # --- 拼接工艺（v0.4.0）---
    fade_in_ms: float = 10.0
    fade_out_ms: float = 15.0
    trim_silence_db: float = -45.0
    trim_pad_ms: float = 30.0
    # --- 说话人响度均衡 ---
    speaker_level_target_db: float = -20.0
    # 说话人间常见音量差在 10dB 内，限幅留到 12dB 才能真的拉平（同时防止极端放大）
    speaker_level_max_gain_db: float = 12.0
    # --- 混音与响度 ---
    bg_duck_db: float = -20.0
    # audio_bg.wav 整体能量低于该值（多为串音残影）时不混入
    bg_min_rms_db: float = -40.0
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
