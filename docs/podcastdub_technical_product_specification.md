# PodcastDub — 英文长访谈全自动中文译制流水线技术规格书 (SPEC) v0.2.1

> **给实现模型（Coding Agent）的阅读指令**：
> 本文档是单一事实来源（Single Source of Truth）。请严格遵守本文档定义的文件路径、Pydantic 数据结构、SQLite 表结构、接口签名、Prompt 模板与库调用方式。**禁止擅自引入未声明的外部服务、禁止修改数据契约字段名、禁止实现“非目标范围”内的功能。**
> 本文档中的一切阈值、系数、时长上限，**必须**从 `config/settings.yaml` 读取（键名见第 4.1 节与第 11 节冻结常量表），**禁止在 Python 代码里硬编码字面量**。

## 0. 修订记录

| 版本 | 日期 | 修订摘要 |
| :--- | :--- | :--- |
| 0.1.0 | 2026-11-28 | 初稿：7 阶段架构、三源适配、SQLite + Pydantic 契约、CLI 与 doctor 规格。 |
| 0.2.1 | 2026-12-01 | **实现校准**（在真实 Apple Silicon 环境跑通后回写）：`mlx_whisper` 无 `vad_filter` 参数改为原生 `no_speech_threshold`/`logprob_threshold`；新增 `diarization.engine`（`auto\|pyannote\|embedding`）与**声纹嵌入路径**（2s 短窗 + 全局 KMeans），解决无 `HF_TOKEN` 时 gated pyannote 管线不可用；`ffmpeg` 自动探测（需 `ass` 滤镜 + `h264_videotoolbox`，精简构建自动改用 `imageio-ffmpeg` 静态版）；`torchaudio<2.9` 钉版；`--section` 片段下载、`dub retry --until`、下游产物清理；音频短于时间窗时保持原速、全局 drift 只做加速校正。 |
| 0.2.0 | 2026-12-01 | 纠错加固：校正 `mlx-audio` 版本与 Qwen3-TTS 调用方式（F1/F2）、补齐 TTS 性能观测（F3）、重写 Stage 6 视频封装与音画对齐（F4/F5）、拆出 `diarization` 配置块并定义设备回退（F6）、修正 Demucs 子进程入口（F7）、新增字数额度闭环校验（F8）、TTS 清单改 JSONL 双写（F9）、定义 `--no-video` 语义（F10）、定义无分离场景的音频来源（F11）、统一 `episode_id`/`rss_guid`/workspace 路径规范（F12）、Pass 1 补章节输入（F13）、`release_memory()` 版本探测（F14）；新增 `probe-tts`/`status` 子命令、分块 diarization、心跳与期望耗时表、第 11 节冻结常量表。 |

---

## 1. 产品目标与边界

### 1.1 核心目标

构建一个运行在 **Apple Silicon Mac（M1–M4，16GB–64GB+ 统一内存）** 上的 Python CLI 引擎，将 1–3 小时英文 1v1 深度访谈（**同时兼容视频访谈与纯音频英文播客**）全自动转化为中文访谈：

1. **声色保真**：全开源本地零样本语音克隆，保留主持人与嘉宾各自原有声色。
2. **自然中英混读**：保留科技/商业高频英文术语（如 `LLM`、`PMF`、`Agent`、`Scaling Law`），贴合中文科技听众习惯。
3. **音画统一一套轨**：通过翻译控字数 + 静音借用 + 温和变速（`0.90x–1.25x`）贴合原时间轴；音频为主，视频仅替换中文配音并烧录中英双语硬字幕（纯音频播客自动用封面图生成静态视频底图）。
4. **全自动闭环**：支持单条链接（YouTube、Apple Podcasts 单集页、音频直链）、英文播客 RSS Feed、本地文件输入，支持断点续跑、本地结构化归档（兼容 Obsidian），并通过 S3 兼容存储（Cloudflare R2 / 国内 OSS）与标准播客 `feed.xml` 自动同步上线小宇宙。
5. **长单集可跑完**：1–3 小时单集**不做时长裁剪**，通过「设备自动选择 + 分块处理 + 30 秒心跳 + 句级/块级断点续跑」保证在 16GB 机器上也能跑完（期望耗时见 8.2 节）。

### 1.2 明确的非目标范围（MVP 禁止实现）

- **禁止**实现口型同步（Lip-Sync）。
- **禁止**构建 Web 前端 UI、用户登录系统或数据库服务器（仅用本地 CLI + SQLite）。
- **禁止**构建后台常驻定时轮询守护进程与 IM Bot（仅通过 `PodcastRssAdapter` 支持手动按需抓取 RSS 最新 N 期，定时守护在 Phase 2 实现）。
- **禁止**绕过 Spotify 等平台的 DRM 加密（遇到 Spotify 节目统一使用其公开播客 RSS 地址）。
- **禁止**支持超过 3 人的强重叠圆桌会议优化（当前聚焦 1v1 访谈，允许 2–3 个说话人槽位以兼容片头旁白/广告）。
- **禁止**实现多任务并行执行（`dub run --jobs` 仅接受 `1`，并行编排在 Phase 2）。
- **禁止**实现软字幕开关、字幕多语言扩展、人工审核工作流。

---

## 2. 运行环境与硬性工程约束

### 2.1 系统与依赖

- **操作系统**：macOS (Apple Silicon `arm64`)
- **Python 版本**：`3.11` 或 `3.12`，包管理统一使用 `uv`
- **系统级依赖（Homebrew）**：
  - `ffmpeg`（需支持 `h264_videotoolbox` 硬件编码、`loudnorm` 滤镜与 `ass`/`subtitles` 滤镜）
  - `rubberband`（可选；缺失时自动降级为 `ffmpeg atempo` 保音调变速）
  - **ffmpeg 构建要求**：必须带 `ass`/`subtitles` 滤镜（libass）与 `h264_videotoolbox` 编码器。`tools.ffmpeg_path=auto` 时按此条件探测系统 `ffmpeg`，不满足则自动使用 `imageio-ffmpeg` 提供的静态构建（实测 Homebrew 精简构建缺 libass）。
  - **`torchaudio` 版本**：`pyannote.audio 3.x` 依赖 `torchaudio.AudioMetaData`，该 API 在 2.9 被移除，故钉 `torchaudio>=2.3,<2.9`（`torch` 同理）。
- **核心 Python 依赖**：详见第 10.1 节 `pyproject.toml` 完整定义（含 `yt-dlp` 与 `feedparser`）。

### 2.2 五条硬性工程铁律

1. **严禁模型常驻内存（16GB Mac 生存线）**：
   - 绝不同时加载 Demucs、Whisper、Pyannote 与 Qwen3-TTS。
   - 耗时且吃内存的重模型阶段（Demucs）以独立子进程（`subprocess.run`）运行，进程退出即彻底归还 OS 内存。
   - 同一进程内切换模型前必须执行 `del model; gc.collect()`，再调用 `utils/memory.py::release_memory()`。
   - `release_memory()` **必须做逐级能力探测**（不同 `mlx` 版本 API 名称不一致），缺失则静默跳过，**禁止**直接 `mx.clear_cache()` 硬调用：

     ```python
     def release_memory() -> None:
         gc.collect()
         import mlx.core as mx
         clear = getattr(mx, "clear_cache", None) or getattr(getattr(mx, "metal", None), "clear_cache", None)
         if callable(clear):
             clear()
         torch = sys.modules.get("torch")           # 只在已导入时才处理，避免无谓加载
         if torch is not None and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
             torch.mps.empty_cache()
     ```
2. **文件即状态，原子写入，断点续跑**：
   - 写入任何 `.json` / `.xml` / `.md` 文件必须先写入同目录 `*.tmp` 再调用 `os.replace(tmp_path, target_path)`，防止中途断电导致文件损坏。
   - 流水线共 7 个阶段，每阶段开始前检查完成标记与产物文件；重跑时已完成的阶段、已完成的 diarization 分块、已通过质检的单句 TTS 音频自动跳过。
3. **防休眠保护**：
   - `dub run` 主循环使用 macOS 原生 `caffeinate -i -w <pid>` 防止长任务执行期间机器休眠（`--no-caffeinate` 关闭）。
4. **严格配置外置**：
   - 所有 API Key（`LLM_API_KEY`、`HF_TOKEN`、R2/OSS 凭证）仅通过 `.env` 或环境变量读取，禁止硬编码，禁止打印到日志。
   - 所有数值阈值只允许出现在 `config/settings.yaml`；代码中出现的字面量仅限协议常量（如 `16000`、`44100`、`"Chinese"` 之外的纯结构值）与算法内部归一化因子。
5. **长任务可观测**：
   - 任何预计超过 **30 秒**的循环（逐句 TTS、逐批翻译、逐块 diarization、逐块分离、逐 turn 对齐）**必须**每 30 秒（`pipeline.heartbeat_sec`）输出一条 `rich` 进度日志，并以原子写方式更新 `work/progress.json`（`ProgressSnapshot` 结构，见 4.4 节）。
   - 心跳用于判定“是否卡死”：若实际耗时超过第 8.2 节期望耗时的 3 倍且 `progress.json` 的 `done` 未变化，视为疑似卡死并提示用户。

---

## 3. 工程目录结构

```text
podcast-dub/
├── pyproject.toml
├── .env.example
├── config/
│   ├── settings.example.yaml       # 运行参数模板（键名见 4.1 节）
│   └── global_glossary.yaml        # 全局科技/商业中英混读术语词库
├── prompts/
│   ├── pass1_profile.md            # Stage 4 Pass 1 全局建档 System Prompt
│   ├── pass2_translate.md          # Stage 4 Pass 2 批翻译控时长 System Prompt
│   └── compress_turn.md            # Stage 5 单句超长精简压缩 System Prompt
├── scripts/
│   └── smoke_90s.sh                # 用户手动执行的 90 秒端到端冒烟脚本
├── src/
│   └── podcast_dub/
│       ├── __init__.py
│       ├── cli.py                  # Typer CLI 入口（doctor / add / run / status / probe-tts 等）
│       ├── config.py               # Pydantic Settings + YAML 加载器
│       ├── db.py                   # SQLite 初始化、幂等迁移（ensure_columns）与 CRUD
│       ├── doctor.py               # Apple Silicon 环境自检逻辑
│       ├── models.py               # 全链路 Pydantic v2 数据模型
│       ├── utils/
│       │   ├── io.py               # 原子写文件、slug 生成、make_episode_id、路径解析
│       │   ├── media.py            # ffprobe/ffmpeg 封装、封面兜底图生成、rubberband 封装
│       │   ├── memory.py           # release_memory() 能力探测 + caffeinate 上下文管理器
│       │   ├── hfmodels.py         # HF 模型文件本地化下载（绕开 gated/token 参数问题）
│       │   ├── progress.py         # 心跳与 work/progress.json 写入
│       │   ├── subtitles.py        # 双语 SRT（三份）/ ASS 生成器
│       │   ├── text_budget.py      # count_zh_budget / trim_to_budget（纯函数）
│       │   └── text_norm.py        # 中英混读 TTS 文本正则化
│       ├── interfaces/
│       │   ├── source.py           # SourceAdapter Protocol
│       │   ├── tts.py              # TTSEngine Protocol
│       │   └── publisher.py        # Publisher Protocol
│       ├── sources/
│       │   ├── ytdlp_source.py     # YouTube / Apple Podcasts 单集页 / 音频直链适配器
│       │   ├── podcast_rss_source.py # 英文播客 RSS Feed 解析与拉取适配器 (feedparser)
│       │   └── local_source.py     # 本地音视频文件导入适配器
│       ├── stages/
│       │   ├── base.py             # Stage 基类与统一上下文
│       │   ├── s1_ingest.py        # 阶段1：多源素材拉取与音频标准化
│       │   ├── s2_asr_diarize.py   # 阶段2：人声分离 + 转写 + 说话人聚类
│       │   ├── s3_ref_mining.py    # 阶段3：黄金参考音色自动挖掘
│       │   ├── s4_translate.py     # 阶段4：两阶段语义翻译与时长预算
│       │   ├── s5_tts.py           # 阶段5：本地克隆合成 + 自动质检自愈
│       │   ├── s6_mastering.py     # 阶段6：时间轴对齐 + 混音 + 字幕与视频封装
│       │   └── s7_archive_pub.py   # 阶段7：本地归档 + S3/R2 上传 + RSS 更新
│       ├── engines/
│       │   ├── llm_client.py       # OpenAI 兼容 LLM 客户端（重试 + JSON 校验）
│       │   └── qwen3_mlx_tts.py    # mlx-audio Qwen3-TTS Base 实现
│       ├── publishers/
│       │   ├── s3_rss_publisher.py # Cloudflare R2 / OSS + feed.xml 生成器
│       │   └── local_publisher.py  # 仅本地归档发布器（调试/离线模式）
│       └── pipeline.py             # 7 阶段串行编排器与状态推进
└── tests/
    ├── fixtures/                   # 极小测试 JSON、模拟 RSS XML、合成 WAV、diarization_chunks/*.json
    ├── test_db.py
    ├── test_doctor.py
    ├── test_sources.py             # Local / Ytdlp 参数构建 / PodcastRssAdapter
    ├── test_text_budget.py         # 字数预算与从句裁剪
    ├── test_text_norm.py
    ├── test_ref_mining.py
    ├── test_s2_diarize_merge.py    # 纯函数归属 + 分块聚类（假数据，不加载模型）
    ├── test_s4_translate.py
    ├── test_s5_tts_qc.py
    ├── test_time_align.py          # compute_alignment_plan + ffmpeg 参数断言
    ├── test_rss_builder.py
    └── test_pipeline_mock.py       # 全链路 Mock 集成测试
```

---

## 4. 数据契约与存储规范

### 4.1 配置文件 (`config/settings.yaml`)

```yaml
workspace_dir: "./workspace"
db_path: "./db/jobs.sqlite"
glossary_path: "./config/global_glossary.yaml"
prompts_dir: "./prompts"

pipeline:
  heartbeat_sec: 30                  # 长循环心跳与 progress.json 刷新间隔

tools:
  ffmpeg_path: "auto"                # auto | 显式路径（auto 要求 ass 滤镜 + h264_videotoolbox）

ingest:
  # 音视频自适应格式选择器：优先抓 <=1080p 视频+音频，纯音频播客自动回退到 bestaudio/best
  ytdlp_format: "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/bestvideo[height<=1080]+bestaudio/bestaudio/best"
  # --no-video 时使用的纯音频格式降级串
  ytdlp_format_audio_only: "bestaudio[ext=m4a]/bestaudio/best"
  http_timeout_sec: 60
  user_agent: "PodcastDub/0.2 (+https://github.com/local/podcast-dub)"
  section: null                      # 只下载片段，如 "14-74"（yt-dlp download_ranges）

asr:
  whisper_model: "mlx-community/whisper-large-v3-turbo"
  language: "en"
  vad_min_silence_ms: 300            # 自研能量 VAD 切分长段时的最小静音（mlx_whisper 无 vad_filter 参数）
  initial_prompt_mode: "glossary"    # off | glossary：取 keep_english 前 N 个 token 作 initial_prompt
  initial_prompt_max_tokens: 200
  drop_no_speech_prob: 0.6           # 高于该值的段直接丢弃
  drop_avg_logprob: -1.0             # 低于该值的段直接丢弃

diarization:
  enabled: true
  engine: "auto"                     # auto | pyannote | embedding
  # auto：有 HF_TOKEN 时优先官方 pyannote 管线，否则走声纹嵌入路径（见 Stage 2 2.3）
  model_id: "pyannote/speaker-diarization-3.1"
  device: "auto"                     # auto（先试 mps，失败回退 cpu）| mps | cpu
  num_speakers: 2                    # 1v1 硬约束；含片头旁白/广告时设 3
  chunk_sec: 600                     # 10 分钟一块；0 = 不分块，直接用 pyannote 标签
  chunk_overlap_sec: 30
  embedding_model: "pyannote/wespeaker-voxceleb-resnet34-LM"
  embedding_device: "cpu"            # 声纹模型设备（MPS 对该模型无收益）
  embed_window_sec: 2.0              # 声纹窗口：短窗区分度显著优于整段平均
  embed_windows_per_turn: 1          # 每个 turn 取几个窗口均值（>1 会削弱区分度，默认 1）
  min_turn_sec: 0.30                 # 短于该时长的 diarization turn 视为噪声
  global_cluster_min_chunks: 2       # 少于该块数时不做跨块全局聚类

separation:
  enabled: true
  demucs_model: "htdemucs"
  device: "mps"                      # 若 MPS 报错自动降级 cpu

segmenting:                          # Stage 4 意群合并规则（原为正文散落阈值）
  split_gap_sec: 0.8
  max_turn_sec: 14.0
  hard_max_turn_sec: 20.0

ref_mining:
  min_duration_sec: 10.0
  max_duration_sec: 15.0
  fallback_min_duration_sec: 5.0
  fallback_max_duration_sec: 18.0
  target_duration_sec: 12.0
  duration_tolerance_sec: 5.0
  min_words: 18
  max_words: 45
  max_internal_gap_sec: 0.8
  min_rms_db: -35.0
  hard_min_rms_db: -48.0             # 兜底片段的绝对下限，低于则认为该说话人无可用参考音
  max_peak_db: -1.0

llm:
  base_url: "https://api.deepseek.com/v1"
  model: "deepseek-flash"
  temperature: 0.2
  max_retries: 3
  timeout_sec: 120
  zh_chars_per_sec: 4.4              # 用于计算目标字数预算
  chars_per_zh_han: 1.0              # 字数预算换算：1 个汉字 = 1.0 字
  chars_per_zh_en_word: 1.5          # 字数预算换算：1 个英文单词 = 1.5 字
  budget_retry: 1                    # 超预算时带反馈重试次数
  pass1_sample_max_turns: 60
  pass1_sample_max_chars: 12000
  batch_turns: 15                    # Pass 2 每批 turn 数
  context_turns: 3                   # 每批附带的只读上文 turn 数

tts:
  engine: "qwen3_mlx"
  # 16GB Mac 可改为 "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-bf16"
  model_id: "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16"
  sample_rate: 24000                 # 期望采样率；实际以 GenerationResult.sample_rate 为准
  lang_code: "Chinese"               # 必须在 generate() 中显式传入（跨语种克隆铁律）
  split_guard: true                  # tts_text 中出现换行/制表符即视为 bug 并抛错
  max_retries_per_segment: 2
  duration_deviation_tolerance: 0.40 # 合成时长超过目标 +40% 仅作早期告警（最终以对齐计划为准）
  duration_undershoot_tolerance: 0.50
  silence_rms_db: -45.0              # 整句 RMS 低于该值判定为空音
  min_effective_speech_sec: 0.3
  max_internal_silence_sec: 2.0
  cache_clear_interval: 50           # 每 50 句清理一次 MLX 缓存
  seed: 42                           # 基础随机种子（重试时 +attempt）

mastering:
  turn_gap_sec: 0.08                 # 相邻 turn 最小间隔
  max_silence_borrow_sec: 0.40       # 最多向后借用静音
  min_speed_ratio: 0.90
  max_speed_ratio: 1.25
  drift_warn_sec: 1.5
  drift_global_speed_cap: 1.05       # 全局 drift 校正的变速上限
  bg_duck_db: -20.0
  target_lufs: -16.0
  true_peak_db: -1.5
  loudness_range: 11.0
  mp3_bitrate: "192k"
  render_video: true
  video_codec: "h264_videotoolbox"
  video_bitrate: "3500k"
  video_audio_codec: "aac"
  video_audio_bitrate: "192k"
  audio_only_video_fps: 5            # 纯音频播客静态封面视频帧率（5fps 使烧录字幕抖动 <= 0.1s）
  audio_only_video_resolution: "1920x1080"
  cover_canvas_color: "#111827"
  subtitle_font: "PingFang SC"
  subtitle_max_zh_chars_per_line: 18
  subtitle_max_en_chars_per_line: 72   # ASS 英文行折行宽度（避免超框）
  subtitle_zh_offset_sec: 0.0        # 硬字幕整体时间偏移微调

publisher:
  enabled: false                     # MVP 初次本地试跑默认 false，配置完 R2/OSS 后改 true
  type: "s3_rss"
  bucket_name: "my-podcast-bucket"
  endpoint_url: "https://<account_id>.r2.cloudflarestorage.com"
  region_name: "auto"
  public_base_url: "https://podcast.example.com"
  podcast_title: "英文深度访谈中文译制版"
  podcast_description: "全开源 AI 声色保留的科技与商业长访谈中文播客"
  podcast_author: "PodcastDub"
  podcast_email: "owner@example.com"
  podcast_language: "zh-cn"
  podcast_category: "Technology"
  podcast_cover_url: "https://podcast.example.com/cover.jpg"
  disclaimer_footer: "注：本期节目基于公开英文访谈由开源 AI 语音模型译制，仅供中文学习交流。原节目信息见上方链接。"

doctor:
  min_free_disk_gb: 20               # workspace 所在卷剩余空间下限
```

**禁止**出现未定义配置键：实现时若需要新阈值，先在本节登记再加代码。

### 4.2 全局术语词库 (`config/global_glossary.yaml`)

```yaml
keep_english:
  - "LLM"
  - "PMF"
  - "Agent"
  - "Scaling Law"
  - "RLHF"
  - "Transformer"
  - "ARR"
  - "VC"
  - "SaaS"
  - "API"
  - "GPU"
  - "OpenAI"
  - "Anthropic"

preferred_translations:
  "inference": "推理"
  "post-training": "后训练"
  "hallucination": "幻觉"
  "moat": "护城河"
  "unit economics": "单位经济模型"
  "founder mode": "创始人模式"

spell_out_acronyms: # TTS 预处理时确保逐字母清晰发音
  - "LLM"
  - "PMF"
  - "ARR"
  - "API"
  - "GPU"
  - "RLHF"
  - "VC"
```

### 4.3 SQLite 数据库表结构 (`db/jobs.sqlite`)

```sql
CREATE TABLE IF NOT EXISTS episodes (
    episode_id TEXT PRIMARY KEY,           -- 见 4.5 节生成规则
    source_type TEXT NOT NULL,             -- 'url' | 'podcast_rss' | 'local'
    source_uri TEXT NOT NULL UNIQUE,       -- 去重键：原始 URL、RSS enclosure 直链或本地绝对路径
    feed_url TEXT,                         -- 若来自播客 RSS，记录所属 Feed URL
    rss_item_guid TEXT,                    -- 源 feed 的 <entry.id> 原值（仅供追溯）
    title_en TEXT,
    title_zh TEXT,
    channel_name TEXT,
    duration_sec REAL,
    has_video INTEGER NOT NULL DEFAULT 1,  -- 1=原始含视频轨, 0=纯音频播客源
    render_video INTEGER NOT NULL DEFAULT 1, -- 1=渲染 MP4；--no-video 或 mastering.render_video=false 时为 0
    diarize_device TEXT,                   -- 'mps' | 'cpu'，Stage 2 实际使用的设备
    status TEXT NOT NULL DEFAULT 'pending',-- 'pending'|'running'|'completed'|'failed'
    current_stage TEXT DEFAULT 'none',     -- 'none'|'s1'..'s7'
    error_message TEXT,
    workspace_path TEXT NOT NULL,          -- 相对 workspace_dir 的路径（如 '20261128_xxx_ab12cd'）
    publish_status TEXT NOT NULL DEFAULT 'none', -- 'none'|'published'|'failed'
    published_at TEXT,                     -- ISO8601 UTC
    rss_guid TEXT,                         -- 本站 feed 的 <guid>，恒等于 episode_id
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS stage_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    episode_id TEXT NOT NULL,
    stage_name TEXT NOT NULL,              -- 's1_ingest'..'s7_archive_pub'
    status TEXT NOT NULL,                  -- 'running'|'completed'|'failed'
    started_at TEXT NOT NULL,
    finished_at TEXT,
    metrics_json TEXT,                     -- 键位见下
    error_message TEXT,
    FOREIGN KEY (episode_id) REFERENCES episodes(episode_id)
);

CREATE INDEX IF NOT EXISTS idx_episodes_status ON episodes(status);
CREATE INDEX IF NOT EXISTS idx_stage_runs_ep ON stage_runs(episode_id, stage_name);
```

**列迁移规范**：`db.py` 必须实现幂等的 `ensure_columns(conn, table, {col: ddl})`，用 `PRAGMA table_info` 比对后逐列 `ALTER TABLE ... ADD COLUMN`。v0.1 的旧库升级到 v0.2 时新增 `render_video`、`publish_status`、`diarize_device` 三列，且必须为该库已有行回填默认值。

**`source_uri` 唯一冲突处理**：`dub add` 捕获 `sqlite3.IntegrityError` 或先 `SELECT` 预检，命中时**打印既有 `episode_id` 并跳过**（`rich` 提示 `已存在，跳过：<episode_id>`），禁止静默丢弃。

**`stage_runs.metrics_json` 固定键位**（缺失时写 `null`，禁止改名）：

| 键 | 类型 | 含义 |
| :--- | :--- | :--- |
| `elapsed_sec` | float | 阶段墙钟耗时 |
| `retries` | int | 阶段内重试/自愈次数合计 |
| `turns` | int | 处理的 turn 数（S4/S5/S6） |
| `words` | int | 处理字数（S4/S5） |
| `rtf_avg` | float\|null | 平均实时率（S5，`real_time_factor` 均值） |
| `peak_mem_mb` | float\|null | 观测到的峰值内存（S5） |
| `device` | str\|null | 实际计算设备（`mps`/`cpu`） |
| `drift_sec` | float\|null | 最终全局时间轴漂移（S6） |

### 4.4 核心 Pydantic 数据契约 (`src/podcast_dub/models.py`)

所有阶段间传递的 JSON 文件必须通过以下 Pydantic 模型做 `model_validate_json()` 校验。

1. **`EpisodeMeta` (`meta.json`)**：
   - `episode_id: str`
   - `source_uri: str`
   - `source_type: Literal["url", "podcast_rss", "local"]`
   - `feed_url: str | None = None`
   - `rss_item_guid: str | None = None`
   - `title_en: str`
   - `channel_name: str`
   - `upload_date: str | None` (`YYYY-MM-DD`)
   - `duration_sec: float`
   - `description_en: str`
   - `original_chapters: list[Chapter]`（`start_sec`, `end_sec`, `title`；无章节时为 `[]`，禁止 `None`）
   - `has_video: bool`（由 `ffprobe` 实际探测源文件是否含真实视频轨写入，纯音频播客必须为 `False`）
   - `render_video: bool`（Stage 1 决定：`has_video and cfg.mastering.render_video and not force_no_video`）
   - `raw_media_path: str`（Stage 1 落盘的原始媒体文件路径，如 `work/raw_media.mp4` 或 `work/raw_media.mp3`）
   - `cover_path: str | None`（封面图本地路径，如 `work/cover.jpg`）

2. **`DiarizedTranscript` (`work/diarized_en.json`)**：
   - `language: str` (`"en"`)
   - `speakers: list[str]` (e.g. `["SPEAKER_00", "SPEAKER_01"]`)
   - `diarize_device: Literal["mps", "cpu"]`
   - `segments: list[RawSegment]` (`id`, `start`, `end`, `speaker`, `text`)

3. **`SpeakerRefs` (`work/speaker_refs.json`)**：
   - `refs: dict[str, SpeakerRef]`
   - `SpeakerRef` 字段：`speaker_id`, `display_name`, `ref_audio_path`, `ref_text`, `duration_sec`, `quality_score`, `ref_segment_ids: list[int]`（该参考音由哪些原始 segment 拼接而成，用于人工追溯与调试）, `qc_flags: list[str]`（默认 `[]`，兜底片段标记 `ref_fallback`）

4. **`TranslatedDocument` (`work/translated_zh.json`)**：
   - `title_zh: str`, `summary_zh: str`, `shownotes_md: str`
   - `speaker_roles: dict[str, str]`
   - `episode_glossary: dict[str, str]`
   - `chapters_zh: list[Chapter]`
   - `turns: list[TranslatedTurn]`
   - `TranslatedTurn` 字段：`turn_id: int`, `speaker: str`, `start: float`, `end: float`, `target_duration: float`, `max_zh_chars: int`, `text_en: str`, `text_zh: str`, `tts_text: str`, `qc_flags: list[Literal["budget_retried", "trimmed", "llm_missing"]]`（默认 `[]`）

5. **`TTSManifest` (`work/tts_manifest.json`)**：
   - `items: list[TTSChunkResult]`
   - `TTSChunkResult` 字段：`turn_id: int`, `speaker: str`, `wav_path: str`, `actual_duration: float`, `target_duration: float`, `sample_rate: int`, `rtf: float | None`, `peak_memory_mb: float | None`, `token_count: int | None`, `attempts: int`, `compressed_by_llm: bool`, `qc_status: Literal["pass", "regen", "compressed", "failed"]`, `qc_flags: list[str]`（如 `["speed_retry", "compress_llm", "ref_fallback"]`）

6. **`AlignmentItem` / `AlignmentPlan`（Stage 6 纯函数契约，不落盘）**：
   - `AlignmentItem`: `turn_id: int`, `place_start: float`, `speed_ratio: float`, `borrowed_sec: float`, `needs_compress: bool`
   - `AlignmentPlan`: `items: list[AlignmentItem]`, `global_speed_ratio: float`, `drift_sec: float`, `total_duration: float`

7. **`ProgressSnapshot` (`work/progress.json`，心跳）**：
   - `stage: str`（`s1`..`s7`）
   - `done: int`, `total: int`, `pct: float`
   - `eta_sec: float | None`
   - `updated_at: str`（ISO8601 UTC）

### 4.5 命名与路径规范（F12）

- **`episode_id`**：
  `episode_id = f"{YYYYMMDD}_{slug(title_en)[:40]}_{sha1(source_uri)[:6]}"`
  - `YYYYMMDD` 取 `upload_date`，缺失则取 `dub add` 当日日期。
  - `slug()` 实现：小写、非 `[a-z0-9]` 连续字符替换为 `-`、去首尾 `-`；结果为空时用 `episode`。
  - 同一 `source_uri` 重跑必须得到同一 `episode_id`（`sha1` 部分保证稳定映射），**禁止**引入随机数或时间戳。
- **`workspace_path`**：数据库与 `meta.json` 中**只存相对 `workspace_dir` 的路径**（如 `20261128_foo-bar_ab12cd`），绝对路径一律运行时由 `Path(cfg.workspace_dir) / workspace_path` 拼出。禁止持久化绝对路径（换机器/换目录即失效）。
- **`source_uri` 与片段（`--section`）**：同一 URL 的不同片段视为**不同单集**。带 `--section a-b` 时去重键为
  `<uri>#section=<a-b>`（存入 `episodes.source_uri`），Stage 1 用 `split_section_suffix()` 拆出真实 URI 并据此设置
  `ingest.section`，再交给适配器。`episode_id` 的 `sha1` 输入同样包含该后缀，因此不同片段天然得到不同 id。
- **`rss_item_guid` vs `rss_guid`**：
  - `rss_item_guid` = **源** feed 的 `<entry.id>`（`feedparser` 的 `entry.id`），仅用于追溯与人工核对，可为 `None`。
  - `rss_guid` = **本站** `feed.xml` 中该单集的 `<guid isPermaLink="false">`，其值**恒等于 `episode_id`**。两者语义不重叠，禁止互换。
- **workspace 目录布局**：

  ```text
  workspace/<episode_id>/
  ├── meta.json
  ├── pipeline.log
  ├── work/                       # 中间产物
  │   ├── raw_media.<ext>
  │   ├── cover.jpg
  │   ├── audio_16k_mono.wav
  │   ├── audio_44k_stereo.wav
  │   ├── audio_vocals.wav / audio_bg.wav / audio_vocals_16k.wav
  │   ├── diarize_chunks/<i>.json
  │   ├── diarized_en.json
  │   ├── speaker_refs/<SPEAKER_ID>.wav, speaker_refs.json
  │   ├── translated_zh.json
  │   ├── tts/<turn_id>.wav
  │   ├── tts_manifest.jsonl       # 追加式真相来源
  │   ├── tts_manifest.json        # 原子快照（每 25 条 + 结束时）
  │   ├── alignment_plan.json
  │   ├── subtitles_bilingual.ass
  │   ├── video_bg_1080p.png
  │   ├── probe/                   # dub probe-tts 试听样音
  │   └── progress.json
  └── dist/                       # 终产物
      ├── episode_zh.mp3
      ├── episode_zh.mp4
      ├── subtitles_bilingual.srt
      ├── subtitles_zh.srt
      ├── subtitles_en.srt
      ├── transcript.md
      └── shownotes.md
  ```

---

## 5. 可插拔核心接口与三类输入源规范 (`src/podcast_dub/`)

### 5.1 核心接口 (`interfaces/`)

```python
# interfaces/source.py
class SourceCandidate(BaseModel):
    source_type: Literal["url", "podcast_rss", "local"]
    source_uri: str                        # 唯一去重键（RSS 模式下为 enclosure 音频直链）
    feed_url: str | None = None
    rss_item_guid: str | None = None       # 源 feed 的 entry.id
    title_en: str | None = None
    channel_name: str | None = None
    upload_date: str | None = None
    duration_sec: float | None = None
    description_en: str = ""
    cover_url: str | None = None

class SourceAdapter(Protocol):
    def can_handle(self, uri: str) -> bool: ...
    def discover(self, uri: str, latest: int = 1, match: str | None = None) -> list[SourceCandidate]: ...
    def fetch(self, candidate: SourceCandidate, output_dir: Path, force_no_video: bool = False) -> EpisodeMeta: ...

# interfaces/tts.py
class TTSEngine(Protocol):
    sample_rate: int
    def load(self) -> None: ...
    def synthesize(
        self,
        text: str,
        ref_audio_path: Path,
        ref_text: str,
        out_wav_path: Path,
        target_duration: float,
        seed: int = 42,
    ) -> TTSChunkResult: ...   # 返回含实际时长、采样率与性能观测的完整结果，禁止只返回 float
    def unload(self) -> None: ...

# interfaces/publisher.py
class Publisher(Protocol):
    def publish(self, episode_dir: Path, meta: EpisodeMeta, translated: TranslatedDocument) -> dict: ...
    # 返回值固定结构：{"uploaded": [<key>...], "skipped": [<key>...], "feed_url": "<url>"}
```

### 5.2 三类输入源适配器规范 (`sources/`)

1. **`LocalSource` (`local_source.py`)**：
   - `can_handle(uri)`：`Path(uri).expanduser().exists()` 为真。
   - `discover`：返回单条 `SourceCandidate(source_type="local", source_uri=str(path.resolve()))`。
   - `fetch`：复制到 `work/raw_media<ext>`（跨卷时不用软链），用 `ffprobe` 探测 `has_video` 与 `duration_sec`；若同目录存在 `cover.jpg`/`cover.png` 则一并复制为 `work/cover.jpg`。
2. **`PodcastRssSource` (`podcast_rss_source.py`)**：
   - **触发条件**：`uri.startswith("rss+")`、路径包含 `feed`/`rss`/`.xml`、或通过 `httpx.head`/`get` 探测响应 `Content-Type` 包含 `xml` 或文本前 512 字节含 `<rss` / `<feed`。
   - **解析规范**：使用 `feedparser.parse(xml_bytes)` 解析：
     - 频道名取 `feed.feed.get("title")`，频道封面取 `feed.feed.get("image", {}).get("href")` 或 `itunes_image`。
     - 遍历 `feed.entries`（按发布时间倒序）：从 `entry.enclosures` 中提取首个 `type` 以 `audio/` 开头或后缀为 `.mp3`/`.m4a`/`.wav` 的 `href` 作为 `source_uri`；`rss_item_guid` 取 `entry.get("id")`；若指定 `--match <keyword>`，按大小写不敏感子串过滤 `entry.title`；截取前 `latest` 条（默认 `1`）。
     - 单集封面优先取 `entry.get("image", {}).get("href")`，否则回退到频道封面；音频直链与封面图通过 `httpx` 流式下载（带重定向跟随与重试）保存到 `work/raw_media<ext>` 与 `work/cover.jpg`。
   - **纯音频语义**：该适配器产出的单集**恒为** `has_video=False`；`force_no_video` 对其无额外影响。
3. **`YtdlpSource` (`ytdlp_source.py`)**：
   - **触发条件**：所有其余 `http://` 或 `https://` 链接（含 YouTube 视频、Apple Podcasts 单集页、Buzzsprout / Libsyn / Substack 页面、音频直链）。

   - **自适应格式铁律**：`format` 必须来自配置，`force_no_video=True` 时使用纯音频降级串：

     ```python
     fmt = cfg.ingest.ytdlp_format_audio_only if force_no_video else cfg.ingest.ytdlp_format
     ydl_opts = {
         "format": fmt,
         "outtmpl": str(work_dir / "raw_media.%(ext)s"),
         "writethumbnail": True,
         "writeinfojson": True,
         "noplaylist": True,
         "quiet": True,
         "no_warnings": True,
     }
     ```

   - **探测视频轨**：下载完成后，扫描 `work/raw_media.*`（排除 `.info.json` 与图片后缀），使用 `ffprobe` 检查是否存在真实视频流（排除仅 1 帧的 ID3 封面流：`avg_frame_rate != "0/0"` 且 `codec_name not in {"mjpeg", "png", "webp"}`），据此准确写入 `meta.has_video`。若生成了 `.webp` 缩略图，用 `ffmpeg` 转为 `work/cover.jpg`。
   - **`--no-video` 语义（F10）**：`force_no_video=True` 时 ① `format` 降级为 `cfg.ingest.ytdlp_format_audio_only`；② 仍执行 `ffprobe` 探测，但 `meta.has_video` 强制为 `False`；③ `meta.render_video = False`，Stage 6 跳过 MP4 渲染（MP3 / 字幕 / Markdown 照常产出；封面图仅用于 MP3 ID3 与 RSS `itunes:image`）。

---

## 6. 七阶段流水线详细实现规格

### Stage 1: `s1_ingest.py` — 多源素材拉取与标准化

- 按 `LocalSource` -> `PodcastRssSource` -> `YtdlpSource` 顺序匹配适配器拉取原始媒体与元数据，`force_no_video` 贯穿到 `fetch()`。
- 使用 `ffmpeg` 从 `meta.raw_media_path` 统一抽离：
  - `work/audio_16k_mono.wav`（`16000 Hz`, 单声道 `pcm_s16le`）
  - `work/audio_44k_stereo.wav`（`44100 Hz`, 立体声 `pcm_s16le`）
- 计算并写入 `meta.render_video`（`has_video and cfg.mastering.render_video and not force_no_video`）。
- 原子写入 `meta.json`；重跑时若 `meta.json` 与两份 WAV 均存在则跳过。

### Stage 2: `s2_asr_diarize.py` — 人声分离 + 转写 + 说话人分离

**2.1 人声分离（独立子进程，F7）**

```python
cmd = [
    sys.executable, "-m", "demucs", "--two-stems=vocals",
    "-n", cfg.separation.demucs_model,
    "-d", device,                      # 先 "mps"，RuntimeError/非零退出则重试 "cpu"
    "-o", str(work / "demucs"),
    str(work / "audio_44k_stereo.wav"),
]
```

- **禁止**使用裸 `python -m demucs`（会命中错误解释器）。必须 `sys.executable`。
- 产物 `demucs/<model>/audio_44k_stereo/{vocals,no_vocals}.wav` 映射为 `work/audio_vocals.wav`、`work/audio_bg.wav`，再由 `audio_vocals.wav` 转出 `work/audio_vocals_16k.wav`（16k 单声道）。
- `separation.enabled == false` 时**完全不跑 Demucs**：不产出 `audio_bg.wav`，Stage 6 不混背景（见 2.4 与 Stage 6 的“无背景分支”说明）。

**2.2 转写**

- **输入音频（F11）**：`separation.enabled == true` → `work/audio_vocals_16k.wav`；`false` → `work/audio_16k_mono.wav`。
- 调用参数（`mlx_whisper.transcribe` **没有** `vad_filter` 参数，静音判定用 whisper 原生阈值）：

  ```python
  result = mlx_whisper.transcribe(
      str(asr_input),
      path_or_hf_repo=cfg.asr.whisper_model,
      language=cfg.asr.language,
      word_timestamps=True,
      condition_on_previous_text=False,          # 必传，防长访谈连锁幻觉
      initial_prompt=build_initial_prompt(cfg, glossary),   # 见 2.2.1
      no_speech_threshold=cfg.asr.drop_no_speech_prob,
      logprob_threshold=cfg.asr.drop_avg_logprob,
      verbose=None,
  )
  ```

  `asr.vad_min_silence_ms` 用于 Stage 2 自研能量 VAD：超长段（> `segmenting.hard_max_turn_sec`）在低能量点（< -40 dBFS）附近切开，供后续声纹提取。

**2.2.1 `initial_prompt` 构造**：`asr.initial_prompt_mode == "glossary"` 时，取 `global_glossary.yaml` 的 `keep_english` 列表，用 `", ".join(...)`, 截断到 `asr.initial_prompt_max_tokens`（按 `tiktoken` 不可用时用 `len(text.split())` 近似），组装为 `"术语: LLM, PMF, Agent, ..."`；`off` 时为 `None`。

**2.2.2 低质量段过滤**：丢弃 `no_speech_prob > cfg.asr.drop_no_speech_prob` 或 `avg_logprob < cfg.asr.drop_avg_logprob` 的段；丢弃后若相邻段间隔 < `segmenting.split_gap_sec` 则留给 Stage 4 合并（Stage 2 不改时间戳）。

**2.2.3 释放**：转写完成立即 `del model; release_memory()`（`mlx_whisper` 内部持有模型时用 `gc.collect()` + 缓存清理）。

**2.3 说话人分离（两条引擎路径，统一输出 SPEAKER_XX；SPEC 0.2.1 校准）**

- **引擎选择**（`diarization.engine`）：
  - `pyannote`：仅当存在 `HF_TOKEN`（gated 仓库需要）时可用，走 `pyannote/speaker-diarization-3.1` 官方管线；`device=auto` 先试 MPS，失败回退 CPU。
  - `embedding`：**无需 HF_TOKEN**。VAD 切好的 turn → 2s 短窗声纹嵌入（`pyannote/wespeaker-voxceleb-resnet34-LM`，本地文件缓存加载）→ 全局聚类 → 逐 turn 标签。
  - `auto`（默认）：有 `HF_TOKEN` 走 pyannote，否则走 embedding；pyannote 运行期异常同样回退 embedding 并记 WARN。
- **分块**：按 `diarization.chunk_sec` 切块（块间重叠 `chunk_overlap_sec`），每块只负责**提取**本块内 turn 的声纹向量，缓存到 `work/diarize_chunks/<i>.json`（`{"turns": [...], "embeddings": [[...]]}`，原子写；缺 `embeddings` 的旧缓存自动重算）。重跑时已存在的块直接复用 → 断点续跑；每块结束 `release_memory()`。
- **声纹窗口（关键）**：每个 turn 取**居中 2s 窗口**（`diarization.embed_window_sec`）算嵌入并 L2 归一化；实测整段（4–8s）平均会把不同说话人的向量拉近，聚类退化成 15/1。
- **全局聚类**：所有块的向量合并后做 `sklearn.cluster.KMeans(n_clusters=num_speakers, n_init=10)`（单位向量下 cosine ≈ 欧氏；比层次聚类稳定），簇数上限 `n // 2`（每类至少 2 个样本，否则退化为单说话人）。标签按**首次出现顺序**映射：最先开口者为 `SPEAKER_00`（1v1 访谈里通常是主持人），其余依序编号。
- 过滤 `duration < diarization.min_turn_sec` 的 turn；重叠区去重保留 `start` 更早者，同说话人相邻 turn 合并。

**2.4 段归属（纯函数 `assign_speakers_to_segments`）**

```python
def assign_speakers_to_segments(whisper_segments, diarization_turns) -> list[RawSegment]:
    """对每个 whisper 段取与之时间交集最大的 diarization turn 的 speaker；
    无任何交集时继承前一个段的 speaker（首段无前驱则继承其后第一个有归属的段）。"""
```

- 输出 `work/diarized_en.json`（`DiarizedTranscript`），`speakers` 去重升序。

### Stage 3: `s3_ref_mining.py` — 黄金参考音色自动挖掘

- 参考音源（F11）：`separation.enabled == true` → `work/audio_vocals.wav`；`false` → `work/audio_16k_mono.wav`。
- 对每个说话人，滑动拼接**无重叠、连续（间隔 < `ref_mining.max_internal_gap_sec`）**、时长 `ref_mining.min_duration_sec–max_duration_sec`、峰值 < `ref_mining.max_peak_db` dBFS、RMS > `ref_mining.min_rms_db` dBFS、词数 `ref_mining.min_words–max_words` 的片段，按公式打分：

  $$\text{Score} = 1.0 - \frac{|d - \text{target}|}{\text{tolerance}} + 0.3 \cdot \text{speech\_density} - 0.5 \cdot \text{silence\_ratio}$$

  （`target = ref_mining.target_duration_sec`，`tolerance = ref_mining.duration_tolerance_sec`）
- 兜底 1：范围扩到 `ref_mining.fallback_min_duration_sec–fallback_max_duration_sec`，RMS 下限放宽到 `ref_mining.hard_min_rms_db`，仍按上式打分。
- 兜底 2：兜底 1 仍无候选 → 取该说话人最长可用片段（时长 ≥ 1.0s），并在 `SpeakerRef.qc_flags` 中加 `["ref_fallback"]`，同时记 WARN。
- 导出 24kHz 单声道 `work/speaker_refs/<SPEAKER_ID>.wav`，原子写入 `work/speaker_refs.json`；`ref_text` 必须为纯文本字符串（拼接参与 turn 的 `text`，用于 Qwen3-TTS 克隆）；`ref_segment_ids` 记录参与拼接的 `RawSegment.id` 列表。

### Stage 4: `s4_translate.py` — 两阶段语义翻译与时长预算

**4.1 意群合并**：遇说话人切换、间隔 > `segmenting.split_gap_sec`、合并后 > `segmenting.max_turn_sec` 且句末为 `.?!`、或硬上限 > `segmenting.hard_max_turn_sec` 时切分。

**4.2 字数预算**：

$$\text{max\_zh\_chars} = \max(4, \lfloor (end - start) \times \text{llm.zh\_chars\_per\_sec} \rfloor)$$

**4.3 Pass 1（全局建档）**：读取 `prompts/pass1_profile.md`。输入必须包含：

- 节目元数据（`title_en`、`channel_name`、`duration_sec`、`description_en`）；
- **`original_chapters`**（可为空数组，禁止省略该键）与**采样对话时间轴**（`[{turn_id, start, speaker, text_en}]`）；
- 采样规则：前 3 个 turn + 从剩余 turn 等距抽样，最多 `llm.pass1_sample_max_turns` 条且总字符 ≤ `llm.pass1_sample_max_chars`（超限则先丢弃最长样本）；
- 术语表（`keep_english` + `preferred_translations`）。

**4.4 Pass 2（批翻译）**：读取 `prompts/pass2_translate.md`。每批 `llm.batch_turns` 个 turn，附带前 `llm.context_turns` 句只读上文（`readonly_context`），严格返回 JSON 对象。批解析失败重试 `llm.max_retries` 次，最后降级逐条单条翻译。

**4.5 字数额度闭环（F8，程序化校验，禁止只靠 Prompt）**

- `utils/text_budget.py` 提供纯函数：

  ```python
  ZH_PUNCT = set("，。、；：？！“”‘’（）《》…—·「」『』,.;:?!\"'()[]{}<>-")

  def count_zh_budget(text: str, chars_per_han: float, chars_per_en_word: float) -> float:
      """汉字数 * chars_per_han + 英文单词数 * chars_per_en_word，标点与空白不计。"""

  def trim_to_budget(text: str, limit: int, chars_per_han: float, chars_per_en_word: float) -> str:
      """按 、，；： 从句级从尾部裁剪至预算内；单句仍超限时按字符硬切并补句号。"""
  ```

- 逐 turn 校验流程：
  1. `count_zh_budget(text_zh) <= max_zh_chars` → 通过。
  2. 超限 → 带反馈重试至多 `llm.budget_retry` 次，反馈文案必须含差额：`当前 {n} 字，上限 {max_zh_chars} 字，请删减约 {n - max} 字`；成功后 `qc_flags += ["budget_retried"]`。
  3. 仍超限 → `trim_to_budget()` 确定性裁剪到限内，`qc_flags += ["trimmed"]`，记 WARN。
- LLM 漏返回某 turn：单条重试 1 次；仍失败 → `text_zh = text_en` 的占位短句（≥ 4 字，保证可合成），`qc_flags += ["llm_missing"]`，记 WARN，**不阻塞流水线**。

**4.6 正则化与落盘**：经 `utils/text_norm.py` 生成 `tts_text`（与 `text_zh` 分开存储；`spell_out_acronyms` 中的缩写转为逐字母读法，去除 Markdown/括号注释/多余空白，**不得包含换行**）。原子写入 `work/translated_zh.json`。

### Stage 5: `s5_tts.py` — 本地跨语种克隆合成 + 自动质检自愈

**5.1 Qwen3-TTS Base 调用铁律（F2）**

```python
# 严禁传 voice 参数；ref_text 必须是精确参考文本字符串，严禁传文件路径
# 严禁传 speed= 参数（mlx-audio 的 adjust_speed 是重采样，会变调）
mx.random.seed(seed)
parts, sample_rates, rtfs, peaks, tokens = [], [], [], [], []
for result in model.generate(
    text=tts_text,
    ref_audio=str(ref_audio_path),
    ref_text=ref_text,
    lang_code=cfg.tts.lang_code,                        # "Chinese"，必须显式传
    max_tokens=int(max(120, target_duration * 12.5 * 2.2)),
):
    parts.append(np.asarray(result.audio))
    sample_rates.append(getattr(result, "sample_rate", None))
    rtfs.append(getattr(result, "real_time_factor", None))
    peaks.append(getattr(result, "peak_memory_usage", None))
    tokens.append(getattr(result, "token_count", None))

audio = np.concatenate(parts) if len(parts) > 1 else parts[0]
sr = next((s for s in sample_rates if s), None) or model.sample_rate or cfg.tts.sample_rate
sf.write(str(out_wav_path), audio, samplerate=sr, subtype="PCM_16")
```

- 落盘方式必须如上：**按顺序拼接 `result.audio` 后用 `soundfile.write` 显式指定采样率**；禁止依赖引擎内部写文件。
- 调用完毕后 `del model; release_memory()`（阶段结束时统一 `unload()`）。

**5.2 质检门禁（阈值全部来自 `tts.*`）**

| 检查 | 判据 |
| :--- | :--- |
| 空音 | 整句 RMS < `tts.silence_rms_db` |
| 有效语音过短 | 去静音后有效时长 < `tts.min_effective_speech_sec` |
| 句内超长静音 | 存在 > `tts.max_internal_silence_sec` 的静音段 |
| 时长偏离（仅告警） | 超出 `tts.duration_deviation_tolerance` / `tts.duration_undershoot_tolerance` |

**5.3 自愈与压缩触发**

- 质检失败 → 换 `seed`（`42 + attempt`）重试至 `tts.max_retries_per_segment` 次，`qc_flags += ["speed_retry"]`。
- **压缩由对齐计划决定，不设第二套标准**：Stage 6 的 `compute_alignment_plan` 在 Stage 5 首轮合成后先跑一次预演（仅用已合成 turn 的长度），对判定 `needs_compress == True` 的 turn，调用 `prompts/compress_turn.md` 精简压字后重跑 1 次，`qc_flags += ["compress_llm"]`、`compressed_by_llm = True`。`tts.duration_deviation_tolerance` 只用于早期 WARN 日志。
- 每 `tts.cache_clear_interval` 句调用一次 `release_memory()`。

**5.4 清单双写（F9，避免 3 小时单集 O(n²) 写放大）**

- `work/tts_manifest.jsonl`：每句完成即追加一行 JSON 并 `flush()`，为**恢复时的唯一真相来源**。
- `work/tts_manifest.json`：每 25 条与阶段结束时，用 JSONL 全量重建后原子写入（`TTSManifest` 快照，仅供外部查看与测试断言）。
- 断点续跑：启动时读取 JSONL，已 `qc_status in {"pass","compressed"}` 且 WAV 文件存在的 `turn_id` 直接跳过重合成；JSONL 末尾若存在半行（无换行结尾）则截断丢弃。

**5.5 QC 与 metrics**：每次合成记录 `result.real_time_factor`、`peak_memory_usage`、`token_count`，阶段结束时聚合为 `rtf_avg` / `peak_mem_mb` 写入 `stage_runs.metrics_json`。

**5.6 `dub probe-tts`（试听保险）**：对每位说话人各渲染 3 句（取该说话人 `text_zh` 最长的 3 个 turn）到 `work/probe/<SPEAKER_ID>_<turn_id>.wav`，不做质检门禁、不进 `tts_manifest.jsonl`，供人工在跑全量 TTS 前确认跨语种克隆声色。

### Stage 6: `s6_mastering.py` — 统一音画时间轴、混音与双语字幕封装

**6.1 三级对齐（纯函数 `compute_alignment_plan`，输入 `TranslatedTurn` 列表 + 实际合成时长，输出 `AlignmentPlan`）**

```python
prev_end = 0.0
for turn in turns_sorted_by_start:
    place_start = max(turn.start, prev_end + cfg.mastering.turn_gap_sec)   # ① 至少 80ms 间隔
    avail = turn.end - place_start
    d = actual_duration[turn.turn_id]
    borrowed, needs_compress, speed = 0.0, False, 1.0
    if d > avail:
        deficit = d - avail
        borrowed = min(deficit, cfg.mastering.max_silence_borrow_sec)      # ② 向后借静音 <= 0.40s
        avail_eff = avail + borrowed
        if d > avail_eff:
            speed_raw = d / avail_eff
            if speed_raw > cfg.mastering.max_speed_ratio:                  # ③ > 1.25 回退 Stage 5 压缩
                needs_compress, speed = True, cfg.mastering.max_speed_ratio
            else:
                speed = speed_raw
    else:
        speed = 1.0                                                        # 比窗口短 -> 保持原速，余下留静音
    prev_end = place_start + d / speed
# 全局漂移校正：只对“超时”方向加速；比原轴更短是合法的（余量留静音）
drift = prev_end - last_turn.end
g = 1.0 if abs(drift) <= cfg.mastering.drift_warn_sec or prev_end <= last_turn.end \
    else min(prev_end / last_turn.end, cfg.mastering.drift_global_speed_cap)
# 应用 g 后重算一遍（同一次扫描），逐 item speed 仍 clamp 到 [min_speed_ratio, max_speed_ratio]
```

- `|drift| > mastering.drift_warn_sec` 时记 WARN 并把 `drift_sec` 写入 metrics。
- 变速实现：优先 `pyrubberband`（保音调）；`rubberband` CLI 缺失时降级 `ffmpeg atempo`（`0.5–2.0` 区间内单级即可）。

**6.2 播客音频导出**

- `separation.enabled == true`：`audio_bg.wav` 以 `mastering.bg_duck_db` 压低后与配音轨回混。
- `separation.enabled == false`（F11）：**不混背景**（避免把原英文人声混回成品），成品仅含配音轨。
- 两遍 `loudnorm` 保证响度准确：
  1. 测量：`ffmpeg -i mix.wav -af loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json -f null -`，解析 stderr 末尾 JSON 的 `input_i` / `input_tp` / `input_lra` / `input_thresh` / `target_offset`；
  2. 应用：`-af loudnorm=I=-16:TP=-1.5:LRA=11:measured_I=<...>:measured_TP=<...>:measured_LRA=<...>:measured_thresh=<...>:offset=<...>:linear=true`。
  （`I/TP/LRA` 取自 `mastering.target_lufs` / `true_peak_db` / `loudness_range`）
- 导出 `dist/episode_zh.mp3`（`-c:a libmp3lame -b:a <mp3_bitrate>`），写入 ID3 封面（`work/cover.jpg`）与章节（`chapters_zh` → `mutagen.id3.CHAP`）。

**6.3 字幕（三份 SRT + 一份 ASS）**

- `dist/subtitles_bilingual.srt`：每条两行（第 1 行中文，第 2 行英文），用于发行与校对。
- `dist/subtitles_zh.srt`、`dist/subtitles_en.srt`：单语版本。
- `work/subtitles_bilingual.ass`：烧录用，`Style` 使用 `mastering.subtitle_font`（`PingFang SC`），时间轴来自 `AlignmentPlan` 的 `place_start` 与实际时长。
  - 中文行**均分折行**（`ceil(len/limit)` 行，避免末行只剩 1 字）；英文行按 `subtitle_max_en_chars_per_line` 折行。
  - 版面：`ZH` 字号 56 / `MarginV=150`，`EN` 字号 38 / `MarginV=45`，两级分开排列，避免中英多行互相压字（实测 1080p 下 2 行中文 + 2 行英文不重叠）。

**6.4 视频封装（`render_video == False` 时整体跳过）**

- **分支 A（`meta.has_video == True`）**：
  - 视频时长 := 配音音频时长（F5）。
  - `video_dur > audio_dur`：加 `-t <audio_dur>` 截断视频并记 WARN。
  - `video_dur < audio_dur`：视频滤镜追加 `tpad=stop_mode=clone:stop_duration=<audio_dur - video_dur>` 冻帧补齐。
  - 命令骨架（硬烧双语字幕、音频转 AAC）：

    ```bash
    ffmpeg -y -i work/raw_media.mp4 -i dist/episode_zh.mp3 \
      -map 0:v:0 -map 1:a:0 \
      -vf "ass=work/subtitles_bilingual.ass,format=yuv420p[,tpad=stop_mode=clone:stop_duration=<diff>]" \
      -c:v h264_videotoolbox -b:v 3500k \
      -c:a aac -b:a 192k \
      -t <audio_dur> -shortest -movflags +faststart dist/episode_zh.mp4
    ```

  - **禁止** `-c:a copy`（把 MP3 直接塞进 MP4，播放器/平台兼容性差）。
- **分支 B（`meta.has_video == False`，纯音频播客兜底）**：
  - 准备底图 `work/video_bg_1080p.png`：有封面 → `scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=<cover_canvas_color>`；无封面 → `color=c=<cover_canvas_color>:s=1920x1080:d=1` 生成纯深色底图。
  - 命令骨架：

    ```bash
    ffmpeg -y -loop 1 -framerate 5 -i work/video_bg_1080p.png -i dist/episode_zh.mp3 \
      -vf "ass=work/subtitles_bilingual.ass,format=yuv420p" \
      -c:v h264_videotoolbox -b:v 3500k -r 5 \
      -c:a aac -b:a 192k \
      -t <audio_dur> -shortest -movflags +faststart dist/episode_zh.mp4
    ```

  - 帧率必须取 `mastering.audio_only_video_fps`（默认 `5`）。**禁止** `-framerate 1`：1fps 下字幕事件只能落在整秒，硬字幕会抖动 ±1s。

**6.5 metrics**：`drift_sec`、`turns`、`elapsed_sec`、`device` 写入 `stage_runs.metrics_json`。

### Stage 7: `s7_archive_pub.py` — 本地归档与小宇宙 RSS 自动上线

- 总是生成 `dist/transcript.md`（Obsidian YAML Frontmatter：`episode_id`、`title_en`、`title_zh`、`source_uri`、`channel_name`、`duration_sec`、`upload_date`、tags）与 `dist/shownotes.md`（`summary_zh` + `shownotes_md` + `disclaimer_footer`）。
- `publisher.enabled == true` 时通过 `boto3` 上传 MP3、MP4（若存在）、封面与 `feed.xml`：
  - **幂等**：本地记录每个 key 的 `etag` 与 `size`（存 `work/s3_state.json`），与本地文件一致则跳过上传，记入返回值的 `skipped` 列表。
  - **`feed.xml` 字段清单**（必须逐项存在）：
    - 根：`<rss version="2.0">`，命名空间 `xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd"`、`xmlns:atom="http://www.w3.org/2005/Atom"`、`xmlns:content="http://purl.org/rss/1.0/modules/content/"`；
    - `<channel>`：`<title>`、`<link>`、`<description>`、`<language>`、`<atom:link href="<public_base_url>/feed.xml" rel="self" type="application/rss+xml"/>`、`<itunes:author>`、`<itunes:owner><itunes:name/><itunes:email/></itunes:owner>`、`<itunes:image href="<cover_url>"/>`、`<itunes:category text="Technology"/>`、`<itunes:explicit>false</itunes:explicit>`；
    - `<item>`：`<title>`、`<description>`（含 `disclaimer_footer`）、`<link>`、`<guid isPermaLink="false"><episode_id></guid>`、`<pubDate>`（RFC 2822，用 stdlib `email.utils.format_datetime(dt)` 生成，禁止新增依赖）、`<itunes:duration>`（`HH:MM:SS`）、`<itunes:image href>`、`<enclosure url="..." length="<精确字节数>" type="audio/mpeg"/>`、`<itunes:explicit>false</itunes:explicit>`。
  - 成功后 `episodes.publish_status = 'published'`、`published_at = now(UTC)`；失败置 `'failed'` 并保留 `error_message`。
- 返回 `{"uploaded": [...], "skipped": [...], "feed_url": "..."}`。

---

## 7. CLI 命令接口规范 (`src/podcast_dub/cli.py`)

| 命令 | 行为说明 |
| :--- | :--- |
| `dub doctor [--deep]` | 运行 Apple Silicon 环境自检（详见 10.2 节）。`--deep` 额外真实加载 pyannote 与 TTS 模型各一次（耗时长、需要 HF Token，**不进 CI**）。 |
| `dub add <uri> [--latest N] [--match <kw>] [--no-video] [--force] [--section a-b] [--json]` | 自动识别本地文件、播客 RSS Feed 或单集 URL；支持从 RSS 批量发现最新 `N` 条（默认 `1`）或按关键词过滤后写入 SQLite。`source_uri` 已存在时打印既有 `episode_id` 并跳过（`--force` 可强制重新入队，仅重置该条）。`--no-video` 语义见 5.2 节 F10；`--section a-b` 只下载片段（yt-dlp `download_ranges`，单位秒）。`--json` 输出解析列表 `[{episode_id, added, reason, source_uri, title_en, status, workspace_path}]`：重复入队时 `added=false, reason="duplicate"` 并带上既有 `episode_id`，因此**每次 `dub add` 都能拿到可用于后续 `status/run/retry/rm` 的 id**（人类输出末尾也会打印 `下一步：dub status <id>`）。 |
| `dub list [--status <s>] [--json]` | 使用 `rich` 表格展示任务的 ID、标题、状态、当前阶段、时长、`render_video` 与 `publish_status`。`--status` 只取 `pending`/`running`/`completed`/`failed` 之一（其他值退出码 `2`）。终端宽度 < 128 列时自动切换为「`episode_id` + 状态/阶段/时长」的紧凑行式视图，保证 `episode_id` 始终完整可复制；`--json` 输出纯 JSON（不经 rich 折行）。 |
| `dub run [--id <episode_id>] [--until <s1..s7>] [--jobs 1] [--no-video] [--section a-b] [--no-caffeinate]` | 串行消费指定任务或所有 `pending` 任务；自动跳过已完成阶段；每 `pipeline.heartbeat_sec` 秒写一次 `work/progress.json`。`--jobs` 仅接受 `1`（>1 直接报错退出码 `2`）。 |
| `dub status <episode_id>` | 打印 `work/progress.json` 内容（阶段、进度、ETA）与最近若干条 `stage_runs` 的 `metrics_json` 摘要。 |
| `dub probe-tts --id <episode_id> [--turns-per-speaker 3]` | 对每位说话人渲染试听样音到 `work/probe/`（见 5.6 节 Stage 5），不写清单、不做质检门禁。 |
| `dub retry <episode_id> [--from <s1..s7>] [--until <s1..s7>]` | **同时清理**该阶段及之后的所有产物文件（`stages/base.py::clean_from`），再重新执行；`--until` 可只跑到指定阶段。 |
| `dub publish <episode_id>` | 单独重新触发 Stage 7（修改 `shownotes.md` 后重推 RSS）。 |
| `dub rm <episode_id> [--yes] [--keep-files] [--force]` | 删除任务：先删 `stage_runs` 与 `episodes` 行，再删 workspace 目录并报告释放空间。`status=running` 时默认拒绝（需 `--force`）；`workspace_path` 解析后若越出 `workspace_dir` 一律拒绝（退出码 `2`）；`--keep-files` 只删记录；无 `--yes` 时交互确认。 |
| `dub clean-work <episode_id>` | 安全清理 `work/` 下的大体积中间 WAV（仅允许对 `completed` 任务执行；保留 `meta.json`、`tts_manifest.jsonl`、`progress.json`）。 |

---

## 8. 异常、日志与期望耗时

### 8.1 日志规范

- 全局使用 Python `logging` + `rich.logging.RichHandler`，同时写入 `workspace/<episode_id>/pipeline.log`。
- 外部子进程失败必须记录 `stderr` 最后 30 行并写入 `stage_runs.error_message`。
- 批量 `dub run` 时单任务失败不得中断队列；指定单任务模式失败返回退出码 `1`。
- 心跳日志格式固定：`[{stage}] {done}/{total} ({pct:.1f}%) eta={eta}s`。

### 8.2 期望耗时表（M 系列芯片，1 小时单集，参考基线）

| 阶段 | 期望耗时 | 备注 |
| :--- | :--- | :--- |
| S1 ingest + 音频标准化 | 2–5 min | 依赖网络；本地文件更快 |
| S2 Demucs 人声分离 | 8–15 min | MPS；CPU 回退约 3x |
| S2 Whisper 转写 | 6–12 min | `large-v3-turbo` |
| S2 Pyannote 说话人分离 | 10–20 min | MPS；CPU 约 4x |
| S3 参考音挖掘 | < 1 min | 纯 numpy |
| S4 两阶段翻译 | 3–8 min | 依赖 LLM 网络与限速 |
| S5 TTS 合成 + 质检 | **实测 M3 Pro 18GB：约 25–40s/句**（模型内部 `real_time_factor` 仅 0.05–0.24，固定开销在 mlx-audio 的每次调用上）；1 小时单集约 2.5–4 小时 | RTF 与 `peak_mem_mb` 写入 metrics；Phase 2 优化方向见下 |
| S6 对齐 + 混音 + 视频 | 5–15 min | 视频分支 A 显著更久 |
| S7 归档 + 上传 | < 2 min | 本地上传受带宽限制 |

判据：某阶段墙钟超过上表上限 3 倍且 `progress.json.done` 长时间不变 → 视为疑似卡死，日志提示用户用 `dub status` 检查。

> **S5 性能现状（实测，必须如实告知用户）**：`mlx-audio` 的 Qwen3-TTS 在 M3 Pro 18GB 上每次 `generate()` 调用约 22–40 秒（与文本长度、seed 无关，纯冷/热调用都相近；模型自报 RTF 0.05–0.24，说明开销在库内部而非我们的调用方式）。因此 1–3 小时单集的 S5 实际需要数小时。Phase 2 的优化清单（不在 MVP 范围）：① 按文本长度分桶批处理以复用编译图；② 改用 `stream=True` + 固定 `streaming_context_size`；③ 试 `Qwen3-TTS-12Hz-0.6B` 换取更小的图与更短编译时间；④ 长单集支持 `--until s4` 先出字幕稿、TTS 夜间跑。

---

## 9. LLM Prompt 模板规范（直接写入 `prompts/` 目录）

> **实现要求**：代码通过 `Path(cfg.prompts_dir) / "<filename>"` 读取以下模板，禁止把长 Prompt 硬编码在 Python 代码里。LLM 客户端必须开启 `response_format={"type": "json_object"}`（若目标接口支持）并剥离可能存在的 ` ```json ... ``` ` 包裹。

### 9.1 `prompts/pass1_profile.md`（Stage 4 Pass 1：全局建档）

```markdown
你是一位资深中文科技与商业播客制作人，擅长将英文深度 1v1 访谈转化为高质量中文播客节目元数据。

请阅读用户提供的节目原始英文信息、原始章节列表、采样对话时间轴、全局术语表，严格输出一个合法的 JSON 对象，不要包含任何额外的解释或 Markdown 文本。

### 输入字段说明
- `metadata`：节目标题、频道、时长、原始简介。
- `original_chapters`：原节目章节（数组，可能为空数组 `[]`）。
- `sampled_turns`：采样对话时间轴，每项含 `turn_id`、`start`、`speaker`、`text_en`。

### 输出 JSON 结构要求
{
  "title_zh": "吸引小宇宙听众的中文标题（20-35字，准确提炼核心嘉宾与最具信息量的观点，禁止标题党）",
  "summary_zh": "150-250字的中文导读，概括嘉宾背景、核心议题与最大亮点",
  "shownotes_md": "Markdown 格式的小宇宙 Shownotes，包含：1) 一段核心介绍；2) 4-6条带粗体小标题的核心观点提炼；3) 章节时间戳列表（格式：00:00:00 章节名）",
  "speaker_roles": {
    "SPEAKER_00": "主持人 <姓名或称呼>",
    "SPEAKER_01": "嘉宾 <姓名或称呼>"
  },
  "episode_glossary": {
    "英文术语或人名": "中文译法或原样保留的英文"
  },
  "chapters_zh": [
    {"start_sec": 0.0, "end_sec": 300.0, "title": "中文章节标题"}
  ]
}

### 约束规则
1. `speaker_roles` 必须覆盖输入中出现的所有 `SPEAKER_XX` 键名。
2. `episode_glossary` 仅列出本期新出现的关键专有名词、公司名、技术术语；遵循自然中英混读习惯（高频科技词如 LLM、PMF、Agent、Scaling Law 保持英文）。
3. 若 `original_chapters` 非空：`chapters_zh` 必须一一对应翻译，`start_sec`/`end_sec` 原样保留。
4. 若 `original_chapters` 为空数组：根据 `sampled_turns` 的时间轴划分 **6–10** 个章节；每个 `start_sec` 必须等于某个 `turn_id` 的 `start`（落在合法 turn 边界），`start_sec` 严格单调递增，首章 `start_sec` 为 0，末章 `end_sec` 等于节目总时长。
5. 所有时间值单位为秒，保留一位小数。
```

### 9.2 `prompts/pass2_translate.md`（Stage 4 Pass 2：批翻译与控字数）

```markdown
你是一位顶级的中文科技/商业播客配音编剧。你的任务是将英文 1v1 访谈字幕翻译为**适合中文配音朗读、自然中英混读、且严格贴合原说话时长**的中文对谈口语。

### 核心翻译原则
1. **自然对谈口语（最高优先级）**：像两位聪明的中文科技从业者在播客里聊天，沉稳、流畅、有呼吸感。严禁播音腔、书面翻译腔和机械直译。
2. **自然中英夹杂**：严格遵守输入提供的 `glossary` 术语表。高频英文术语（如 LLM、PMF、Agent、Scaling Law、ARR、GPU、OpenAI 等）直接保留英文，不要强行翻成生硬中文；其余内容用自然中文意译。
3. **硬性字数预算（绝对红线）**：每条输入都有 `max_zh_chars` 字段。你的中文译文有效字数**必须小于等于 `max_zh_chars`**（计算规则：1个汉字=1字，1个英文单词=1.5字，标点不计）。
   - 为满足字数上限，请果断删掉英文口语废话（如 "you know", "sort of", "I mean", "kind of", "like"），合并重复表达，但**绝不能丢失核心观点与逻辑转折**。
4. **上下文连贯**：参考 `readonly_context` 保持代词指代、人称与情绪一致，但**只翻译 `turns_to_translate` 中的条目**。
5. **标点服务于朗读**：适当使用逗号、问号、感叹号表达停顿与语气；不要输出括号注释（如 `(笑)`）、Markdown 符号（`*`、`#`）、换行或引号套引号。

### 输出格式要求
严格输出一个 JSON 对象，格式如下，不得漏掉、合并或修改任何 `turn_id`：
{
  "translations": [
    {"turn_id": 101, "text_zh": "中文混读译文"},
    {"turn_id": 102, "text_zh": "中文混读译文"}
  ]
}
```

### 9.3 `prompts/compress_turn.md`（Stage 5：单句超时长精简自愈）

```markdown
你是中文播客配音精简专家。以下这句中文配音在合成音频后时长超出了原视频时间窗，需要压缩字数。

### 输入
- `text_zh`：原中文译文
- `target_max_chars`：精简后的字数上限
- `current_duration` / `target_duration`：当前合成时长与时间窗长度（秒）

### 要求
1. 将输入的 `text_zh` 精简压缩约 25%–30% 的字数，且不超过 `target_max_chars`。
2. 必须保留核心事实、因果逻辑与关键英文专业术语（如 LLM、PMF、Agent 等）。
3. 保持自然流畅的口语表达，不能变成电报体或残缺病句。
4. 严格输出 JSON：`{"text_zh": "精简后的中文译文"}`，不要输出任何其他内容。
```

---

## 10. `pyproject.toml` 规范与 `dub doctor` 环境自检

### 10.1 `pyproject.toml` 完整定义

```toml
[project]
name = "podcast-dub"
version = "0.2.1"
description = "Fully automated open-source English-to-Chinese interview dubbing pipeline for Apple Silicon"
readme = "README.md"
requires-python = ">=3.11,<3.13"
dependencies = [
    "typer>=0.12.0",
    "rich>=13.7.0",
    "pydantic>=2.7.0",
    "pydantic-settings>=2.3.0",
    "pyyaml>=6.0.1",
    "python-dotenv>=1.0.1",
    "httpx>=0.27.0",
    "tenacity>=8.3.0",
    "openai>=1.35.0",
    "boto3>=1.34.0",
    "yt-dlp>=2024.8.0",
    "feedparser>=6.0.11",
    "numpy>=1.26.0,<2.2.0",
    "scikit-learn>=1.4.0",
    "soundfile>=0.12.1",
    "pyrubberband>=0.4.0",
    "mutagen>=1.47.0",
    "mlx>=0.18.0",
    "mlx-whisper>=0.4.0",
    "mlx-audio>=0.3.0",
    "demucs>=4.0.1",
    "pyannote.audio>=3.3.0",
    # pyannote.audio 3.x 依赖 torchaudio.AudioMetaData，2.9+ 已移除
    "torch>=2.3.0,<2.9",
    "torchaudio>=2.3.0,<2.9",
    "imageio-ffmpeg>=0.5.0",
]

[project.scripts]
dub = "podcast_dub.cli:app"

[dependency-groups]
dev = [
    "pytest>=8.2.0",
    "pytest-cov>=5.0.0",
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/podcast_dub"]

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["src"]
```

> **`mlx-audio` 版本下限说明（F1）**：Qwen3-TTS 转换与 `qwen3_tts` 模型类自 `0.3.0` 起提供，`0.2.x` 无该模型类；`mlx-audio>=0.3.0` 为硬下限。
> **`scikit-learn` 说明**：`pyannote.audio` 已将其作为传递依赖，此处显式声明是因为 Stage 2 全局聚类直接 `import sklearn`。

### 10.2 `dub doctor` 环境自检规格 (`src/podcast_dub/doctor.py`)

执行 `dub doctor` 时，依次执行以下检查并用 `rich.table.Table` 打印结果（状态分为 `PASS` / `WARN` / `FAIL` / `SKIP`），若有任意 `FAIL` 则返回非零退出码 `1`：

1. **平台与架构**：检查 `platform.system() == "Darwin"` 且 `platform.machine() == "arm64"`（非 arm64 标 `WARN`，提示 MLX 不可用）。
2. **`ffmpeg` 与滤镜/编码**：检查 `shutil.which("ffmpeg")`；`ffmpeg -encoders` 验证包含 `h264_videotoolbox`；`ffmpeg -filters` 验证包含 `loudnorm`、`subtitles`、`ass`。缺失 `ffmpeg` 标 `FAIL`；缺硬件编码或缺 `ass` 滤镜标 `FAIL`（无 `ass` 无法烧字幕）。
3. **`rubberband` CLI**：检查 `shutil.which("rubberband")`。缺失标 `WARN`（提示降级为 `ffmpeg atempo`，建议 `brew install rubberband`）。
4. **`yt_dlp` Python 模块**：`importlib.import_module("yt_dlp")`。缺失标 `FAIL`（不再检查 `shutil.which("yt-dlp")`，因为流水线只用 Python API）。
5. **核心 AI 与播客库导入**：依次 `importlib.import_module` 检查 `mlx.core`、`mlx_whisper`、`mlx_audio`、`demucs`、`pyannote.audio`、`sklearn`、`feedparser`。任意缺失标 `FAIL`。
6. **必需环境变量**：检查 `LLM_API_KEY` 与 `HF_TOKEN` 非空（绝不打印明文值，仅显示已设置/缺失）。缺失标 `FAIL`（附带 Pyannote Hugging Face 协议同意指引）。
7. **workspace 磁盘空间**：`shutil.disk_usage(cfg.workspace_dir)`，剩余 < `doctor.min_free_disk_gb` GB 标 `WARN`（3 小时单集峰值占用可达 10–15 GB）。
8. **配置合法性**：`1 <= mastering.audio_only_video_fps <= 30` 否则 `FAIL`；`min_speed_ratio < 1.0 < max_speed_ratio` 否则 `FAIL`；`diarization.num_speakers in {2,3}` 否则 `FAIL`。
9. **发布器凭证（条件检查）**：仅当 `settings.yaml` 中 `publisher.enabled == true` 时，检查 `S3_ACCESS_KEY_ID`、`S3_SECRET_ACCESS_KEY` 与 `public_base_url` 非空；否则显示 `SKIP (publisher disabled)`。
10. **`--deep` 附加检查**（默认关闭）：真实实例化 `pyannote/speaker-diarization-3.1` 与 `mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16`（仅 `load()` 后立即 `unload()`），确认权重可下载、`HF_TOKEN` 有效、显存可容纳。任何异常标 `FAIL` 并打印异常的末行。

---

## 11. 冻结常量表

> **铁律**：下表中的每个数值都**必须**从 `config/settings.yaml` 读取；Python 代码中出现对应字面量即视为违规。新增常量须先在本表与 4.1 节同时登记。

| # | 常量 | 值 | 配置键 | 使用阶段 |
| :--- | :--- | :--- | :--- | :--- |
| 1 | 段切分/合并静音间隔 | `0.8s` | `segmenting.split_gap_sec` | S4 |
| 2 | 意群合并目标上限 | `14.0s` | `segmenting.max_turn_sec` | S4 |
| 3 | 单 turn 硬上限 | `20.0s` | `segmenting.hard_max_turn_sec` | S4 |
| 4 | 汉字预算系数 | `1.0` | `llm.chars_per_zh_han` | S4 |
| 5 | 英文单词预算系数 | `1.5` | `llm.chars_per_zh_en_word` | S4 |
| 6 | 超预算反馈重试次数 | `1` | `llm.budget_retry` | S4 |
| 7 | Pass 1 采样上限 | `60` turn / `12000` 字符 | `llm.pass1_sample_max_turns` / `llm.pass1_sample_max_chars` | S4 |
| 8 | Pass 2 批次与上文 | `15` turn / `3` 句 | `llm.batch_turns` / `llm.context_turns` | S4 |
| 9 | 时长预算速率 | `4.4` 字/秒 | `llm.zh_chars_per_sec` | S4 |
| 10 | ASR VAD 最小静音 | `300ms` | `asr.vad_min_silence_ms` | S2 |
| 11 | 低质量段丢弃阈值 | `no_speech_prob > 0.6` / `avg_logprob < -1.0` | `asr.drop_no_speech_prob` / `asr.drop_avg_logprob` | S2 |
| 12 | diarization 分块 | `600s` 块 / `30s` 重叠 | `diarization.chunk_sec` / `diarization.chunk_overlap_sec` | S2 |
| 13 | diarization 最短 turn | `0.30s` | `diarization.min_turn_sec` | S2 |
| 14 | 参考音时长窗 | `10.0–15.0s`（兜底 `5.0–18.0s`） | `ref_mining.*_duration_sec` | S3 |
| 15 | 参考音音量门限 | RMS `> -35.0 dBFS`（兜底 `-48.0`）、峰值 `< -1.0 dBFS` | `ref_mining.min_rms_db` / `hard_min_rms_db` / `max_peak_db` | S3 |
| 16 | 参考音词数窗 | `18–45` | `ref_mining.min_words` / `max_words` | S3 |
| 17 | 空音 RMS 阈值 | `-45.0 dBFS` | `tts.silence_rms_db` | S5 |
| 18 | 有效语音最短 | `0.3s` | `tts.min_effective_speech_sec` | S5 |
| 19 | 句内静音上限 | `2.0s` | `tts.max_internal_silence_sec` | S5 |
| 20 | 时长偏离容忍 | `+40%` / `-50%` | `tts.duration_deviation_tolerance` / `duration_undershoot_tolerance` | S5（仅告警） |
| 21 | MLX 缓存清理间隔 | 每 `50` 句 | `tts.cache_clear_interval` | S5 |
| 22 | 相邻 turn 最小间隔 | `0.08s` | `mastering.turn_gap_sec` | S6 |
| 23 | 静音借用上限 | `0.40s` | `mastering.max_silence_borrow_sec` | S6 |
| 24 | 变速区间 | `0.90x–1.25x` | `mastering.min_speed_ratio` / `max_speed_ratio` | S6 |
| 25 | 全局 drift 校正上限 | `1.05x` | `mastering.drift_global_speed_cap` | S6 |
| 26 | drift 告警阈值 | `1.5s` | `mastering.drift_warn_sec` | S6 |
| 27 | 背景压低 | `-20.0 dB` | `mastering.bg_duck_db` | S6 |
| 28 | 响度目标 | `-16 LUFS` / TP `-1.5 dBTP` / LRA `11` | `mastering.target_lufs` / `true_peak_db` / `loudness_range` | S6 |
| 29 | 纯音频视频帧率 | `5 fps` | `mastering.audio_only_video_fps` | S6 |
| 30 | 中文字幕单行上限 | `18` 字 | `mastering.subtitle_max_zh_chars_per_line` | S6 |
| 31 | 心跳间隔 | `30s` | `pipeline.heartbeat_sec` | 全阶段 |
| 32 | 压缩比例（Prompt 内） | 精简 `25%–30%` | `prompts/compress_turn.md` 正文 | S5 |
| 33 | 声纹嵌入窗口 | `2.0s`（每 turn 1 个居中窗口） | `diarization.embed_window_sec` / `embed_windows_per_turn` | S2 |
| 34 | 每类最少样本数 | `2`（不足则退化为单说话人） | 由 `diarization.num_speakers` 与样本数推导 | S2 |
| 35 | 重试种子步长 | `+1/次` | `tts.seed` | S5 |
