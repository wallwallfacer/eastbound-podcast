# PodcastDub — 英文长访谈全自动中文译制流水线技术规格书 (SPEC) v0.4.0

> **给实现模型（Coding Agent）的阅读指令**：
> 本文档是单一事实来源（Single Source of Truth）。请严格遵守本文档定义的文件路径、Pydantic 数据结构、SQLite 表结构、接口签名、Prompt 模板与库调用方式。**禁止擅自引入未声明的外部服务、禁止修改数据契约字段名、禁止实现“非目标范围”内的功能。**
> 本文档中的一切阈值、系数、时长上限，**必须**从 `config/settings.yaml` 读取（键名见第 4.1 节与第 11 节冻结常量表），**禁止在 Python 代码里硬编码字面量**。

## 0. 修订记录

| 版本 | 日期 | 修订摘要 |
| :--- | :--- | :--- |
| 0.4.0 | 2026-12-08 | **全链路中文自然度升级**（洋腔/发抖/金属味/电报体四个听感缺陷的根因修复）：① **S2 智能分离门控** `separation.mode = auto\|always\|off`，底噪 < `clean_floor_db` 的干净棚录播客直接跳过 Demucs（消除声底发虚与英文串音残影），S6 另加 `mastering.bg_min_rms_db` 跳过低能量背景混音；② **S3 参考音清洗**：时长收紧到 6-10s、完整句边界加分/半句截断降权、um/uh/you know 口癖按比例扣分，并估算 `f0_median_hz` + `gender_guess` 供原生音色配对；③ **S4 软字数预算** `budget_mode=soft`（1.35 倍内放行，> 2 倍才裁剪，`min_zh_chars=14` 兜底）彻底消灭「人类时代终结。」式电报体，Prompt 换成口语化要求，`utils/text_norm.py` 新增年份/百分比/货币/小数/范围/中英空格/省略号的朗读正则化，合并窗口放宽到 18s/26s；④ **S5 多路线 TTS**：默认 `voice_mode=clone` + `clone_mode=xvector`（真实声纹克隆，只给 ref_audio 不给 ref_text；短句盲听 4/4 与整集试听均胜出，时长 0.961× 贴原节目），另备 `voice_mode=native` + `Qwen3-TTS-12Hz-1.7B-CustomVoice`（内置中文音色 Uncle_Fu/Dylan/Serena/Vivian + instruct 风格，支持批处理但语速 1.28× 长），显式采样参数 `temperature=0.7 / top_k=40 / top_p=0.85 / repetition_penalty=1.05`（旧路径走 ICL 时库内强制 1.5，直接破坏中文声调），新增 `clone+xvector`（只给声纹、避开 ICL 与 1.5）与 `clone+icl`（带截断回退）两档，新增 **VoxCPM2 引擎**（VoiceDesign→6s 中文锚点音克隆锁定，48kHz），新增自动配音决策 `work/voice_cast.json`、`self_sim_mean` 音色漂移门禁与 `probe-tts --modes native,xvector,icl,voxcpm2` A/B 试听；⑤ **S6 播客级母带**：抗混叠重采样（`scipy.signal.resample_poly` 取代 `np.interp`）、首尾静音裁剪、10/15ms 淡入淡出、按说话人活跃语音 RMS 均衡（`-20 dBFS`，带余量防削波）、同人衔接（0.15-0.60s）与换人停顿（0.25-1.20s）区分；⑥ 新增 `scipy` 直接依赖与 `tests/test_media_dsp.py`。**仍然全本地、全开源、零付费 API**。 |
| 0.3.3 | 2026-12-04 | **S5 提速与音质门禁**：新增 `synthesize_batch`（同一参考音的多句走 mlx-audio `batch_generate`，一次前向摊薄 1.7B 权重的逐 token 读取）与**说话人级并行 worker 进程**（`multiprocessing` spawn，每进程独占一份模型，产物写 `work/tts_shards/<speaker>.jsonl` 由父进程合并去重）；新增配置 `tts.batch_size` / `parallel_workers` / `batch_fallback_to_single` / `worker_stall_timeout_sec` 与 `tts.quality.*`；批失败退化逐句、worker 崩溃/卡死转串行补跑、QC 失败仅重试该句；新增 `utils/quality.py`（基频中位数/IQR + wespeaker 声纹余弦相似度）与 `work/tts_quality.json`，`TTSChunkResult` 增 `speaker_similarity` / `f0_median`；新增 `scripts/bench_tts_speed.py` 真机基准与**采用规则**（提速 ≥1.67× 且 `sim_mean` 下降 ≤0.03 且 `f0_iqr` ≤1.25× 才采纳批处理）。**不更换模型、不修改采样参数、不缩短参考音**。 |
| 0.3.2 | 2026-12-04 | **字幕优先通道**：`ingest.fetch_subtitles`（默认 `true`）让 S1 在下载音频时用 `--write-subs --write-auto-subs --sub-langs --sub-format json3/vtt/srt/best` 顺带拉源码字幕，字幕落 `work/captions/`（不经 `--convert-subs`，保住 json3 逐词时间戳）；新增 `asr.source = auto\|captions\|whisper` 与 `utils/captions.py`（逐词时间轴去重 → 段 → 统计/门槛），`auto` 下字幕达标就跳过 Whisper，否则回退；**唯一一次 LLM pass**（`prompts/captions_repair.md`）同时做补标点/改明显误听/轻度润色与语义质检（`quality.ok`，过半批次否决则整集回退 Whisper）；确定性门槛（覆盖率/词密度/拉丁字母比）在 LLM 之前跑，不通过不花 token；`--section` 片段按 section 起点平移字幕时间轴；`EpisodeMeta` 增 `captions_path`/`captions_kind`；`download_meta.json` 增 `captions` 块；`dub run/retry --asr` 单次覆盖；Demucs 与背景混音**不变**。 |
| 0.3.1 | 2026-12-03 | **下载加固**（汲取 `video-download` skill 实战经验）：`YtdlpSource` 下载改走子进程 `sys.executable -m yt_dlp`（可设 `download_timeout_sec` 真超时、可 kill、可清 `.part`、argv 纯函数可单测）；新增反爬凭证 `cookies_from_browser` / `cookies_file`（**默认全关**，`dub add --cookies-from-browser/--cookies` 落库到新列 `episodes.cookies_mode`，Stage 1 优先读 episode 级）；**停止覆盖 UA**（`user_agent: null`，交给 yt-dlp 按平台选择）；下载后硬校验 `validate_download()`（`duration>0`、必须有音轨、整集体积 ≥ `min_media_bytes`、片段时长覆盖率 ≥ `section_duration_ratio_min`）；新增 `work/download_meta.json` 溯源 sidecar；doctor 的 `yt_dlp` 检查改为真实 `--version`，新增「下载凭证」行；失败信息内联三条可操作提示（cookie / 代理 / 升级 yt-dlp）。 |
| 0.3.0 | 2026-12-02 | **紧凑中文时间轴**：Stage 6 改为「中文独立时间轴」——每句起点 = 上一句结束 + 原英文真实停顿（夹在 `min_turn_gap_sec` 0.20s 与 `max_turn_gap_sec` 1.50s 之间），不再把中文锚定英文起点、不再为凑时间窗补静音/变速（实测同一集静音占比 38% → 7.7%）；**停止产出 MP4**（紧凑轴与原视频必然错位），删除视频渲染/封面画布/`time_stretch` 与 `--no-video`；Stage 5 **删除压缩重译机制**（`compress_turn.md`、`needs_compress`、`compressed_by_llm`）；新增 `work/timeline.json` 与 `utils/timeline.py`，transcript/shownotes/ID3 章节统一改用新时间轴，并删除 LLM 自造的时间戳；`render_video` DB 列降级为遗留列（恒 0），metrics `drift_sec` → `length_ratio`。 |
| 0.2.1 | 2026-12-01 | **实现校准**（在真实 Apple Silicon 环境跑通后回写）：`mlx_whisper` 无 `vad_filter` 参数改为原生 `no_speech_threshold`/`logprob_threshold`；新增 `diarization.engine`（`auto\|pyannote\|embedding`）与**声纹嵌入路径**（2s 短窗 + 全局 KMeans），解决无 `HF_TOKEN` 时 gated pyannote 管线不可用；`ffmpeg` 自动探测（需 `ass` 滤镜 + `h264_videotoolbox`，精简构建自动改用 `imageio-ffmpeg` 静态版）；`torchaudio<2.9` 钉版；`--section` 片段下载、`dub retry --until`、下游产物清理；音频短于时间窗时保持原速、全局 drift 只做加速校正。 |
| 0.2.0 | 2026-12-01 | 纠错加固：校正 `mlx-audio` 版本与 Qwen3-TTS 调用方式（F1/F2）、补齐 TTS 性能观测（F3）、重写 Stage 6 视频封装与音画对齐（F4/F5）、拆出 `diarization` 配置块并定义设备回退（F6）、修正 Demucs 子进程入口（F7）、新增字数额度闭环校验（F8）、TTS 清单改 JSONL 双写（F9）、定义 `--no-video` 语义（F10）、定义无分离场景的音频来源（F11）、统一 `episode_id`/`rss_guid`/workspace 路径规范（F12）、Pass 1 补章节输入（F13）、`release_memory()` 版本探测（F14）；新增 `probe-tts`/`status` 子命令、分块 diarization、心跳与期望耗时表、第 11 节冻结常量表。 |
| 0.1.0 | 2026-11-28 | 初稿：7 阶段架构、三源适配、SQLite + Pydantic 契约、CLI 与 doctor 规格。 |

---

## 1. 产品目标与边界

### 1.1 核心目标

构建一个运行在 **Apple Silicon Mac（M1–M4，16GB–64GB+ 统一内存）** 上的 Python CLI 引擎，将 1–3 小时英文 1v1 深度访谈（**同时兼容视频访谈与纯音频英文播客**）全自动转化为中文访谈：

1. **声色保真**：全开源本地零样本语音克隆，保留主持人与嘉宾各自原有声色。
2. **自然中英混读**：保留科技/商业高频英文术语（如 `LLM`、`PMF`、`Agent`、`Scaling Law`），贴合中文科技听众习惯。
3. **中文独立时间轴（v0.3.0）**：中文语速天然与英文不同，成片按中文自然节奏紧凑拼接，句间只保留原英文真实停顿（夹在 `0.20–1.50s`）；**不再为贴合英文时间轴补静音或变速**，也不再产出 MP4（详见 Stage 6）。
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
- **禁止**产出 MP4 / 视频封装（v0.3.0）：紧凑中文时间轴与原视频时长必然不同，音画无法对齐；视频交付留待 Phase 2 的逐句分段时间重定时方案。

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
│   └── pass2_translate.md          # Stage 4 Pass 2 批翻译控时长 System Prompt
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
│       │   ├── s6_mastering.py     # 阶段6：中文时间轴 + 混音 + 双语字幕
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

### 4.1 配置文件 (`config/settings.yaml`，v0.4.0 默认值)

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
  # v0.3.0 只产出音频：恒取音轨，视频源也只下音频（不下载视频流）
  ytdlp_format: "bestaudio[ext=m4a]/bestaudio/best"
  http_timeout_sec: 60
  user_agent: null                   # v0.3.1：null = 不传 --user-agent（由 yt-dlp 按平台选择）
  section: null                      # 只下载片段，如 "14-74"（yt-dlp --download-sections）
  # v0.3.1 反爬凭证：默认全关，只有显式配置/CLI 旗标才读取浏览器数据
  cookies_from_browser: null         # "chrome" / "chrome:Profile 1" / "safari"
  cookies_file: null                 # Netscape cookies.txt 路径
  download_timeout_sec: 1800         # 子进程超时；超时后 kill 并清 .part
  download_retries: 3                # yt-dlp --retries
  socket_timeout_sec: 30             # yt-dlp --socket-timeout
  use_system_proxy: true             # false → --proxy ""（直连）
  min_media_bytes: 1048576           # 整集下载体积下限；片段改查时长覆盖率
  section_duration_ratio_min: 0.9    # 片段实际时长 / 请求时长 的下限
  # v0.3.2 源码字幕（YouTube 等）；json3 保留逐词时间戳，因此不用 --convert-subs
  fetch_subtitles: true              # false = 完全不请求字幕，S2 只能走 Whisper
  subtitle_langs: "en.*"             # yt-dlp --sub-langs
  subtitle_format: "json3/vtt/srt/best"  # 优先级列表

asr:
  whisper_model: "mlx-community/whisper-large-v3-turbo"
  language: "en"
  vad_min_silence_ms: 300            # 自研能量 VAD 切分长段时的最小静音（mlx_whisper 无 vad_filter 参数）
  initial_prompt_mode: "glossary"    # off | glossary：取 keep_english 前 N 个 token 作 initial_prompt
  initial_prompt_max_tokens: 200
  drop_no_speech_prob: 0.6           # 高于该值的段直接丢弃
  drop_avg_logprob: -1.0             # 低于该值的段直接丢弃
  # v0.3.2 字幕优先通道（见 Stage 2.0）
  source: "auto"                     # auto | captions（强制，缺失即报错）| whisper
  captions_min_coverage: 0.45        # 字幕覆盖时长 / 媒体时长 下限（垃圾检测）
  captions_min_words_per_min: 60.0   # 词密度下限（音乐/极稀疏字幕一票否决）
  captions_min_latin_ratio: 0.55     # 拉丁字母占字母总数比例下限（拦非英文轨）
  captions_repair: true              # 唯一一次 LLM pass：补标点 + 语义质检
  captions_repair_batch: 40          # 每次 LLM 调用送多少段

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
  enabled: true                      # v0.4.0：false 等价 mode: off（向后兼容）
  mode: "auto"                       # auto（底噪判定）| always（无条件 Demucs）| off
  demucs_model: "htdemucs"
  device: "mps"                      # 若 MPS 报错自动降级 cpu
  clean_floor_db: -42.0              # auto 模式下底噪低于该值 → 判定干净人声，跳过 Demucs

segmenting:                          # Stage 4 意群合并规则（原为正文散落阈值）
  split_gap_sec: 0.8
  max_turn_sec: 18.0                 # v0.4.0：14 → 18，减少同人长段落反复切碎
  hard_max_turn_sec: 26.0            # v0.4.0：20 → 26

ref_mining:
  min_duration_sec: 6.0              # v0.4.0：10 → 6（Qwen3-TTS / VoxCPM2 的最佳参考窗口）
  max_duration_sec: 10.0             # v0.4.0：15 → 10
  fallback_min_duration_sec: 5.0
  fallback_max_duration_sec: 18.0
  target_duration_sec: 8.0           # v0.4.0：12 → 8
  duration_tolerance_sec: 5.0
  min_words: 12                      # v0.4.0：18 → 12
  max_words: 35                      # v0.4.0：45 → 35
  max_internal_gap_sec: 0.8
  min_rms_db: -35.0
  hard_min_rms_db: -48.0             # 兜底片段的绝对下限，低于则认为该说话人无可用参考音
  max_peak_db: -1.0
  # v0.4.0 完整句边界 + 口癖惩罚
  sentence_bonus: 0.25               # 组末段以 .?! 结尾
  clean_start_bonus: 0.15            # 组首段紧跟句末标点（或本说话人首段）
  broken_boundary_penalty: 0.4       # 头尾都不在句边界
  disfluency_penalty_max: 0.6        # um/uh/you know 等口癖占比的扣分上限
  gender_male_max_hz: 165.0          # 中位基频 < 该值判 male，否则 female

llm:
  base_url: "https://api.deepseek.com/v1"
  model: "deepseek-flash"
  temperature: 0.2
  max_retries: 3
  timeout_sec: 120
  zh_chars_per_sec: 5.5              # v0.4.0：4.4 → 5.5（软上限，不再是硬红线）
  chars_per_zh_han: 1.0              # 字数预算换算：1 个汉字 = 1.0 字
  chars_per_zh_en_word: 1.5          # 字数预算换算：1 个英文单词 = 1.5 字
  budget_retry: 1                    # 超预算时带反馈重试次数
  # v0.4.0 字数预算模式：soft = 预算只是参考（优先自然口语）；strict = v0.3.x 硬压榨
  budget_mode: "soft"
  min_zh_chars: 14                   # 短句预算下限（旧版为 4，直接导致电报体）
  budget_soft_factor: 1.35           # soft 模式下 1.35 倍以内直接放行
  budget_hard_factor: 2.0            # 超过 2.0 倍才允许确定性裁剪
  pass1_sample_max_turns: 60
  pass1_sample_max_chars: 12000
  batch_turns: 15                    # Pass 2 每批 turn 数
  context_turns: 3                   # 每批附带的只读上文 turn 数

tts:
  engine: "qwen3_mlx"                # qwen3_mlx | voxcpm2
  # 默认 clone + xvector：短句盲听 4/4 + 整集试听均选中（见 5.1.0a）
  voice_mode: "clone"                # native（内置中文音色，零参考音）| clone（克隆英文原声）
  clone_mode: "xvector"              # voice_mode=clone 时：xvector（只给声纹）| icl（完整 ICL）
  # 16GB Mac 可改为 "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-bf16"
  model_id: "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16"
  clone_model_id: "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16"  # voice_mode=clone 时自动改用它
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
  # —— v0.3.3 提速旋钮（质量参数一律不动）——
  batch_size: 4                      # 同一说话人一次前向的句数；1 = 关闭批处理
  parallel_workers: 2                # 说话人级并行进程上限；1 = 单进程
  batch_fallback_to_single: true     # 批处理抛错时该批退化为逐句
  worker_stall_timeout_sec: 600      # worker 超过该秒数无新增产物即判卡死并转串行补跑
  # —— v0.4.0 显式采样参数（不依赖模型 generation_config 的 0.9/50 高温默认）——
  temperature: 0.7
  top_k: 40
  top_p: 0.85
  repetition_penalty: 1.05           # 库内 ICL 分支会强制 max(该值, 1.5)，故 native/xvector 是主路径
  # —— v0.4.0 原生中文音色池与风格 ——
  native_male_voices: ["Uncle_Fu", "Dylan", "Eric"]     # Eric 为四川话，仅作第三男声
  native_female_voices: ["Serena", "Vivian"]
  speaker_voices: {}                 # 手动覆盖：{"SPEAKER_00": "Vivian"}
  # 实测（同一集）：比「语速适中」快约 20%（3.2 → 3.9 字/秒），CustomVoice 默认朗读偏慢
  speaker_instruct: "像播客里随口聊天那样说，语速自然偏快一点，不要播音腔"
  speaker_instruct_overrides: {}     # 按角色微调：{"SPEAKER_00": "主持人语气"}
  speaker_ref_overrides: {}          # 自带中文参考音（仅 clone 模式有意义）
  spell_out_acronyms: false          # 缩写逐字母朗读
  # —— v0.4.0 VoxCPM2（VoiceDesign → 锚点音克隆锁定，48kHz）——
  voxcpm2_model_id: "mlx-community/VoxCPM2-8bit"
  voxcpm2_cfg_value: 2.0
  voxcpm2_timesteps: 10
  voxcpm2_anchor_text: "大家好，欢迎收听今天的节目，我们聊一聊人工智能领域最近发生的变化。"
  voxcpm2_voice_descriptions:        # 2 男 2 女标准普通话播客音色
    male_1: "一位四十岁左右的中文男性播客主持人，声音沉稳、低沉、语速适中，发音清晰标准"
    male_2: "一位三十岁左右的中文男性科技嘉宾，声音清亮自然、有活力，标准普通话"
    female_1: "一位三十岁左右的中文女性播客主持人，声音温和亲切、明亮清晰，标准普通话"
    female_2: "一位三十五岁左右的中文女性科技从业者，声音干净利落、沉稳专业，标准普通话"
  quality:
    enabled: true                    # 音质客观指标（只告警、不阻断）
    sample_turns: 40                 # 每个说话人抽样的句数
    similarity_warn: 0.45            # 单句声纹相似度低于此值记 flag（native 模式不用）
    f0_iqr_warn_hz: 30.0             # 说话人内基频 IQR 超过此值记 flag
    self_similarity_warn: 0.65       # native 模式的音色漂移门禁（自相似度质心余弦）

mastering:
  # --- 中文独立时间轴（v0.3.0）---
  same_speaker_min_gap_sec: 0.15     # v0.4.0：同一说话人连续分块的停顿下限
  same_speaker_max_gap_sec: 0.60     # v0.4.0：同上上限
  min_turn_gap_sec: 0.25             # 换人停顿下限（对话呼吸感）
  max_turn_gap_sec: 1.20             # 换人停顿上限
  tail_pad_sec: 0.30                 # 末尾留白，避免播放器截断尾音
  length_ratio_warn: 1.35            # 中文总长/原英文轴 超过该比例仅 WARN
  # --- v0.4.0 拼接工艺 ---
  fade_in_ms: 10.0                   # 每句淡入（消除拼接咔嗒声）
  fade_out_ms: 15.0                  # 每句淡出
  trim_silence_db: -45.0             # 首尾死寂裁剪阈值
  trim_pad_ms: 30.0                  # 裁剪后保留的自然气息
  speaker_level_target_db: -20.0     # 说话人活跃语音 RMS 目标
  speaker_level_max_gain_db: 12.0    # 单说话人增益限幅（防极端放大）
  bg_duck_db: -20.0
  bg_min_rms_db: -40.0               # audio_bg.wav 能量低于该值（串音残影）时不混入
  target_lufs: -16.0
  true_peak_db: -1.5
  loudness_range: 11.0
  mp3_bitrate: "192k"
  subtitle_font: "PingFang SC"
  subtitle_max_zh_chars_per_line: 18
  subtitle_max_en_chars_per_line: 72   # ASS 英文行折行宽度（避免超框）
  subtitle_zh_offset_sec: 0.0        # ASS 字幕整体时间偏移微调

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
    render_video INTEGER NOT NULL DEFAULT 0, -- 遗留列（v0.3.0 起不再产出 MP4），恒写 0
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

**列迁移规范**：`db.py` 必须实现幂等的 `ensure_columns(conn, table, {col: ddl})`，用 `PRAGMA table_info` 比对后逐列 `ALTER TABLE ... ADD COLUMN`。v0.1 的旧库升级到 v0.2 时新增 `render_video`、`publish_status`、`diarize_device` 三列，且必须为该库已有行回填默认值；v0.3.0 只把 `render_video` 降级为遗留列（恒 0），**不删列**以避免旧库迁移。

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
| `length_ratio` | float\|null | 中文配音总长 / 原英文轴总长（S6，紧凑轴下通常 0.5–1.0） |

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
   - `TTSChunkResult` 字段：`turn_id: int`, `speaker: str`, `wav_path: str`, `actual_duration: float`, `target_duration: float`, `sample_rate: int`, `rtf: float | None`, `peak_memory_mb: float | None`, `token_count: int | None`, `attempts: int`, `qc_status: Literal["pass", "regen", "compressed", "failed"]`（`"compressed"` 仅 v0.2.x 遗留值）, `qc_flags: list[str]`（如 `["speed_retry", "ref_fallback"]`）

6. **`AlignmentItem` / `AlignmentPlan`（Stage 6 纯函数契约，不落盘）**：
   - `AlignmentItem`: `turn_id: int`, `place_start: float`, `place_end: float`（**无变速、无借静音、无压缩标记**）
   - `AlignmentPlan`: `items: list[AlignmentItem]`, `total_duration: float`, `english_span_sec: float`, `length_ratio: float`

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
  │   ├── voice_cast.json          # v0.4.0 自动配音决策（说话人 -> 音色/音色槽位）
  │   ├── speaker_refs/<slot>_anchor_zh.wav  # v0.4.0 VoxCPM2 锚点音
  │   ├── alignment_plan.json
  │   ├── timeline.json           # 中文时间轴 + 重映射章节（S6 写，S7 读）
  │   ├── subtitles_bilingual.ass # 中间生成物（同时拷一份到 dist）
  │   ├── probe/<mode>/            # dub probe-tts 试听样音（--modes 时按路线分目录）
  │   └── progress.json
  └── dist/                       # 终产物（v0.3.0 起无 MP4）
      ├── episode_zh.mp3
      ├── subtitles_bilingual.srt
      ├── subtitles_zh.srt
      ├── subtitles_en.srt
      ├── subtitles_bilingual.ass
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
    def fetch(self, candidate: SourceCandidate, output_dir: Path) -> EpisodeMeta: ...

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
   - **纯音频语义**：该适配器产出的单集**恒为** `has_video=False`。
3. **`YtdlpSource` (`ytdlp_source.py`)**：
   - **触发条件**：所有其余 `http://` 或 `https://` 链接（含 YouTube 视频、Apple Podcasts 单集页、Buzzsprout / Libsyn / Substack 页面、音频直链）。

   - **只取音轨铁律（v0.3.0）**：`format` 必须来自配置，且默认只取音轨（视频源也只下音频）：

     ```python
     # v0.3.1：下载走子进程，argv 由纯函数 build_args() 生成
     argv = [sys.executable, "-m", "yt_dlp", *build_args(cfg, uri, work_dir)]
     # build_args 产物（顺序固定，可单测）：
     #   -f <cfg.ingest.ytdlp_format>
     #   -o <work_dir>/raw_media.%(ext)s
     #   --no-playlist --write-thumbnail --write-info-json
     #   --no-warnings --quiet --retries 3
     #   --socket-timeout <cfg.ingest.socket_timeout_sec>
     #   --ffmpeg-location <workspace/.bin>
     #   [--user-agent <ua>]                 # 仅当 user_agent 非 null
     #   [--proxy ""]                        # 仅当 use_system_proxy=false
     #   [--cookies-from-browser <spec>] [--cookies <path>]
     #   [--download-sections *<start>-<end> --force-keyframes-at-cuts]   # --section
     #   <uri>
     ```

   - **为何用子进程（v0.3.1）**：`extract_info(download=True)` 在进程内无法中断，一个卡死的下载会挂住整条流水线；子进程可 `timeout=download_timeout_sec` 后 kill、可读 `stderr`、可清 `.part`，且 argv 是纯数据、可离线单测。`discover()` 仍用 Python API（`download=False`），但显式传 `socket_timeout`。
   - **反爬凭证（v0.3.1）**：`cookies_from_browser` / `cookies_file` 默认均为 `null`；只有 `dub add --cookies-from-browser <spec>` / `--cookies <path>` 或显式配置才读取。两个旗标互斥（同传退出码 `2`）；`--cookies` 指向的文件不存在时**在 `dub add` 阶段就失败**，不入队。凭证以 `episodes.cookies_mode`（`browser:<spec>` / `file:<path>`）持久化，Stage 1 解析优先级：**episode 级 > 全局配置 > none**。
   - **下载后硬校验（v0.3.1）**：`validate_download()` 在任何下游处理前执行，不满足即 S1 失败：
     - `duration_sec > 0`（CDN 返回 HTML 错误页时 `ffprobe` 解析失败或时长 0）；
     - `has_audio == True`（`probe_media_streams` 新增字段）；
     - 整集：`size_bytes >= cfg.ingest.min_media_bytes`；
     - 片段：`duration_sec >= (end-start) * cfg.ingest.section_duration_ratio_min`。
   - **失败文案**：所有下载失败异常末尾内联三条可操作提示——① 加 `--cookies-from-browser chrome`；② 试 `ingest.use_system_proxy: false`；③ `uv pip install -U yt-dlp`；并提示可先用 `video-download` skill 手动下载后 `dub add <本地文件>`。
   - **溯源 sidecar（v0.3.1）**：下载成功后写 `work/download_meta.json`，字段 `created_at / adapter / source_uri / section / format / cookies_mode / ytdlp_version / size_bytes / duration_sec / has_audio / has_video / elapsed_sec`；Stage 1 把其中 `size_bytes`、`elapsed_sec`、`ytdlp_version`、`cookies_mode` 写进 `stage_runs.metrics_json`。

   - **字幕失败不拖倒主流程（v0.3.2）**：`fetch()` 在起子进程前清空 `work/captions/`（防旧 lang 残留）；子进程非零退出时，
     若 `raw_media.*` 已存在且能通过 `validate_download()`，只记 warning 继续（字幕/缩略图后处理失败，例如 YouTube timedtext 429），
     否则仍按原逻辑失败并附三条提示。
   - **字幕伴随下载（v0.3.2）**：`ingest.fetch_subtitles == true` 时 argv 追加 `--write-subs --write-auto-subs --sub-langs <subtitle_langs> --sub-format <subtitle_format>` 与 `-o subtitle:<work>/captions/raw_media.%(ext)s`（yt-dlp 会拼成 `raw_media.<lang>.<ext>`）。**不加** `--convert-subs`：`json3` 含逐词 `tOffsetMs`，转 srt 会丢掉词级时间戳。无字幕的站点（X / Apple 单集页）不报错，`captions_path` 为 `null`。
   - **字幕来源与统计**：`raw_media*.info.json` 里该 lang 在 `subtitles` → `captions_kind=manual`，在 `automatic_captions` → `auto`；`utils/captions.py` 离线算出 `words / coverage_ratio / punct_ratio / latin_ratio` 并写入 `download_meta.json` 的 `captions` 块（含 `usable` / `problems`）与 `EpisodeMeta.captions_path/captions_kind`。
   - **探测视频轨**：下载完成后，扫描 `work/raw_media.*`（排除 `.info.json`、图片后缀**与字幕后缀** `.json3/.vtt/.srt/.ttml/.srv*`），使用 `ffprobe` 检查是否存在真实视频流（排除仅 1 帧的 ID3 封面流：`avg_frame_rate != "0/0"` 且 `codec_name not in {"mjpeg", "png", "webp"}`），据此准确写入 `meta.has_video`。若生成了 `.webp` 缩略图，用 `ffmpeg` 转为 `work/cover.jpg`。
   - **只取音轨（v0.3.0，取代 F10 的 `--no-video`）**：`format` 恒定 `cfg.ingest.ytdlp_format`（默认 `bestaudio[ext=m4a]/bestaudio/best`），视频源也只下载音轨；`meta.has_video` 仅记录来源信息（由 `ffprobe` 探测），不再影响下游；**MP4 不再产出**，封面图只用于 MP3 ID3 与 RSS `itunes:image`。

---

## 6. 七阶段流水线详细实现规格

### Stage 1: `s1_ingest.py` — 多源素材拉取与标准化

- 按 `LocalSource` -> `PodcastRssSource` -> `YtdlpSource` 顺序匹配适配器拉取原始媒体与元数据。
- 使用 `ffmpeg` 从 `meta.raw_media_path` 统一抽离：
  - `work/audio_16k_mono.wav`（`16000 Hz`, 单声道 `pcm_s16le`）
  - `work/audio_44k_stereo.wav`（`44100 Hz`, 立体声 `pcm_s16le`）
- 原子写入 `meta.json`；重跑时若 `meta.json` 与两份 WAV 均存在则跳过。

### Stage 2: `s2_asr_diarize.py` — 人声分离 + 转写 + 说话人分离

**2.0 字幕优先通道（v0.3.2，`utils/captions.py`）**

```text
字幕文件(json3/vtt/srt) → 逐词时间轴 → 段 → 确定性门槛(纯 Python) → 唯一一次 LLM pass → 
  → resplit_on_punctuation → turn 切分 → 声纹分离（与 Whisper 路径完全相同）
```

- 定位：`meta.captions_path`（失效时回退 `work/captions/`、`work/`），优先级 `.json3 > .vtt > .srt`，语言优先 `en*`。
- 解析：`.json3` 用 `event.tStartMs + segs[].tOffsetMs`；`.vtt` 优先用内联 `<HH:MM:SS.mmm>` 词级标记，否则 cue 内按词数均分；`.srt` 均分。**滚动重复去重**两条规则：① 组间后缀-前缀重叠（且带 0.5s 时间证据，避免误删真实重复词）；② 同一绝对时间同一词（容差 50ms）。
- 时间轴归一：`t -= parse_section(cfg.ingest.section)[0]`，越界丢弃、裁到 `meta.duration_sec`（`--section` 时字幕是整集绝对时间）。
- 切段：句末 `.?!`（且跨度 ≥ 1.0s、词数 ≥ 2）/ 词间 gap > `segmenting.split_gap_sec` / 跨度 ≥ `segmenting.hard_max_turn_sec` / 词数 > 120。
- **确定性门槛**（在 LLM 之前，不通过则 0 token）：`coverage_ratio ≥ asr.captions_min_coverage`、`wpm ≥ asr.captions_min_words_per_min`、`latin_ratio ≥ asr.captions_min_latin_ratio`。标点质量**不**作为否决项。
- **唯一一次 LLM pass**（`prompts/captions_repair.md`，按 `asr.captions_repair_batch` 分批串行）：入 `{language, terms, segments:[{i,text}]}`，出 `{segments:[{i,text}], quality:{ok,problems}}`。同一次调用完成三件事：补标点/大小写、纠正明显误听、轻度润色；并判断这批文本是否可用（`quality.ok=false` → 非本集/乱码/歌词等）。
- 结果校验：结构性错误（条数不符 / `i` 顺序不符 / 文本为空）→ **整批**保留原文，`captions_repair_failed += 1`；
  单段词数变动超预算（`old_words ≥ 4` 且 `|Δ| > max(2, 0.3×原词数)`）→ **只该段**回退原文（`captions_repair_anomalies += 1`），超预算段过半才整批不采纳。
- 回退规则：`quality.ok=false` 批数 ≥ 50%（常量 `QUALITY_VETO_RATIO`）→ 整集回退 Whisper；全部批次失败且 `punct_ratio < 0.05` → 整集回退 Whisper。`asr.source == "captions"` 时上述情况改为 `RuntimeError`（文案含 `--asr whisper` 提示）。
- 幂等：结果缓存 `work/captions_repaired.json`（`fingerprint` = 字幕文本 + `prompts/captions_repair.md` 内容哈希 + `llm.model` + 批大小 + `ingest.section`）；属 S2 产物，`dub retry --from s2` 会清掉。
- 下游零改动：`_speech_turns` / diarization / `assign_speakers_to_segments` 与 Whisper 路径共用，输入仍是 `[{start,end,text}]`。
- 收益边界：字幕只省 Whisper（约 5–10 分钟/1 小时素材）；**Demucs 仍照跑**（S6 需要 `audio_bg.wav` 做背景压低，S3 参考音用 `audio_vocals.wav`）。

**2.1 人声分离（独立子进程，F7；v0.4.0 新增 auto 门控）**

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

**2.1.1 分离门控（v0.4.0，`prepare_vocals` / `decide_separation`）**

| `separation.mode` | 行为 |
| :--- | :--- |
| `off`（或旧配置 `enabled: false`） | 完全不跑 Demucs，不产出 `audio_vocals*.wav` / `audio_bg.wav`，ASR 与 S3 用 `audio_16k_mono.wav` |
| `always` | 无条件跑 Demucs（旧行为） |
| `auto`（默认） | 先估底噪再决定，见下 |

- 底噪估计：`read_wav_sample()` 从 `audio_16k_mono.wav` 取至多 180s（长文件取 4 个等距窗口，避免整集读进内存），`estimate_noise_floor_db()` 取能量最低 15% 帧的中位 RMS。
- `floor < separation.clean_floor_db`（默认 -42dB）→ **判定干净棚录纯人声，跳过 Demucs**：直接把 `audio_44k_stereo.wav` 单声道下混写 `work/audio_vocals.wav`（零失真），不产出 `audio_bg.wav`，metrics 记 `separation_skipped: true` 与 `noise_floor_db`。
  - 理由：纯对话节目过 `htdemucs` 会让声底发虚，并把残留的英文人声串进 `no_vocals`，后者在 S6 被垫在中文下面（`-20dB`）造成"洋腔重影"。
- 下游选源改为**看文件存在性**而非配置：`_asr_input` = `audio_vocals_16k.wav` 存在则用它，否则 `audio_16k_mono.wav`；S3 `ref_source` 同理（`audio_vocals.wav` → `audio_16k_mono.wav`）。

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

### Stage 3: `s3_ref_mining.py` — 黄金参考音色自动挖掘 + 说话人声学画像（v0.4.0 清洗）

- 参考音源：`work/audio_vocals.wav` 存在 → 用它（44.1k 更保真）；否则 `work/audio_16k_mono.wav`。
- 对每个说话人，滑动拼接**无重叠、连续（间隔 < `ref_mining.max_internal_gap_sec`）**、时长 `ref_mining.min_duration_sec–max_duration_sec`、峰值 < `ref_mining.max_peak_db` dBFS、RMS > `ref_mining.min_rms_db` dBFS、词数 `ref_mining.min_words–max_words` 的片段，按公式打分：

  $$\text{Score} = 1.0 - \frac{|d - \text{target}|}{\text{tolerance}} + 0.3 \cdot \text{speech\_density} + \text{bonus} - \text{penalty}$$

  （`target = ref_mining.target_duration_sec`，`tolerance = ref_mining.duration_tolerance_sec`）

  **v0.4.0 加分/扣分项**（口癖与半句截断是克隆韵律被污染的元凶）：
  - `+ sentence_bonus`：组末段以 `.` `?` `!` 结尾（完整句）；
  - `+ clean_start_bonus`：组首段是该说话人首段，或紧跟在句末标点之后；
  - `- broken_boundary_penalty`：头尾都落在半句中间；
  - `- min(disfluency_penalty_max, 2.5 × disfluency_ratio)`，其中 `disfluency_ratio` 是 um/uh/erm/hmm（权重 1.0）、you know/i mean（0.75）、sort of/kind of（0.5）、like/actually/basically（0.25）的加权词占比。

- **声学画像**：对选中的参考音计算 `median_f0`（40ms 帧 / 20ms 步 / 70-300Hz 归一化自相关），写入 `SpeakerRef.f0_median_hz`，并按 `ref_mining.gender_male_max_hz` 判定 `gender_guess`（male/female/unknown），供 S5 原生中文音色自动配对。
- **抗混叠重采样**：参考音一律 `resample_audio(clip, sr, 24000)`（`scipy.signal.resample_poly`）；禁止 `np.interp` 线性插值（44.1k→24k 会把 12kHz 以上折回可听频段）。
- **本地参考音覆盖**：`tts.speaker_ref_overrides[SPEAKER_ID] = {path, text}` 存在时直接采用该中文参考音（`qc_flags += ["ref_override"]`），不再挖掘。
- 兜底 1：范围扩到 `ref_mining.fallback_min_duration_sec–fallback_max_duration_sec`，RMS 下限放宽到 `ref_mining.hard_min_rms_db`，仍按上式打分。
- 兜底 2：兜底 1 仍无候选 → 取该说话人最长可用片段（时长 ≥ 1.0s），并在 `SpeakerRef.qc_flags` 中加 `["ref_fallback"]`，同时记 WARN。
- 导出 24kHz 单声道 `work/speaker_refs/<SPEAKER_ID>.wav`，原子写入 `work/speaker_refs.json`；`ref_text` 必须为纯文本字符串（拼接参与 turn 的 `text`，用于 Qwen3-TTS 克隆）；`ref_segment_ids` 记录参与拼接的 `RawSegment.id` 列表。

### Stage 4: `s4_translate.py` — 两阶段语义翻译与时长预算

**4.1 意群合并**：遇说话人切换、间隔 > `segmenting.split_gap_sec`、合并后 > `segmenting.max_turn_sec` 且句末为 `.?!`、或硬上限 > `segmenting.hard_max_turn_sec` 时切分。

**4.2 字数预算（v0.4.0 软约束）**：

$$\text{max\_zh\_chars} = \max(\text{llm.min\_zh\_chars}, \lfloor (end - start) \times \text{llm.zh\_chars\_per\_sec} \rfloor)$$

`min_zh_chars`（默认 14）是硬下限：v0.3.x 的 `max(4, …)` 会把 1-2s 的短句压成「人类时代终结。」这种电报体，中文听众听到的就是抖与不自然。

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

- 逐 turn 校验流程（v0.4.0 双模式，`llm.budget_mode`）：
  1. `count_zh_budget(text_zh) <= max_zh_chars` → 通过（两种模式相同）。
  2. **soft（默认）**：`<= max_zh_chars × budget_soft_factor`（1.35）→ **直接放行，不重写**（正常口译冗余，删了反而电报体）。
  3. 超过软上限 → 带反馈重试至多 `llm.budget_retry` 次，反馈文案必须含差额：`上一版译文 {n} 字，超过参考上限 {target} 字，请删减约 {n - target} 字`（并显式要求"不要改成电报体"）；成功后 `qc_flags += ["budget_retried"]`。
  4. 重试后仍在 `soft_limit` 与 `hard_limit`（`× budget_hard_factor`，2.0）之间 → **保留自然译文**，不裁剪。
  5. `> hard_limit`（极端失控）→ `trim_to_budget()` 确定性裁剪到 `hard_limit` 内，`qc_flags += ["trimmed"]`，记 WARN。
  6. **strict** 模式：`soft_limit = hard_limit = max_zh_chars`，即 v0.3.x 的旧行为（超一字就重写，再超就裁到预算）。
- LLM 漏返回某 turn：单条重试 1 次；仍失败 → `text_zh = text_en` 的占位短句（≥ 4 字，保证可合成），`qc_flags += ["llm_missing"]`，记 WARN，**不阻塞流水线**。

**4.6 正则化与落盘**：经 `utils/text_norm.py` 生成 `tts_text`（与 `text_zh` 分开存储；`spell_out_acronyms` 中的缩写转为逐字母读法，去除 Markdown/括号注释/多余空白，**不得包含换行**）。原子写入 `work/translated_zh.json`。

`normalize_tts_text()` 的 v0.4.0 处理顺序（纯正则、可完整单测）：

1. 去括号注释（`（笑）`/`[音乐]`）与 Markdown 符号 → 折叠空白；
2. 可选缩写逐字母（读 `tts.spell_out_acronyms`，不再硬编码 `False`）；
3. **数字口语化**（顺序敏感）：`$100`/`$10B`/`$3.5M` → 一百美元/一百亿美元/三百五十万美元；`50%`/`3.5%` → 百分之五十/百分之三点五；`2026年` → 二零二六年（逐位读）；`10-20` → 十到二十；`3.5` → 三点五；`23岁`/`12000个` → 二十三岁/一万二千个；
4. **空格整理**：删掉汉字与英文/数字之间的冗余空格（`在 X 上` → `在X上`），但保留英文词间空格（`Scaling Law`、`GPT-4` 的单个连字符不动）；
5. **标点规范**：`……` / `...` → `，`（句尾则 `。`），`——` / `--` → `，`，连续逗号折叠。

### Stage 5: `s5_tts.py` — 本地跨语种克隆合成 + 自动质检自愈

**5.1 TTS 引擎与三种路线（v0.4.0：原生中文优先）**

| 路线 | 模型 | 调用要点 | 批处理 |
| :--- | :--- | :--- | :--- |
| `voice_mode=clone` + `clone_mode=xvector`（**默认**） | `Qwen3-TTS-*-Base` | 只传 `ref_audio`，**`ref_text=None`**（x-vector 声纹路径） | 不支持（库内批处理要求 ref_audio 与 ref_text 同时存在），实测 RTF 1.04 |
| `voice_mode=native` | `Qwen3-TTS-*-CustomVoice` | `voice=<内置中文音色>` + `instruct=<播客语气>`，**不传 ref_audio** | 支持（连续批处理，实测 RTF 0.23，但语速 1.28× 长） |
| `voice_mode=clone` + `clone_mode=icl` | `Qwen3-TTS-*-Base` | `ref_audio` + `ref_text`（完整 ICL） | 支持，但命中 token 上限即回退逐句 |
| `engine=voxcpm2` | `VoxCPM2-8bit`（48kHz） | native：VoiceDesign 造 6s 中文锚点音 → 全集 `ref_audio` 锁定；clone：直接传 S3 参考音 | 不支持 |

**5.1.0 真机实测 + 人工盲听（v0.4.0，`dub probe-tts --modes`，n=4 句／2 说话人）**

样本：`20261201_fred-new-23-openai-will-depue_286fd7` 的 4 个 turn，同一批文本、同一份 S3 参考音，`speaker_instruct` 已换成"语速自然偏快一点"。

| 路线 | 音频/原文目标时长 | 语速（字/秒） | 音色匹配（f0 中位 vs 原声） | 合成 RTF |
| :--- | :--- | :--- | :--- | :--- |
| `native` | SPEAKER_00 **0.99×** / SPEAKER_01 **1.79×** | 4.07 / 3.60 | 女 214→247Hz（原声 220）、男 141→128Hz（原声 157） | 0.86（批处理 0.55） |
| `clone+xvector` | 0.77× / 1.10× | 5.21 / 5.87 | 女 208/207、男 156/149 | 0.86 |
| `voxcpm2`（native） | 0.86× / 1.07× | 4.69 / 6.01 | 女 218/205、男 123/130 | 1.11（另需 ~20s/音色生成锚点音） |

怎么读这张表（**避免过度解读**）：

- 超长**主要不在 native 模式本身**，而在 SPEAKER_01：他的中文译文 318 汉字压在 49s 的原文窗口里（需要 6.5 字/秒才追平）。native 只是把它读成 3.6 字/秒（1.79×），而 voxcpm2 / xvector 是**用 6.0 / 5.9 字/秒的偏快语速去追平**——对纯音频播客来说，这比"稍长一点但从容"更伤听感。
- SPEAKER_00 在 native 下是 0.99×（4.07 字/秒），说明 native 的语速本身是可用的；f0 也比其他路线更接近真人（女声落回 220Hz 区间）。
- 风险点（听感验收时重点听）：native 长 turn（>150 汉字）可能拖到 45-48s，自回归漂移与重试成本都会上升；voxcpm2 在快速段落会压到 6.3 字/秒且 f0 IQR 掉到 27Hz（有赶读／漏字嫌疑），个别句活跃 RMS 达 -14dB 需要查削波。
**5.1.0a 人工验收记录（结论：默认 clone + xvector）**

| | 阶段一：短句盲听 | 阶段二：整集成品试听 |
| :--- | :--- | :--- |
| 样本 | 4 句 × 11-26s（标签逐屏置换、响度对齐 -24dB） | 同一集两版整片：xvector 67.0 min / native 89.4 min |
| 问的问题 | 「哪条最像真人播客主播」 | 「愿不愿意听完这一集」 |
| 是否盲 | 是 | 否（时长差 22 min 也是混入的变量） |
| 结果 | **xvector 4/4** | **xvector** |

- **结论：默认 `clone` + `xvector`。** 两个阶段方向一致——音色是录音棚里那个真人，语速贴合原文（0.961×），短句与整集都胜出。
- **已知代价**：xvector 韵律偏平（抽样 f0 IQR 11.7/15.4，约为 native 的 40%），且库内不支持批处理（逐句合成，RTF≈1.04，比 native 的 0.23 慢约 4.5 倍，本集 S5 约 70 min）。若要更"活"的语调，方向是 native 或 voxcpm2，但那会牺牲音色真实度。
- **对照数据（native，89.4 min，1.283×）**：语速 3.9 字/秒、最长单句 47.3s、抽样触发 `f0_iqr_high:39.7`。保留这条是因为它量化了"选 native 要付什么"。
- **流程教训（值得写进流程规范）**：阶段二最初被记为「选 native」，实际是**播放器里两个同名 `episode_zh.mp3` 被一起入队**导致听错文件（用户在成品对比中确认中意的是 `work/ab_v040/xvector/episode_xvector_66m59s.mp3`）。**多方案对比时产物必须按路线命名**（`episode_xvector_*.mp3` / `episode_native_*.mp3`），并且一次只投递一个候选给听者——否则非盲对比的可信度为零。
- **早期 probe 注意**：`work/probe/native/` 里的样音可能来自「性别未识别」的旧参考音（`unknown` 一律按男声分配），女主持会被配成 Uncle_Fu（f0 103Hz）。对比前先确认 probe 与当前参考音同源，或直接 `dub probe-tts --modes ...` 重新生成。

**阶段一的细节（短句盲听：4 句 × 3 路线 + 4 组母带 A/B）**

| 对比 | 结果 |
| :--- | :--- |
| 母带 v0.3.3 vs v0.4.0（换人衔接 ×3、同人连续 6 句 ×1） | **3 组「听不出差别」，1 组选 v0.4.0**；12-20kHz 能量差 15-35dB 客观存在，但在这个素材上**不构成听感偏好**（无一组偏好旧版） |
| 路线 native / xvector / voxcpm2（4 句） | **xvector 4/4 全胜**；用户对其中一句的评语是「最快那条虽然最流畅，但没有真人音色」 |

- 阶段一当时的结论是切到 `clone+xvector`，阶段二整集对比后**回退为默认 `native`**（见上表）。`xvector` 仍是一等公民：一行 `tts.voice_mode: clone` 即可切换，适合「更贴原声、时长更贴原节目」的诉求。
- 由此修正一条此前的判断：**「洋腔」的根因是「跨语种 ICL 续写 + 脏参考音」，不是"用参考音做克隆"这件事本身**。这两项在 v0.4.0 里是同时改的（S3 把参考音从 11-12s 带 um/uh 口癖的片段换成 7-8s 完整句，口癖比 0.02/0.12 → 0.00/0.00；xvector 只给声纹、`ref_text=None` 从而不进 ICL 分支），所以**无法把收益单独归因给任何一项**——能确定的只是：这条组合路线 4/4 被选中，而此前的 `icl` 路线（脏参考音 + 完整 ICL）是被投诉洋腔的那条。同时"原生音色一定更像真人"的先验被推翻：真人的音色就是比合成音色更像真人。
- 母带侧保留全部改动，但**定位改为"伪影与边界情况防护"，而非"这批素材上可感知的提升"**：这批干净的棚录素材上 0/4 偏好旧版（3 平 1 新），即无感知收益也无损失；抗混叠真正兑现价值的场景是齿音重、女声高音区、以及之后再压 AAC/MP3 时对镜像频率的二次放大，响度均衡与停顿规则则针对说话人电平悬殊、接缝爆音这类边界情况——单集干净素材本来就压不出来。

- **为什么 clone 模式下选 xvector（而不是 icl）**：`mlx-audio` 在「`ref_audio` + `ref_text` 同时存在」时走 ICL 续写，把英文参考音频的语音节奏直接拼到中文前面（洋腔），并且在 `qwen3_tts.py` 内强制 `repetition_penalty = max(传入值, 1.5)`（官方默认 1.05）——高温+强惩罚会直接破坏中文声调与元音稳定性（发抖、发飘）。xvector 只给声纹、`ref_text=None`，完全避开这两个坑；`clone+icl` 仅作对照保留。
- **参考音缺失兜底**：`voice_mode=clone` 但 `speaker_refs.json` 完全为空时，S5 记 warning 并整体退回 `native`（`effective_voice_mode()`，在引擎加载前改 `cfg.tts.voice_mode`，因此模型选择、`cast_for_engine`、`voice_cast.json` 指纹、质检门禁读到的都是生效模式）。**部分说话人缺参考音**时不退模式，而是由 `group_by_speaker()` 借用第一个说话人的音色，并记 warning 点名缺参考音的说话人（绝不静默换音色）。
- **显式采样参数**：`temperature=tts.temperature(0.7)`、`top_k=tts.top_k(40)`、`top_p=tts.top_p(0.85)`、`repetition_penalty=tts.repetition_penalty(1.05)`。不传就落到 `_resolve_generation_options` 的默认值（temperature 0.9 / top_k 50），主 talker 与 code_predictor 同时高温。
- 模型选择自动按模式：`voice_mode=native` → `tts.model_id`，`voice_mode=clone` → `tts.clone_model_id`（CustomVoice 模型没有 ref_audio 克隆路径）。
- VoxCPM2 锚点音存 `work/speaker_refs/<slot>_anchor_zh.wav`，同一音色只生成一次；`cfg_value=2.0`、`inference_timesteps=10`。

**5.1.1 单句调用骨架（Base 克隆路线，F2）**

```python
# Base 路线：严禁传 voice 参数；ref_text 必须是精确参考文本字符串，严禁传文件路径
# 严禁传 speed= 参数（mlx-audio 的 adjust_speed 是重采样，会变调）
mx.random.seed(seed)
parts, sample_rates, rtfs, peaks, tokens = [], [], [], [], []
for result in model.generate(
    text=tts_text,
    ref_audio=str(ref_audio_path),
    ref_text=ref_text,
    lang_code=cfg.tts.lang_code,                        # "Chinese"，必须显式传
    max_tokens=int(max(120, target_duration * 12.5 * 2.2)),
    temperature=tts.temperature, top_k=tts.top_k, top_p=tts.top_p,
    repetition_penalty=tts.repetition_penalty,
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
- **v0.3.0 起不再有「压缩重译」**：紧凑时间轴下不存在"超时间窗"这回事（中文长就是长），因此删除 `prompts/compress_turn.md`、`needs_compress` 预演与 `compressed_by_llm` 标记。`tts.duration_deviation_tolerance` / `duration_undershoot_tolerance` 仍用于识别 TTS 失控（如合成时长超过 `target_duration` 40%）并触发重合成。
- 每 `tts.cache_clear_interval` 句调用一次 `release_memory()`。

**5.4 清单双写（F9，避免 3 小时单集 O(n²) 写放大）**

- `work/tts_manifest.jsonl`：每句完成即追加一行 JSON 并 `flush()`，为**恢复时的唯一真相来源**。
- `work/tts_manifest.json`：每 25 条与阶段结束时，用 JSONL 全量重建后原子写入（`TTSManifest` 快照，仅供外部查看与测试断言）。
- 断点续跑：启动时读取 JSONL，已 `qc_status in {"pass","compressed"}` 且 WAV 文件存在的 `turn_id` 直接跳过重合成（`"compressed"` 仅为 v0.2.x 遗留值，保留以兼容旧 workspace）；JSONL 末尾若存在半行（无换行结尾）则截断丢弃。

**5.5 QC 与 metrics**：每次合成记录 `result.real_time_factor`、`peak_memory_usage`、`token_count`，阶段结束时聚合为 `rtf_avg` / `peak_mem_mb` 写入 `stage_runs.metrics_json`。

**5.6 `dub probe-tts`（试听保险）**：对每位说话人各渲染 3 句（取该说话人 `text_zh` 最长的 3 个 turn）到 `work/probe/<SPEAKER_ID>_<turn_id>.wav`，不做质检门禁、不进 `tts_manifest.jsonl`，供人工在跑全量 TTS 前确认音色。

- v0.4.0 新增 `--modes native,xvector,icl,voxcpm2,voxcpm2-clone`：同一批句子按每条路线分别渲染到 `work/probe/<mode>/`，并打印 `elapsed(s) / audio(s) / rtf` 对比表，便于盲听验收后再决定默认引擎。

**5.7 提速：同一说话人批处理 + 说话人级并行（v0.3.3）**

> **背景**：`generate()` 一次只合成 1 句时，每生成一个语音 token 都要把 1.7B 权重从显存/内存读一遍（bs=1 受带宽限制），实测 M3 Pro 18GB 约 **22–40s/句**，模型自报 RTF 只有 0.05–0.24。**不改模型、不改 tokenizer、不改采样参数**就能大幅摊薄这份开销。

**(a) 批处理（`synthesize_batch`）**

```python
# 前置条件：整批必须共用同一个 ref_audio/ref_text（mlx-audio 的硬约束），
# 因此批处理只能在"同一说话人"内进行。
for result in model.batch_generate(
    texts=[item.text for item in items],
    ref_audio=str(items[0].ref_audio_path),
    ref_text=items[0].ref_text,
    lang_code=cfg.tts.lang_code,
    max_tokens=max(max_tokens_for(item.target_duration) for item in items),
    stream=False,
):
    audios[result.sequence_idx] = np.asarray(result.audio)   # 按序号归位
```

- native 路线的批处理改传 `voices=[...]` / `instructs=[...]`（每句各自的音色与风格），不传 `ref_audio`。`clone+xvector` 的 `supports_batch` 恒为 `False`，S5 自动逐句（可配合 `parallel_workers` 提速）。
- 批内每句仍需**逐句 QC**（阈值同 5.2），失败句只对该句换 seed 单句重试，不整批重跑。
- `tts.batch_size == 1` → 完全不进批处理路径（等价 v0.3.2 行为）。
- 引擎不支持 `synthesize_batch`（Mock/测试引擎）或整批只有 1 句时，自动走单句路径。
- 批处理整体抛错且 `tts.batch_fallback_to_single == true` → 该批 `WARN` 后退化为逐句。

**(b) 说话人级并行（worker 进程）**

- `tts.parallel_workers > 1` 且说话人数 > 1 时，按说话人切片，`multiprocessing` **spawn** 起 worker，每个 worker 各自加载模型、合成自己那一份，逐句 append 到 `work/tts_shards/<speaker>.jsonl`。
- 父进程职责：轮询 shard 行数聚合 `progress.json`（`done` = 各 shard 行数之和）、卡死判定（`tts.worker_stall_timeout_sec` 无新增 → `terminate()`）、进程退出后把 shard 合并进 `tts_manifest.jsonl`（按 `turn_id` 去重，末次为准）并删除 shard。
- worker 崩溃/被杀/卡死 → 该 worker 未完成的句子由父进程**串行补跑**（`batch_size` 照用），任务状态不受影响。
- 注入引擎（`TTSStage(engine=...)`，测试与 probe）或 `PODCASTDUB_DISABLE_MP=1` 时**强制单进程**（保证测试不加载真模型）。

**(c) 采用规则（写死在 SPEC，避免拍脑袋）**

`scripts/bench_tts_speed.py` 在同一批句子上跑 `single,b2,b4,b8,par2`，据实测数字决定：

- `tts.batch_size` = 同时满足下列三条的最大批大小，否则 `1`：
  1. 总墙钟 ≤ `single × 0.6`；
  2. `sim_mean` ≥ `single_sim - 0.03`；
  3. `f0_iqr` ≤ `single_iqr × 1.25`。
- `tts.parallel_workers` = `par2` 满足「总墙钟 ≤ `single × 0.75` 且无 OOM」→ `2`，否则 `1`。

**5.8 音质客观指标（`work/tts_quality.json`，v0.3.3）**

- **声纹相似度**：合成句与 `work/speaker_refs/<speaker>.wav` 分别过 wespeaker（`diarization.embedding_model`）取嵌入，算余弦；`sim_mean` 与 `sim_p10` 按说话人聚合。
- **基频稳定性**：逐句 `median_f0`（40ms 帧 / 20ms 步长 / 70–300Hz / 归一化自相关，RMS < 0.02 的帧丢弃），按说话人统计 `f0_median` 与 `f0_iqr`（越小越稳）。
- 抽样 `tts.quality.sample_turns` 句/说话人（均匀间隔）；`tts.quality.enabled == false` 时不产出、也不加载声纹模型。
- 只告警不阻断：低于 `similarity_warn` 或 IQR 超 `f0_iqr_warn_hz` 时写 `flags`，同时把整块 `quality` 写进 `stage_runs.metrics_json`。
- 逐句值回填 `TTSChunkResult.speaker_similarity` / `f0_median`（抽样句有值，其余为 `null`）。
- **v0.4.0 `native` 模式的音色漂移门禁**：native 用内置中文音色，与英文原声的 `sim_mean` 天然偏低，**不再**按 `similarity_warn` 告警；改以 `self_sim_mean`（每个抽样句与该说话人嵌入质心的余弦，`< tts.quality.self_similarity_warn` 记 `self_sim_low`）+ `f0_iqr` 作为稳定性判据。

### Stage 6: `s6_mastering.py` — 中文独立时间轴、混音与双语字幕

> **v0.3.0 铁律**：中文语速与英文本来就不同，**中文比英文短是正常的**。禁止把中文句钉在英文起点上、禁止为凑时间窗补静音、禁止为塞进时间窗变速。

**6.1 中文独立时间轴（纯函数 `compute_alignment_plan`，输入 `TranslatedTurn` 列表 + 实际合成时长，输出 `AlignmentPlan`）**

```python
cursor = 0.0
ordered = sorted(turns, key=lambda t: t.start)
for i, turn in enumerate(ordered):
    d = max(actual_duration[turn.turn_id], 0.0)          # TTS 实测时长，恒不变速
    items.append(AlignmentItem(turn.turn_id, cursor, cursor + d))
    cursor += d
    if i + 1 < len(ordered):
        pause = ordered[i+1].start - turn.end             # 原英文两句之间的真实停顿
        if ordered[i+1].speaker == turn.speaker:          # v0.4.0：同人衔接 vs 换人停顿
            cursor += clamp(pause, cfg.mastering.same_speaker_min_gap_sec,
                                   cfg.mastering.same_speaker_max_gap_sec)
        else:
            cursor += clamp(pause, cfg.mastering.min_turn_gap_sec, cfg.mastering.max_turn_gap_sec)

total_duration = items[-1].place_end + cfg.mastering.tail_pad_sec
english_span   = max(t.end) - min(t.start)
length_ratio   = total_duration / english_span
```

- 句间停顿取**原英文真实间隔**，并按是否换人夹在不同区间（v0.4.0）：
  - 同一说话人连续分块 → `[same_speaker_min_gap_sec, same_speaker_max_gap_sec]`（默认 `[0.15, 0.60]`），句内接续更紧；
  - 换人 → `[min_turn_gap_sec, max_turn_gap_sec]`（默认 `[0.25, 1.20]`），留出对话呼吸感。
- 首句从 `0.0s` 起；末尾留 `tail_pad_sec`（默认 `0.30s`）避免播放器截断尾音。
- 不读写文件、不调 ffmpeg：S6 与测试共用同一函数。
- `length_ratio > mastering.length_ratio_warn`（默认 `1.35`）时记 WARN「中文配音比原节目长 N%」；`< 0.5` 时 info 提示「中文信息密度高，正常」。**只观测，不介入**。

**6.2 播客音频导出**

- 背景混音门控（v0.4.0）：`audio_bg.wav` 存在**且**其 RMS ≥ `mastering.bg_min_rms_db`（默认 -40dB）才以 `bg_duck_db` 压低后回混；否则判定为 Demucs 的串音残影，跳过混音（否则中文下面垫着一层英文人声，听感就是"洋腔重影"）。`separation.mode=off` 或无 `audio_bg.wav` 时同样不混。
- 配音轨拼装（v0.4.0 播客级工艺），按 `AlignmentPlan` 的 `place_start` 逐句写入 44.1kHz 立体声 FLOAT 缓冲，长度 = `total_duration`。每句依次：
  1. `trim_edge_silence(audio, sr, trim_silence_db, trim_pad_ms)` 裁掉 TTS 首尾死寂（**先裁后量**：`AlignmentPlan` 用裁剪后的真实时长，否则尾静音会让句间空隙翻倍）；
  2. `resample_audio(audio, sr, 44100)` 抗混叠上采（线性插值会留阶梯与谐波镜像 = 金属味）；
  3. 说话人响度均衡：增益 = `speaker_level_target_db - active_rms_db`，夹在 `±speaker_level_max_gain_db`，并按峰值余量 `20·log10(0.99/peak)` 二次限幅（永远不会削波）；
  4. `apply_fade(audio, 44100, fade_in_ms, fade_out_ms)` 短淡入淡出，消除拼接咔嗒声。
  **无 time-stretch 步骤**。
- 两遍 `loudnorm` 保证响度准确：
  1. 测量：`ffmpeg -i mix.wav -af loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json -f null -`，用正则从 stderr 提取 `input_i` / `input_tp` / `input_lra` / `input_thresh` / `target_offset`（ffmpeg 的 JSON 每行带 `[Parsed_loudnorm_0 @ ...]` 前缀，不能直接 `json.loads`）；
  2. 应用：`-af loudnorm=I=-16:TP=-1.5:LRA=11:measured_I=<...>:measured_TP=<...>:measured_LRA=<...>:measured_thresh=<...>:offset=<...>:linear=true`。
  （`I/TP/LRA` 取自 `mastering.target_lufs` / `true_peak_db` / `loudness_range`）
- 导出 `dist/episode_zh.mp3`（`-c:a libmp3lame -b:a <mp3_bitrate>`），写入 ID3 封面（`work/cover.jpg`）与章节。

**6.3 章节与时间戳重映射（`utils/timeline.py`）**

- `remap_chapters(chapters, turns, plan, total)`：章节起点 = 覆盖该英文时刻的那一句在新轴上的 `place_start`；相邻章节若撞到同一句，顺延到下一个更晚的句起点；末章终点 = `total_duration`。结果严格单调、落在 `[0, total]` 内。
- `remap_turn_starts(plan)`：`turn_id -> place_start`，供 transcript 打时间戳。
- `strip_llm_timestamps(md)`：删除 LLM 在 `shownotes_md` 里自造的时间戳（Prompt 已被要求不输出时间，这里是二次保险）。
- S6 把结果写 `work/timeline.json`（S7 复用）：

  ```json
  {"total_duration": 117.7, "english_span_sec": 180.0, "length_ratio": 0.65,
   "chapters": [{"start_sec": 0.0, "end_sec": 9.72, "title": "..."}],
   "turns": {"1": 0.0, "2": 9.72}}
  ```

- ID3 `CHAP`/`CTOC` 使用重映射后的章节，**不使用** `chapters_zh` 的英文轴时间。

**6.4 字幕（三份 SRT + 一份 ASS）**

- `dist/subtitles_bilingual.srt`：每条两行（第 1 行中文，第 2 行英文），用于发行与校对。
- `dist/subtitles_zh.srt`、`dist/subtitles_en.srt`：单语版本。
- `dist/subtitles_bilingual.ass`：供播放器加载的双语样式字幕（v0.3.0 不再烧录），`Style` 使用 `mastering.subtitle_font`（`PingFang SC`），时间轴直接取 `place_start` / `place_end`。
  - 中文行**均分折行**（`ceil(len/limit)` 行，避免末行只剩 1 字）；英文行按 `subtitle_max_en_chars_per_line` 折行。
  - 版面：`ZH` 字号 56 / `MarginV=150`，`EN` 字号 38 / `MarginV=45`，两级分开排列，避免中英多行互相压字。

**6.5 不再产出视频（v0.3.0）**

紧凑时间轴与原视频时长必然不同（实测 180s 原片 → 117.7s 配音），任何"原视频 + 配音"的组合都会音画内容错位。因此：

- **删除**分支 A（原视频重封装）、分支 B（静态封面画布）、`build_static_cover_canvas()`、`time_stretch()`、`--no-video` 与 `mastering.render_video` 等全部视频配置项。
- `dist/` 产物只有：`episode_zh.mp3`、三份 SRT、`subtitles_bilingual.ass`、`transcript.md`、`shownotes.md`。
- 若将来需要视频，应按「逐句裁剪 + 变速 + 拼接」的分段时间重定时方案另行设计（Phase 2）。

**6.6 metrics**：`length_ratio`、`turns`、`elapsed_sec`、`device` 写入 `stage_runs.metrics_json`。

### Stage 7: `s7_archive_pub.py` — 本地归档与小宇宙 RSS 自动上线

- 总是生成 `dist/transcript.md`（Obsidian YAML Frontmatter：`episode_id`、`title_en`、`title_zh`、`source_uri`、`channel_name`、`duration_sec`、`upload_date`、`source_type`、tags）与 `dist/shownotes.md`（`summary_zh` + `strip_llm_timestamps(shownotes_md)` + `## 章节`（取 `work/timeline.json` 重映射后的真实时间）+ `原节目` + `disclaimer_footer`）。
- 两者的时间戳一律取 `work/timeline.json`（缺失时回退 `turn.start`，兼容旧 workspace）。
- `publisher.enabled == true` 时通过 `boto3` 上传 MP3、封面与 `feed.xml`（v0.3.0 不再有 MP4）：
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
| `dub add <uri> [--latest N] [--match <kw>] [--force] [--section a-b] [--cookies-from-browser <spec>] [--cookies <path>] [--json]` | 自动识别本地文件、播客 RSS Feed 或单集 URL；支持从 RSS 批量发现最新 `N` 条（默认 `1`）或按关键词过滤后写入 SQLite。`source_uri` 已存在时打印既有 `episode_id` 并跳过（`--force` 可强制重新入队，仅重置该条）。下载恒只取音轨（见 5.2 节）；`--section a-b` 只下载片段（yt-dlp `--download-sections`，单位秒，也接受 `MM:SS` 形式）。`--cookies-from-browser <spec>` / `--cookies <path>` 为**反爬凭证**（v0.3.1，互斥；默认不读浏览器数据），入队时写入 `episodes.cookies_mode` 供 Stage 1 使用。`--json` 输出解析列表 `[{episode_id, added, reason, source_uri, title_en, status, workspace_path}]`：重复入队时 `added=false, reason="duplicate"` 并带上既有 `episode_id`，因此**每次 `dub add` 都能拿到可用于后续 `status/run/retry/rm` 的 id**（人类输出末尾也会打印 `下一步：dub status <id>`）。 |
| `dub list [--status <s>] [--json]` | 使用 `rich` 表格展示任务的 ID、标题、状态、当前阶段、时长、`has_video`（源是否视频）与 `publish_status`。`--status` 只取 `pending`/`running`/`completed`/`failed` 之一（其他值退出码 `2`）。终端宽度 < 128 列时自动切换为「`episode_id` + 状态/阶段/时长」的紧凑行式视图，保证 `episode_id` 始终完整可复制；`--json` 输出纯 JSON（不经 rich 折行）。 |
| `dub run [--id <episode_id>] [--until <s1..s7>] [--jobs 1] [--section a-b] [--asr auto\|captions\|whisper] [--no-caffeinate]` | 串行消费指定任务或所有 `pending` 任务；自动跳过已完成阶段；每 `pipeline.heartbeat_sec` 秒写一次 `work/progress.json`。`--jobs` 仅接受 `1`（>1 直接报错退出码 `2`）。`--asr` 单次覆盖 `asr.source`（不落库），非法值退出码 `2`。 |
| `dub status <episode_id>` | 打印 `work/progress.json` 内容（阶段、进度、ETA）与最近若干条 `stage_runs` 的 `metrics_json` 摘要。 |
| `dub probe-tts --id <episode_id> [--turns-per-speaker 3] [--modes native,xvector,icl,voxcpm2]` | 对每位说话人渲染试听样音到 `work/probe/`（见 5.6 节 Stage 5），不写清单、不做质检门禁；`--modes` 时按每条路线分别渲染到 `work/probe/<mode>/` 并打印耗时/RTF 对比表。 |
| `dub retry <episode_id> [--from <s1..s7>] [--until <s1..s7>] [--asr auto\|captions\|whisper]` | **同时清理**该阶段及之后的所有产物文件（`stages/base.py::clean_from`），再重新执行；`--until` 可只跑到指定阶段。`--asr whisper` + `--from s2` 是字幕不可信时的标准逃生路径（同时清掉 `work/captions_repaired.json`）。 |
| `dub publish <episode_id>` | 单独重新触发 Stage 7（修改 `shownotes.md` 后重推 RSS）。 |
| `dub rm <episode_id> [--yes] [--keep-files] [--force]` | 删除任务：先删 `stage_runs` 与 `episodes` 行，再删 workspace 目录并报告释放空间。`status=running` 时默认拒绝（需 `--force`）；`workspace_path` 解析后若越出 `workspace_dir` 一律拒绝（退出码 `2`）；`--keep-files` 只删记录；无 `--yes` 时交互确认。 |
| `dub clean-work <episode_id>` | 安全清理 `work/` 下的大体积中间 WAV（仅允许对 `completed` 任务执行；保留 `meta.json`、`tts_manifest.jsonl`、`progress.json`）。**注意它会连 `work/tts/` 逐句音频一起删**，之后想只重跑 S6 就必须先重跑 S5；若想保留"改母带 3 分钟出片"的能力，就手工只删 `demucs/`、`voice_track.wav`、`mix.wav`、`audio_*` 这些真正的中间件（本集实测 5.6 GB → 412 MB，`work/tts/` 与全部 json 保留）。 |

**7.x 运维注意（v0.4.0 实测踩到）**

- **`PODCAST_DUB_SETTINGS` 指向副本时，副本目录必须自带 `config/` 与 `prompts/`**：`glossary_path` / `prompts_dir` 是相对 settings 文件解析的，缺了会在建 context 阶段就 `FileNotFoundError`，且**一步流水线都没跑就退出**（看起来像"跑完了但没产物"）。做 A/B 副本时用 `cp -R config prompts <副本>/`。
- **`retry --from sN` 会删掉 sN 及之后的全部产物**（含 `dist/`）。做"同一集多方案对比"时，先把要保留的成品拷到 `work/ab_*/` 之类**不在 `STAGE_ARTIFACTS` 清单里的目录**，否则会被连带删除。
- 参考音与 `work/tts/` 是重跑成本最高的两项（S3 ≈ 1-2 分钟、S5 ≈ 35-70 分钟），清理时优先保它们。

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
| S5 TTS 合成 + 质检 | **实测 M3 Pro 18GB（v0.3.3，70 分钟全集 379 句）：935s ≈ 2.47s/句**（`batch_size=16`）；单句模式基线 5.2s/句 → 约 33 分钟 | `batch_size`/`workers`/`rtf_avg`/`peak_mem_mb`/`quality` 写入 metrics |
| S6 时间轴 + 混音 + 字幕 | 1–3 min | v0.3.0 不再编码视频，明显变快 |
| S7 归档 + 上传 | < 2 min | 本地上传受带宽限制 |

判据：某阶段墙钟超过上表上限 3 倍且 `progress.json.done` 长时间不变 → 视为疑似卡死，日志提示用户用 `dub status` 检查。

> **S5 性能现状（v0.3.3 实测，M3 Pro 18GB）**
>
> | 配置 | 24 句基准墙钟 | 句均 | RTF | 相对加速 | `sim_mean` |
> | :--- | ---: | ---: | ---: | ---: | ---: |
> | `single`（batch=1） | 125.2s | 5.2s | 0.92 | 1.00× | 0.639 |
> | `b2` | 85.7s | 3.6s | 0.64 | 1.46× | 0.610 |
> | `b4` | 73.9s | 3.1s | 0.52 | 1.69× | 0.633 |
> | `b8` | 59.8s | 2.5s | 0.44 | 2.09× | 0.631 |
> | `par2`（双进程） | 129.4s | 5.4s | 0.90 | 0.97× | 0.633 |
>
> 批大小标定（48 句，同一批句子、同一参考音，两次独立测量）：
>
> | 对比 | 第 1 次 | 第 2 次 | 结论 |
> | :--- | ---: | ---: | :--- |
> | `b8` → `b16` | 207.7s → 145.4s（1.43×） | 153.0s → 129.0s（1.19×） | b16 稳定更快，幅度 1.2–1.4× |
> | `b16` → `b24` | 145.4s → 116.9s（1.24×） | — | 更大仍有收益，但 padding 浪费从 8.1% 升到 12.7% |
>
> - **全集实跑**（379 句，`batch_size=16`）：S5 **935s（2.47s/句）**，QC 失败 0；音质 `sim_mean` 0.636/0.648，`f0_iqr` 14.0/13.1 Hz。
> - 全集逐轮 wall-clock 有 ~10% 抖动（batch=8 那轮 388 句 871s = 2.24s/句），因此**采用决定只看同批 A/B**，不看跨轮绝对值。
> - **双进程在本机没有收益**（0.97×）：两个 MLX 进程抢同一块 GPU 的显存带宽，反而互相拖慢，因此 `parallel_workers` 默认取 `1`，仅在「批处理拿不到收益」时才值得尝试。
> - **历史 22–40s/句的观测已被推翻**：那批数字来自 60–180s 片段的早期试跑，固定开销（模型加载/JIT 预热/上一阶段的 torch 常驻）被少数几句摊不平；在完整单集上单句基线其实是 5.2s/句。
> - 剩余优化方向（未做）：`stream=True` + 固定 `streaming_context_size`；`mx.compile` 包 talker step（需改库）；0.6B 模型（会牺牲音色，已否决）。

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

### 9.2 `prompts/pass2_translate.md`（Stage 4 Pass 2：批翻译与口语化）

> **v0.4.0 变更**：字数从「绝对红线」降级为「目标字数参考」。旧提示词要求模型为凑字数把句子砍成电报体，是"抖、像电报"听感的直接来源之一。

```markdown
你是一位顶级的中文科技/商业播客配音编剧。你的任务是将英文 1v1 访谈字幕翻译为**适合中文配音朗读、自然中英混读、贴合原说话时长的中文对谈口语**。

### 核心翻译原则
1. **自然对谈口语（最高优先级）**：像两位聪明的中文科技从业者在播客里聊天，沉稳、流畅、有呼吸感。严禁播音腔、书面翻译腔和机械直译。宁可略微超出字数，也不要写成电报式的短句（例如把一句完整的话压成「人类时代终结。」）。
2. **自然的对话衔接**：中文播客里会自然出现「所以」「其实」「你看」「我是说」「对吧」这类衔接词和语气词。该用就用，它们让口译听起来像人说话；但不要为了凑字数注水。
3. **自然中英夹杂**：严格遵守输入提供的 `glossary` 术语表。高频英文术语（如 LLM、PMF、Agent、Scaling Law、ARR、GPU、OpenAI 等）直接保留英文；其余内容用自然中文意译。
4. **人名与地名**：生僻的英文人名/地名翻成顺口的中文音译，或保留常见科技圈写法。
5. **字数参考（不是绝对红线）**：每条输入有 `max_zh_chars`（1个汉字=1字，1个英文单词=1.5字，标点不计）。优先保自然口语与信息完整；明显冗长时再删减英文口语废话，合并重复表达，但**绝不能**牺牲核心观点与逻辑转折。
6. **上下文连贯**：参考 `readonly_context` 保持代词指代、人称与情绪一致，但**只翻译 `turns_to_translate` 中的条目**。
7. **标点服务于朗读**：适当使用逗号、问号、感叹号。**禁止**输出省略号 `……`、成串破折号 `——`、括号注释（如 `(笑)`）、Markdown 符号、换行或引号套引号。
8. **数字与符号写成口语**：`2026年`→「二零二六年」，`50%`→「百分之五十」，`$100`→「一百美元」。

### 输出格式要求
严格输出一个 JSON 对象，格式如下，不得漏掉、合并或修改任何 `turn_id`：
{
  "translations": [
    {"turn_id": 101, "text_zh": "中文混读译文"},
    {"turn_id": 102, "text_zh": "中文混读译文"}
  ]
}
```

> **v0.3.0**：原 9.3 `prompts/compress_turn.md`（单句超时长精简）已随压缩机制一并删除，`prompts/` 目录只保留 `pass1_profile.md` 与 `pass2_translate.md`。

---

## 10. `pyproject.toml` 规范与 `dub doctor` 环境自检

### 10.1 `pyproject.toml` 完整定义

```toml
[project]
name = "podcast-dub"
version = "0.3.0"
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
4. **`yt_dlp` 可用性**：先 `importlib.import_module("yt_dlp")`（缺失 → `FAIL`），再真实执行 `python -m yt_dlp --version` 并在明细里打印**版本号**（v0.3.1；旧实现读 `module.version.__version__` 属性但该属性不存在，导致检查恒定通过、看不到真实版本）。
5. **下载凭证（v0.3.1）**：`ingest.cookies_from_browser` 已配置 → `PASS`（显示 `browser:<spec>`）；`cookies_file` 已配置但文件不存在 → `FAIL`；两者为空 → `WARN`（提示「YouTube 反爬时加 `--cookies-from-browser chrome`」）。未配置**不算**失败，因为多数 URL 不需要 cookie。
6. **核心 AI 与播客库导入**：依次 `importlib.import_module` 检查 `mlx.core`、`mlx_whisper`、`mlx_audio`、`demucs`、`pyannote.audio`、`sklearn`、`feedparser`。任意缺失标 `FAIL`。
7. **必需环境变量**：检查 `LLM_API_KEY` 与 `HF_TOKEN` 非空（绝不打印明文值，仅显示已设置/缺失）。缺失标 `FAIL`（附带 Pyannote Hugging Face 协议同意指引）。
8. **workspace 磁盘空间**：`shutil.disk_usage(cfg.workspace_dir)`，剩余 < `doctor.min_free_disk_gb` GB 标 `WARN`（3 小时单集峰值占用可达 10–15 GB）。
9. **配置合法性**：`0 <= mastering.min_turn_gap_sec <= max_turn_gap_sec <= 5.0` 否则 `FAIL`；`0 <= tail_pad_sec <= 2.0` 否则 `FAIL`；`diarization.num_speakers in {2,3}` 否则 `FAIL`。
10. **发布器凭证（条件检查）**：仅当 `settings.yaml` 中 `publisher.enabled == true` 时，检查 `S3_ACCESS_KEY_ID`、`S3_SECRET_ACCESS_KEY` 与 `public_base_url` 非空；否则显示 `SKIP (publisher disabled)`。
11. **`--deep` 附加检查**（默认关闭）：真实实例化 `pyannote/speaker-diarization-3.1` 与 `mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16`（仅 `load()` 后立即 `unload()`），确认权重可下载、`HF_TOKEN` 有效、显存可容纳。任何异常标 `FAIL` 并打印异常的末行。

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
| 22 | 句间停顿下限 | `0.20s` | `mastering.min_turn_gap_sec` | S6 |
| 23 | 句间停顿上限 | `1.50s` | `mastering.max_turn_gap_sec` | S6 |
| 24 | 末尾留白 | `0.30s` | `mastering.tail_pad_sec` | S6 |
| 25 | 中文/英文总长告警比 | `1.35x` | `mastering.length_ratio_warn` | S6 |
| 26 | 背景压低 | `-20.0 dB` | `mastering.bg_duck_db` | S6 |
| 27 | 响度目标 | `-16 LUFS` / TP `-1.5 dBTP` / LRA `11` | `mastering.target_lufs` / `true_peak_db` / `loudness_range` | S6 |
| 28 | 中文字幕单行上限 | `18` 字 | `mastering.subtitle_max_zh_chars_per_line` | S6 |
| 29 | 心跳间隔 | `30s` | `pipeline.heartbeat_sec` | 全阶段 |
| 30 | 声纹嵌入窗口 | `2.0s`（每 turn 1 个居中窗口） | `diarization.embed_window_sec` / `embed_windows_per_turn` | S2 |
| 31 | 每类最少样本数 | `2`（不足则退化为单说话人） | 由 `diarization.num_speakers` 与样本数推导 | S2 |
| 32 | 重试种子步长 | `+1/次` | `tts.seed` | S5 |
| 33 | 下载超时 | `1800s` | `ingest.download_timeout_sec` | S1 |
| 34 | 下载 socket 超时 | `30s` | `ingest.socket_timeout_sec` | S1 |
| 35 | 整集下载体积下限 | `1048576` 字节 | `ingest.min_media_bytes` | S1 |
| 36 | 片段时长覆盖率下限 | `0.9` | `ingest.section_duration_ratio_min` | S1 |
| 37 | 下载重试次数 | `3` | `ingest.download_retries` | S1 |
| 38 | 字幕覆盖率下限 | `0.45` | `asr.captions_min_coverage` | S2 |
| 39 | 字幕词密度下限 | `60 wpm` | `asr.captions_min_words_per_min` | S2 |
| 40 | 字幕拉丁字母比下限 | `0.55` | `asr.captions_min_latin_ratio` | S2 |
| 41 | 字幕修复批大小 | `40` 段/次 | `asr.captions_repair_batch` | S2 |
| 42 | 语义质检否决比 | 过半（`0.5`，代码常量） | `QUALITY_VETO_RATIO` | S2 |
| 43 | 同说话人批处理大小 | `4` 句/前向（`1` = 关闭） | `tts.batch_size` | S5 |
| 44 | 说话人级并行进程数 | `2`（`1` = 单进程） | `tts.parallel_workers` | S5 |
| 45 | 批处理失败退化 | `true` | `tts.batch_fallback_to_single` | S5 |
| 46 | worker 卡死判定 | `600s` 无新增产物 | `tts.worker_stall_timeout_sec` | S5 |
| 47 | 音质抽样句数 | `40` 句/说话人 | `tts.quality.sample_turns` | S5 |
| 48 | 声纹相似度告警线 | `0.45` | `tts.quality.similarity_warn` | S5 |
| 49 | 基频 IQR 告警线 | `30.0 Hz` | `tts.quality.f0_iqr_warn_hz` | S5 |
| 50 | 批处理采用门槛 | 提速 `≥1.67×` 且 `sim_mean` 下降 `≤0.03`、`f0_iqr ≤1.25×` | `scripts/bench_tts_speed.py`（代码常量） | S5 |
