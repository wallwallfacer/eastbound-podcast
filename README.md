# PodcastDub

英文长访谈（1–3 小时，视频或纯音频播客）全自动中文译制流水线，跑在 Apple Silicon Mac 上：
本地开源模型做分离 / 转写 / 说话人分离 / 零样本跨语种克隆配音，LLM 做两阶段翻译与控字数，
最后产出**按中文自然节奏紧凑拼接**的 MP3 + 三份字幕 + ASS + Markdown + 标准播客 `feed.xml`。

- 规格（单一事实来源）：[`docs/podcastdub_technical_product_specification.md`](docs/podcastdub_technical_product_specification.md)
- 实施计划：[`docs/podcastdub_implementation_plan_for_coding_agent.md`](docs/podcastdub_implementation_plan_for_coding_agent.md)

## 安装

```bash
uv sync                                   # 建 .venv 并装依赖
uv run dub doctor                         # 自检（无 FAIL 即可）
```

想让 `dub` 全局可用（任意目录直接敲）：

```bash
ln -sf "$PWD/.venv/bin/dub" ~/.local/bin/dub
```

该链接始终跟随本仓库的 venv；配置定位顺序为 **当前目录 → 源码树 `config/settings.yaml`**，
也可用 `PODCAST_DUB_SETTINGS=/abs/path/settings.yaml` 强制指定。
配置里的相对路径（`workspace_dir` / `db_path` / `glossary_path` / `prompts_dir`）一律**锚定项目根**，
因此在哪个目录执行 `dub` 都读写同一份 workspace 与数据库。

> 不用 `uv tool install`：它会给 torch/demucs/mlx-audio 另建一套隔离环境，等于重装几 GB 依赖。

## 快速开始

```bash
uv sync
cp .env.example .env                 # 填 LLM_API_KEY（或 GRABGPT_API_KEY）/ HF_TOKEN / S3 凭证
cp config/settings.yaml config/settings.local.yaml   # 可选：改阈值
uv run dub doctor
uv run dub add "https://x.com/.../status/123/video/1" --section 14-74
uv run dub list
uv run dub run --id <episode_id> --section 14-74 --no-caffeinate
```

产物在 `workspace/<episode_id>/dist/`：

```text
dist/
├── episode_zh.mp3            # 中文配音（ID3 封面 + 章节）
├── subtitles_bilingual.srt   # 双语两行式
├── subtitles_zh.srt / subtitles_en.srt
├── subtitles_bilingual.ass   # 双语样式字幕（播放器可直接加载）
├── transcript.md             # Obsidian Frontmatter + 逐 turn 中英对照
└── shownotes.md
```

## 命令

| 命令 | 说明 |
| :--- | :--- |
| `dub doctor [--deep]` | 环境自检（ffmpeg 滤镜/编码、库导入、环境变量、磁盘、配置合法性） |
| `dub add <uri> [--latest N] [--match kw] [--force] [--section a-b] [--json]` | 发现并入库，**返回 `episode_id`**（`--json` 便于脚本接力；重复时返回既有 id） |
| `dub list [--status pending\|running\|completed\|failed] [--json]` | 任务表（窄终端自动切紧凑视图，id 始终完整） |
| `dub run [--id] [--until sN] [--jobs 1] [--section a-b] [--no-caffeinate]` | 执行流水线（30s 心跳写 `work/progress.json`） |
| `dub status <id>` | 心跳 + 各阶段 metrics |
| `dub probe-tts --id <id>` | 每位说话人 3 句试听样音（全量 TTS 前的保险） |
| `dub retry <id> --from sN [--until sM]` | 清理下游产物并从 sN 重跑 |
| `dub publish <id>` | 单独重跑 Stage 7 |
| `dub rm <id> [--yes] [--keep-files] [--force]` | 删除任务（DB 记录 + workspace 目录），报告释放空间 |
| `dub clean-work <id>` | 清理已完成任务的大体积中间 WAV |

## 七阶段

| 阶段 | 做什么 | 关键实现 |
| :--- | :--- | :--- |
| S1 ingest | 多源拉取 + 16k/44.1k 标准化 | `yt-dlp`（恒音轨 + 顺带下源码字幕，支持 `--section` 片段）、`feedparser`、本地文件 |
| S2 asr+diarize | Demucs 分离 + 转写 + 说话人分离 | 有源码字幕则跳过 Whisper（字幕过门限 + LLM 补标点）| Demucs 子进程（MPS→CPU 回退）；pyannote 声纹嵌入（2s 短窗）+ 全局 KMeans |
| S3 ref mining | 每人 10–15s 黄金参考音 | 打分式挑选 + 三级兜底（`ref_fallback`） |
| S4 translate | 两阶段翻译 + 字数预算闭环 | Pass1 建档 / Pass2 批翻译 / 超限反馈重试 / 从句裁剪 |
| S5 tts | Qwen3-TTS 克隆合成 + 质检自愈 | 显式 `lang_code`、禁 `speed`、JSONL 断点续跑、时长偏离换 seed 重合成 |
| S6 mastering | 中文独立时间轴 + 混音 + 字幕 | 句间只留原英文停顿（0.20–1.50s）/ 不变速 / 两遍 loudnorm / 章节重映射 |
| S7 archive+pub | Markdown 归档 + S3/R2 + feed.xml | 幂等上传（etag+size）、`email.utils` pubDate |

## 时间轴：中文按自己的语速走

英文句 10s、中文只要 5s 时，**不会**再补 5s 静音（那是 v0.2.1 的行为，实测静音占 38%）。现在的规则：

```
旧：中文钉在英文起点上，差额全变成静音
EN  ┃句1████████┃          ┃句2██████████┃
ZH  ┃███┃------ 8.3s 死静音 ------┃████┃

新：紧凑拼接，句间只保留原英文真实停顿（夹在 0.20–1.50s）
EN  ┃句1████████┃ ␣0.6s ┃句2██████████┃
ZH  ┃███┃ ␣0.6s ┃████┃ ␣0.2s ┃██████┃
```

同一 180s 片段：音频 175.5s → **117.8s**，语音占比 62% → **92%**，最大句间静音 8.34s → **1.50s**。

> 因此**不再产出 MP4**：紧凑时间轴与原视频时长必然不同，音画无法对齐。视频交付留给 Phase 2 的逐句分段时间重定时方案。

## 实测性能（M3 Pro / 18GB，真实素材）

| 阶段 | 60s 片段 | 120s 片段 |
| :--- | :--- | :--- |
| S1 | 25s（含下载） | 30s |
| S2 分离+转写+分离 | 23s | 45s |
| S4 翻译 | 18s | 35s |
| S5 TTS | 7 句 / 47s 纯合成 | 14 句 / **667s** |
| S6 混音+字幕 | 12s | 21s |

> **S5 提速（v0.3.3）**：同一说话人的句子走批处理（`tts.batch_size`，默认 16）。
> 同批 48 句实测：`b8` 153.0s → `b16` 129.0s（1.19×；另一轮独立测量为 1.43×），单句基线 5.2s/句；
> 全集 379 句实跑 935s ≈ 2.47s/句。音质指标同步产出到
> `work/tts_quality.json`（声纹相似度 + 基频 IQR）。双进程（`parallel_workers`）在本机无收益，默认 1。
> 基准脚本：`uv run python scripts/bench_tts_speed.py --episode-id <id> --turns 12`。

> 注：下载本来就是纯音频（`bestaudio[ext=m4a]/bestaudio/best`），字幕通道只省 S2 里的 Whisper（约 5–10 分钟/1 小时素材），**Demucs 仍照跑**（S6 需要 `audio_bg.wav` 做背景压低）。

## 下载被反爬拦住怎么办

YouTube 等平台会返回 `Sign in to confirm you're not a bot`。PodcastDub 的下载失败信息会直接给出三条处理路径：

```bash
# 1. 用浏览器已登录的 cookie（推荐；只在显式传旗标时才读取浏览器数据）
uv run dub add "<url>" --cookies-from-browser chrome

# 2. 用导出的 cookies.txt
uv run dub add "<url>" --cookies ~/cookies.txt

# 3. 或者先手动下载，再交给 dub 处理本地文件
uv run dub add /path/to/video.mp4
```

其它相关配置（`config/settings.yaml`）：

| 键 | 默认 | 说明 |
| :--- | :--- | :--- |
| `ingest.cookies_from_browser` / `cookies_file` | `null` | 反爬凭证；`dub add` 的旗标会按集写入 `episodes.cookies_mode` |
| `ingest.user_agent` | `null` | `null` = 不覆盖，由 yt-dlp 按平台选择（写死 UA 反而容易被判异常） |
| `ingest.download_timeout_sec` | `1800` | 下载子进程超时，超时后 kill 并清理 `.part` |
| `ingest.use_system_proxy` | `true` | 公司代理截断 CDN 时改 `false` 直连 |
| `ingest.min_media_bytes` | `1048576` | 整集下载体积下限（片段改查时长覆盖率） |
| `ingest.fetch_subtitles` | `true` | 下载音频时顺带拉源码字幕（`work/captions/`），供 S2 跳过 Whisper |
| `ingest.subtitle_langs` / `subtitle_format` | `en.*` / `json3/vtt/srt/best` | 字幕语言与格式优先级（json3 含逐词时间戳，故不做 `--convert-subs`） |
| `asr.source` | `auto` | `auto` 有可用字幕就用，否则 Whisper；`captions` 强制（缺失即报错）；`whisper` 强制转写 |

每次下载成功都会写 `work/download_meta.json`（体积/时长/凭证/yt-dlp 版本/耗时/字幕判定），排障时先看它。

### 字幕优先通道（v0.3.2）

```text
S1 下 m4a + 字幕 → S2 逐词时间轴去重 → 门槛(覆盖率/词密度/拉丁比，纯 Python)
                → 唯一一次 LLM：补标点 + 改明显误听 + 轻度润色 + 语义质检
                → turn 切分 → 声纹分离（与 Whisper 路径同一个出口）
```

字幕不达标（无字幕 / 覆盖太低 / 非英文 / LLM 报乱码过半 / 修复全失败且无标点）时**自动回退 Whisper**；
想强制某集走 Whisper：`uv run dub retry <id> --from s2 --asr whisper`。

`--section` 片段模式下字幕是整集绝对时间，会自动减去片段起点并裁到媒体时长。
每次下载的判定结果在 `work/download_meta.json` 的 `captions` 块，`dub status <id>` 的 S2 metrics 里能看到 `asr_source`。

## 依赖与环境注意

- `ffmpeg` 需要带 `loudnorm` 与 `h264_videotoolbox`（`doctor` 会校验）。若系统 ffmpeg 是精简构建，
  程序会自动使用 `imageio-ffmpeg` 提供的静态构建。
- `pyannote.audio 3.x` 需要 `torchaudio < 2.9`（`AudioMetaData` 在 2.9 被移除），依赖已钉住。
- 没有 `HF_TOKEN` 时，官方 pyannote 说话人管线不可用，程序自动使用**声纹嵌入**路径
  （`pyannote/wespeaker-voxceleb-resnet34-LM` + 全局聚类），配置项 `diarization.engine`。

## 测试

```bash
uv run pytest -q            # 148 用例，全部离线（Mock LLM/TTS/Demucs + ffmpeg 合成音频）
```

真机端到端冒烟（需要下载模型与真实 key）由用户执行：`bash scripts/smoke_90s.sh --url <链接> --section 14-74`。
