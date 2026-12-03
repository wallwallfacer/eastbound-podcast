# PodcastDub

英文长访谈（1–3 小时，视频或纯音频播客）全自动中文译制流水线，跑在 Apple Silicon Mac 上：
本地开源模型做分离 / 转写 / 说话人分离 / 零样本跨语种克隆配音，LLM 做两阶段翻译与控字数，
最后合成音画对齐的 MP3 + MP4 + 三份字幕 + Markdown + 标准播客 `feed.xml`。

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
├── episode_zh.mp4            # 替换音轨 + 烧录双语硬字幕（render_video=false 时跳过）
├── subtitles_bilingual.srt   # 双语两行式
├── subtitles_zh.srt / subtitles_en.srt
├── transcript.md             # Obsidian Frontmatter + 逐 turn 中英对照
└── shownotes.md
```

## 命令

| 命令 | 说明 |
| :--- | :--- |
| `dub doctor [--deep]` | 环境自检（ffmpeg 滤镜/编码、库导入、环境变量、磁盘、配置合法性） |
| `dub add <uri> [--latest N] [--match kw] [--no-video] [--force] [--section a-b] [--json]` | 发现并入库，**返回 `episode_id`**（`--json` 便于脚本接力；重复时返回既有 id） |
| `dub list [--status pending\|running\|completed\|failed] [--json]` | 任务表（窄终端自动切紧凑视图，id 始终完整） |
| `dub run [--id] [--until sN] [--jobs 1] [--no-video] [--section a-b] [--no-caffeinate]` | 执行流水线（30s 心跳写 `work/progress.json`） |
| `dub status <id>` | 心跳 + 各阶段 metrics |
| `dub probe-tts --id <id>` | 每位说话人 3 句试听样音（全量 TTS 前的保险） |
| `dub retry <id> --from sN [--until sM]` | 清理下游产物并从 sN 重跑 |
| `dub publish <id>` | 单独重跑 Stage 7 |
| `dub rm <id> [--yes] [--keep-files] [--force]` | 删除任务（DB 记录 + workspace 目录），报告释放空间 |
| `dub clean-work <id>` | 清理已完成任务的大体积中间 WAV |

## 七阶段

| 阶段 | 做什么 | 关键实现 |
| :--- | :--- | :--- |
| S1 ingest | 多源拉取 + 16k/44.1k 标准化 | `yt-dlp`（支持 `--section` 片段）、`feedparser`、本地文件 |
| S2 asr+diarize | Demucs 分离 + Whisper 转写 + 说话人分离 | Demucs 子进程（MPS→CPU 回退）；pyannote 声纹嵌入（2s 短窗）+ 全局 KMeans |
| S3 ref mining | 每人 10–15s 黄金参考音 | 打分式挑选 + 三级兜底（`ref_fallback`） |
| S4 translate | 两阶段翻译 + 字数预算闭环 | Pass1 建档 / Pass2 批翻译 / 超限反馈重试 / 从句裁剪 |
| S5 tts | Qwen3-TTS 克隆合成 + 质检自愈 | 显式 `lang_code`、禁 `speed`、JSONL 断点续跑、按对齐计划触发压缩 |
| S6 mastering | 三级对齐 + 混音 + 字幕 + 视频 | 静音借用 0.40s / 变速 0.90–1.25 / 全局 drift 校正 / 两遍 loudnorm |
| S7 archive+pub | Markdown 归档 + S3/R2 + feed.xml | 幂等上传（etag+size）、`email.utils` pubDate |

## 实测性能（M3 Pro / 18GB，真实素材）

| 阶段 | 60s 片段 | 120s 片段 |
| :--- | :--- | :--- |
| S1 | 25s（含下载） | 30s |
| S2 分离+转写+分离 | 23s | 45s |
| S4 翻译 | 18s | 35s |
| S5 TTS | 7 句 / 47s 纯合成 | 14 句 / **667s** |
| S6 混音+字幕+视频 | 12s | 21s |

> ⚠️ **S5 是当前瓶颈**：`mlx-audio` 的 Qwen3-TTS 每次 `generate()` 约 25–40s（模型自报 RTF 0.05–0.24，开销在库内部）。
> 1 小时单集大约需要 2.5–4 小时。Phase 2 优化方向：长度分桶批处理、`stream=True` 固定上下文、换 0.6B 模型、先出字幕稿再夜间跑 TTS。

## 依赖与环境注意

- `ffmpeg` 必须带 `ass` 滤镜与 `h264_videotoolbox`（`doctor` 会校验）。若系统 ffmpeg 是精简构建，
  程序会自动使用 `imageio-ffmpeg` 提供的静态构建（含 libass）。
- `pyannote.audio 3.x` 需要 `torchaudio < 2.9`（`AudioMetaData` 在 2.9 被移除），依赖已钉住。
- 没有 `HF_TOKEN` 时，官方 pyannote 说话人管线不可用，程序自动使用**声纹嵌入**路径
  （`pyannote/wespeaker-voxceleb-resnet34-LM` + 全局聚类），配置项 `diarization.engine`。
- `rubberband` CLI 缺失时变速自动降级为 `ffmpeg atempo`（保音调）。

## 测试

```bash
uv run pytest -q            # 71+ 用例，全部离线（Mock LLM/TTS/Demucs + ffmpeg 合成音频）
```

真机端到端冒烟（需要下载模型与真实 key）由用户执行：`bash scripts/smoke_90s.sh --url <链接> --section 14-74`。
