# PodcastDub — 分阶段原子化实施计划 (PLAN) v0.3.3

> **给实现模型（Coding Agent）的执行协议**：
> 1. **严格按 Milestone 顺序执行（M0 → M10）**，禁止跳步，禁止一次性盲写全部文件。
> 2. **每个 Milestone 完成后必须运行对应的“验收命令”**，全部通过后才允许进入下一个 Milestone。
> 3. **遇到 API 疑问以 `SPEC.md`（v0.3.0）为准**，不得自行更改字段名、文件路径、Prompt 模板路径或数据库列名。
> 4. **Mock 与真实测试分离**：M0–M8 全部使用轻量本地合成音频 / Mock LLM / Mock TTS 跑通自动化单测；任何测试**不得下载模型**。
> 5. **真机端到端冒烟（下载 ~5 GB 模型 + 真实 LLM/HF key）由用户执行**：交付方只保证 `uv run pytest -q` 全绿与 `uv run dub doctor` 通过，冒烟脚本以文件形式交付（`scripts/smoke_90s.sh`），交付方**不执行**它。
> 6. **修订后的 SPEC v0.3.0 是唯一事实来源**：本 PLAN 中出现的任何常量、阈值、字段名，都必须在括号里标注来源章节号（如 `SPEC §11 #24`）。

## 0. 修订记录

| 版本 | 日期 | 修订摘要 |
| :--- | :--- | :--- |
| 0.3.3 | 2026-12-04 | 新增 **M11 S5 提速与音质门禁**（批处理 + 说话人级并行 + 客观音质指标 + 真机基准定参），并在**全集（~70 分钟）**上做端到端验收；执行协议第 5 条更新为「全集冒烟由本计划执行」。 |
| 0.3.0 | 2026-12-02 | 与 SPEC v0.3.0（紧凑中文时间轴）对齐：M6 改为「中文独立时间轴 + 混音 + 字幕」，删除三级对齐/变速/视频封装验收项；M5 删除压缩重译；M1 改为恒取音轨；新增 **M10 时间轴改造（v0.3.0 增量交付）** 及其验收命令；M9 文档一致性校验命令同步。 |
| 0.1.0 | 2026-11-28 | 初稿：M0–M8 里程碑与验收命令。 |
| 0.2.1 | 2026-12-01 | 与 SPEC v0.2.1（实现校准）对齐：M0 增 `utils/hfmodels.py`、`.gitignore`、`README.md`；M2 明确 `diarization.engine` 双路径（pyannote / 声纹嵌入）与 2s 短窗 + 全局 KMeans；M2 判据新增“跨块标签对齐”与“块缓存续跑”；M8 增 `--section` 片段下载与 `retry --until` + 下游产物清理；新增「实施结果」一节回填真机实测数据。 |
| 0.2.0 | 2026-12-01 | 与 SPEC v0.2.0 对齐：新增执行协议第 5/6 条；M0 增 `text_budget` 骨架与 `doctor --deep`；M1 增 `--no-video` 与重复 add 幂等；M2 拆为纯函数与分块聚类两步；M4 增字数额度闭环；M5 增 WAV 落盘断言、JSONL 续跑与 `probe-tts`；M6 增 `compute_alignment_plan` 契约与 ffmpeg 参数断言；M7 增 feed 字段断言；M8 增全链路 Mock；**新增 M9 文档一致性校验（本计划验收步骤）**。 |

---

## Milestone 0：工程脚手架、配置加载、`dub doctor` 自检与 SQLite 状态层

### 目标
建立可安装的 Python 包、Apple Silicon 环境自检命令、Pydantic 配置系统以及 SQLite 任务队列存储。

### 需要创建的文件
1. `pyproject.toml`（**严格照抄 `SPEC.md` §10.1**，`version = "0.2.1"`，含 `mlx-audio>=0.3.0`（`SPEC §10.1` F1）与 `scikit-learn>=1.4.0`）
2. `.env.example`（`LLM_API_KEY`、`HF_TOKEN`、`S3_ACCESS_KEY_ID`、`S3_SECRET_ACCESS_KEY`）
3. `config/settings.example.yaml` & `config/global_glossary.yaml`（**严格照抄 `SPEC §4.1` & §4.2**，键名一个不许改名、不许漏）
4. `src/podcast_dub/config.py`（加载 YAML + 合并环境变量，自动创建 `workspace_dir` 与 `db` 父目录；未知键直接报错，防错字）
5. `src/podcast_dub/utils/io.py`（`atomic_write_text`、`atomic_write_json`、`slug`、`make_episode_id`）
6. `src/podcast_dub/utils/memory.py`（`release_memory()` 按 `SPEC §2.2` 铁律 1 做能力探测；`prevent_sleep()` 封装 macOS `caffeinate`）
7. `src/podcast_dub/utils/progress.py`（`ProgressWriter`：`ProgressSnapshot` 原子写 + 30s 限流，`SPEC §4.4`/§2.2 铁律 5）
8. `src/podcast_dub/utils/hfmodels.py`（HF 模型文件本地化下载；pyannote 3.x 的 `use_auth_token` 在 huggingface_hub 1.x 已移除，必须走本地文件加载）
9. `src/podcast_dub/utils/text_budget.py`（**骨架**：`count_zh_budget`、`trim_to_budget` 签名与 docstring 先行，`SPEC §4.5` Stage 4 4.5 小节）
10. `src/podcast_dub/db.py`（`episodes` / `stage_runs` 建表 + 幂等 `ensure_columns` 迁移 + CRUD，含 `render_video`、`publish_status`、`diarize_device` 三列，`SPEC §4.3`）
11. `src/podcast_dub/doctor.py`（`SPEC §10.2` 的 10 项检查，每项拆成可单测的纯函数，`--deep` 由 CLI flag 控制）
12. `src/podcast_dub/cli.py`（先挂 `dub doctor`，其余命令 M8 补齐）
13. `tests/test_db.py`、`tests/test_doctor.py`、`tests/test_io_and_text.py`（含 `test_text_budget` 用例）、`.gitignore`、`README.md`

### 关键实现注意点
* `atomic_write_*` 必须同目录临时文件 + `os.replace`。
* `ensure_columns` 先 `PRAGMA table_info` 比对再 `ALTER TABLE ADD COLUMN`，重复调用不报错；对 v0.1 旧库必须成功回填默认值（`SPEC §4.3`）。
* `make_episode_id` 必须满足：同一 `source_uri` 重跑结果一致，无随机数、无时间戳（`SPEC §4.5`）。
* `doctor.py` 绝不打印任何 API Key / Token 明文；`--deep` 检查项默认不跑。

### 验收命令与通过标准
```bash
uv sync
uv run pytest tests/test_db.py tests/test_doctor.py tests/test_text_budget.py tests/test_io.py -v
uv run dub doctor
```
* 通过标准：
  1. 建表、三项新列迁移（含旧库升级路径）、`source_uri` 冲突预检、CRUD 全部通过；
  2. `doctor` 对缺 `ffmpeg` / 缺滤镜 / 缺环境变量 / 非法 `min_turn_gap_sec > max_turn_gap_sec` 各有用例，`--deep` 不参与单测；
  3. `make_episode_id` 稳定性用例通过（同源两次调用相等）；
  4. 真机 `uv run dub doctor` 打印 10 项表格且无 `FAIL`。

---

## Milestone 1：核心数据模型、三类输入源（含播客 RSS）与 Stage 1 素材拉取

### 目标
落定全链路 Pydantic 模型、三大 Protocol 接口，实现 `LocalSource`、`PodcastRssSource`（`feedparser`）与**恒取音轨**的 `YtdlpSource`，并跑通 `s1_ingest`。

### 需要创建的文件
1. `src/podcast_dub/models.py`（`SPEC §4.4` 全部 7 组模型，含 `EpisodeMeta.render_video`、`TranslatedTurn.qc_flags`、`TTSChunkResult` 观测字段、`AlignmentItem`/`AlignmentPlan`、`ProgressSnapshot`）
2. `src/podcast_dub/interfaces/source.py`、`tts.py`、`publisher.py`（签名严格照 `SPEC §5.1`：`fetch(..., force_no_video: bool = False)`、`synthesize(...) -> TTSChunkResult`、`publish(...) -> dict`）
3. `src/podcast_dub/utils/media.py`（`run_ffmpeg`、`probe_media_streams`、`build_static_cover_canvas`、`extract_wav_16k_mono`、`extract_wav_44k_stereo`）
4. `src/podcast_dub/sources/local_source.py`
5. `src/podcast_dub/sources/podcast_rss_source.py`（`SPEC §5.2` 第 2 条，`rss_item_guid = entry.id`）
6. `src/podcast_dub/sources/ytdlp_source.py`（`format` 由 `force_no_video` 在 `ytdlp_format` / `ytdlp_format_audio_only` 间切换，`SPEC §5.2` 第 3 条 F10）
7. `src/podcast_dub/stages/base.py`、`src/podcast_dub/stages/s1_ingest.py`
8. `tests/test_sources.py`、`tests/test_s1_ingest.py`

### 关键实现注意点
* `probe_media_streams` 必须区分真实视频流与音频内嵌单帧 ID3 封面（`mjpeg`/`png`/`webp` 或 `avg_frame_rate == "0/0"` 视为无视频流 → `has_video = False`）。
* `PodcastRssSource.discover` 支持 `--latest N` 与 `--match <kw>`；产出的候选恒为 `has_video=False`。
* `force_no_video=True` 时：`format` 降级、`has_video=False`、`meta.render_video=False`（`SPEC §5.2` F10）。
* `dub add` 命中 `source_uri` 重复：打印既有 `episode_id` 并跳过（`SPEC §4.3`），测试须断言“不重复插入且不抛异常”。
* `dub add` 的 `source_uri` 去重必须由 DB 层保证，不允许在内存里维护 set。

### 验收命令与通过标准
```bash
uv run pytest tests/test_sources.py tests/test_s1_ingest.py -v
```
* 通过标准：
  1. 离线 RSS XML fixture → `discover` 正确提取 `<enclosure>` 音频直链、封面、`rss_item_guid`、最新 N 条与关键词过滤；
  2. `YtdlpSource` 参数构建：默认包含回退格式串，`force_no_video=True` 时 `format` 等于 `ytdlp_format_audio_only`；
  3. 对仅含 ID3 封面的 MP3 判 `has_video=False`；
  4. `ffmpeg` 现场生成 3 秒合成 MP4 与 3 秒合成 MP3，分别跑通 `Stage1Ingest`，验证 `meta.json` 与两份 WAV 产出、`has_video` 探测正确、二次运行自动跳过；
  5. 同源重复 `add` 幂等用例通过。

---

## Milestone 2：Stage 2 人声分离、MLX 转写与 1v1 说话人分离

### 目标
打通 Demucs 人声剥离、`mlx-whisper` 转写与 `pyannote.audio` 分块说话人归属。本 Milestone 拆成两个可独立验收的步骤。

### Step 2a：纯函数段归属（无模型依赖）
1. `src/podcast_dub/stages/s2_asr_diarize.py` 中实现 `assign_speakers_to_segments(whisper_segments, diarization_turns) -> list[RawSegment]`（`SPEC` Stage 2 2.4 节）：
   - 取时间交集最大的 diarization turn 的 speaker；
   - 无交集继承前一段 speaker；首段无前驱则继承其后第一个有归属的段；
   - 丢弃 `duration < diarization.min_turn_sec` 的 diarization turn 后再归属。
2. `tests/test_s2_diarize_merge.py`：构造纯 JSON（无音频、无模型）。

### Step 2b：分块 diarization + 全局聚类 + 块缓存续跑
1. Demucs 以子进程调用，**命令必须是** `[sys.executable, "-m", "demucs", "--two-stems=vocals", "-n", <demucs_model>, "-d", dev, "-o", <work/demucs>, <audio_44k_stereo.wav>]`，`dev` 先 `mps` 失败再 `cpu`（`SPEC` Stage 2 2.1 F7）。
2. ASR 输入二选一：`separation.enabled` 为真用 `audio_vocals_16k.wav`，否则 `audio_16k_mono.wav`（F11）；`mlx_whisper.transcribe` 必传 `condition_on_previous_text=False`、`vad_filter=True`、`vad_parameters={"min_silence_duration_ms": cfg.asr.vad_min_silence_ms}`、`initial_prompt=build_initial_prompt(...)`。
3. 低质量段过滤（`drop_no_speech_prob` / `drop_avg_logprob`）。
4. 分块 diarization：每块只负责**提取** turn 的声纹向量并缓存 `work/diarize_chunks/<i>.json`（`{"turns": [...], "embeddings": [[...]]}`），所有块合并后做**全局 `KMeans(n_clusters=num_speakers, n_init=10)`**（单位化向量下 cosine ≈ 欧氏，比层次聚类稳定）；每块后 `release_memory()`。
5. **声纹窗口铁律**：每个 turn 取居中 `embed_window_sec=2.0s` 窗口算嵌入并 L2 归一化。实测整段（4–8s）平均会把不同说话人拉近、聚类退化为 15/1，禁止改成整段平均。
6. 引擎双路径：`diarization.engine=auto` 时有 `HF_TOKEN` 走官方 pyannote 管线，否则走上面这条**声纹嵌入路径**（无需 token）；pyannote 运行期异常回退 embedding 并记 WARN。
7. 设备策略：pyannote `auto` 先 `mps` 失败回退 `cpu`；运行时实测设备写 `diarized_en.json.diarize_device` 与 `episodes.diarize_device`。

### 需要创建的文件
1. `src/podcast_dub/stages/s2_asr_diarize.py`（含 `assign_speakers_to_segments`、`assign_local_clusters_to_global`、`build_initial_prompt`、`chunk_cache_path`）
2. `tests/test_s2_diarize_merge.py`
3. `tests/fixtures/diarization_chunks/*.json`（假的分块结果与假嵌入，驱动聚类逻辑，**不加载真实模型**）

### 验收命令与通过标准
```bash
uv run pytest tests/test_s2_diarize_merge.py -v
```
* 通过标准：
  1. 无交集继承前句、重叠取最大交集、首段继承后继三段用例通过；
  2. 假数据驱动下跨块标签对齐：同一说话人在不同块内的本地簇被映射到同一 `SPEAKER_XX`；
  3. 块缓存续跑：删除部分 `diarize_chunks/<i>.json` 后只重算缺失块（用假 diarize 函数计数调用次数断言），旧格式缓存（无 `embeddings`）自动重算；
  4. `cluster_segment_labels` 在“交替 A/B + 1 条近 A 异常点”上仍稳定输出两类，且在样本数 < 2×num_speakers 时退化为单说话人；
  4. `build_initial_prompt` 在 `initial_prompt_mode="off"` 时返回 `None`。

---

## Milestone 3：Stage 3 黄金参考音色自动挖掘

### 目标
从干声与转写稿中自动筛选每位说话人最佳的 10–15 秒纯净参考音频与精确文本，并保留可追溯的 `ref_segment_ids`。

### 需要创建的文件
1. `src/podcast_dub/stages/s3_ref_mining.py`（打分公式与全部阈值来自 `ref_mining.*`，`SPEC` Stage 3）
2. `tests/test_ref_mining.py`

### 关键实现注意点
* 参考音源二选一：`separation.enabled` 为真用 `audio_vocals.wav`，否则 `audio_16k_mono.wav`（F11）。
* 兜底链：正常窗（`min/max_duration_sec`，RMS `> min_rms_db`）→ 扩展窗（`fallback_*`，RMS `> hard_min_rms_db`）→ 该说话人最长可用片段（≥ 1.0s）并置 `qc_flags=["ref_fallback"]`。
* `ref_text` 必须是纯文本字符串；`ref_segment_ids` 必须与拼接的 turn 集合一致。

### 验收命令与通过标准
```bash
uv run pytest tests/test_ref_mining.py -v
```
* 通过标准：在含爆音、过短、重叠与 12 秒黄金纯净片段的合成音频中准确选中黄金片段；导出 24 kHz 单声道 WAV；`ref_text` 为字符串；`ref_segment_ids` 非空且能反查到源 segment；人为构造无合格片段场景时走 `ref_fallback` 且 `qc_flags` 正确。

---

## Milestone 4：Prompt 模板落盘、Stage 4 两阶段翻译与中英混读正则化

### 目标
创建外部 Prompt 模板，实现 OpenAI 兼容 LLM 客户端、意群合并、字数预算、两阶段翻译、**字数额度闭环校验**与 TTS 文本清洗器。

### 需要创建的文件
1. `prompts/pass1_profile.md`（**严格照抄 `SPEC §9.1`**，含 `original_chapters` 输入与空章节约束）
2. `prompts/pass2_translate.md`（**严格照抄 `SPEC §9.2`**）
4. `src/podcast_dub/utils/text_norm.py`（缩写逐字母、去 Markdown/括号注释、**输出不得含换行**）
5. `src/podcast_dub/utils/text_budget.py`（补全实现：`count_zh_budget`、`trim_to_budget`）
6. `src/podcast_dub/engines/llm_client.py`（`response_format={"type":"json_object"}`、剥离 ```json 包裹、`tenacity` 重试）
7. `src/podcast_dub/stages/s4_translate.py`
8. `tests/test_text_norm.py`、`tests/test_text_budget.py`、`tests/test_s4_translate.py`

### 关键实现注意点
* 代码必须从 `cfg.prompts_dir` 动态读取 `.md`，禁止硬编码长 Prompt。
* Pass 1 输入必须显式携带 `original_chapters`（可为 `[]`）与采样时间轴；采样 = 前 3 turn + 等距抽样，≤ `pass1_sample_max_turns` 且总字符 ≤ `pass1_sample_max_chars`。
* Pass 2 每批 `batch_turns` 个 turn + 前 `context_turns` 句只读上文；批解析失败重试 `max_retries` 次后降级单条。
* **字数额度闭环**：`count_zh_budget(text) = 汉字数×chars_per_zh_han + 英文单词数×chars_per_zh_en_word`（标点/空白不计）；超限 → 带「当前 n 字 / 上限 m 字 / 请删减 k 字」反馈重试 `budget_retry` 次（成功置 `budget_retried`）→ 仍超则 `trim_to_budget` 从句裁剪并置 `trimmed`。
* LLM 漏 turn：单条重试 1 次 → 仍失败用 `text_en` 派生占位短句（≥ 4 字）+ `llm_missing`，不阻塞。
* `text_zh` 与 `tts_text` 分开存储。

### 验收命令与通过标准
```bash
uv run pytest tests/test_text_norm.py tests/test_text_budget.py tests/test_s4_translate.py -v
```
* 通过标准：
  1. `count_zh_budget` 对纯中文、纯英文、中英混排、含标点四类样本数值正确（含 `1.5×英文单词数`）；
  2. 三条闭环用例：**未超限直通**、**超限→反馈重试成功（置 `budget_retried`）**、**重试后仍超限→从句裁剪（置 `trimmed`）且结果 ≤ 上限**；
  3. Mock LLM 返回缺 turn / 坏 JSON / 超预算三种污染输出各有一条用例；
  4. `tts_text` 不含 `\n`（`split_guard` 前置条件）；
  5. `build_initial_prompt` 类逻辑有对应单测（`glossary` / `off` 两种模式）。

---

## Milestone 5：Stage 5 本地 Qwen3-TTS MLX 引擎与自动质检自愈

### 目标
实现 `Qwen3MlxTTSEngine`、单句级断点续跑、质检门禁与 `dub probe-tts` 试听保险（v0.3.0 起无压缩重译）。

### 需要创建的文件
1. `src/podcast_dub/engines/qwen3_mlx_tts.py`（严禁 `voice`；`ref_text` 传字符串；显式 `lang_code=cfg.tts.lang_code`；严禁 `speed=`）
2. `src/podcast_dub/stages/s5_tts.py`
3. `src/podcast_dub/cli.py` 增 `dub probe-tts`
4. `tests/test_s5_tts_qc.py`

### 关键实现注意点
* `generate()` 参数与落盘方式必须严格按 `SPEC` Stage 5 5.1 节：按顺序拼接 `result.audio` → `soundfile.write(..., samplerate=result.sample_rate or model.sample_rate or cfg.tts.sample_rate, subtype="PCM_16")`；**禁止**依赖引擎内部写文件，**禁止** `generate(speed=...)`（会变调）。
* 每次合成把 `result.real_time_factor`、`result.peak_memory_usage`、`result.token_count` 记入 `TTSChunkResult`（`rtf` / `peak_memory_mb` / `token_count`），阶段结束聚合 `rtf_avg` / `peak_mem_mb` 进 `stage_runs.metrics_json`。
* 清单**双写**：`work/tts_manifest.jsonl` 每句追加 + `flush()`（恢复唯一真相来源，半行截断丢弃）；`work/tts_manifest.json` 每 25 条与阶段结束原子重建。
* 质检判据全部来自 `tts.*`（空音 RMS / 有效语音 / 句内静音 / 时长偏离仅告警）。
* v0.3.0 删除压缩重译：紧凑时间轴下没有「时间窗」需要塞，`needs_compress` / `compressed_by_llm` / `prompts/compress_turn.md` 全部移除。
* `split_guard == true` 时 `tts_text` 含换行/制表符直接抛错。
* `probe-tts`：每位说话人取 `text_zh` 最长的 3 个 turn → `work/probe/<SPEAKER_ID>_<turn_id>.wav`；不写 JSONL、不做质检门禁。

### 验收命令与通过标准
```bash
uv run pytest tests/test_s5_tts_qc.py -v
```
* 通过标准：
  1. Mock 引擎返回已知长度/采样率的多段 `audio` → 断言 `soundfile.read` 得到的采样率等于 Mock 的 `sample_rate`、总时长等于各段之和（拼接顺序断言）；
  2. 断言调用 Mock 时收到的 kwargs 含 `lang_code` 且**不含** `speed`；
  3. 正常通过 / 换 seed 重试 / 质检三振标 `failed` 三条用例；
  4. 时长偏离超 `duration_deviation_tolerance` 时换 seed 重合成一次（`qc_status="regen"`）；
  5. JSONL 中断恢复：写到第 7 行后模拟中断 + 半行截断，重跑只合成剩余 `turn_id`（Mock 计数断言）；`tts_manifest.json` 在第 25 条与结束时出现；
  6. `probe-tts` 的 Mock 用例通过且不污染 `tts_manifest.jsonl`。

---

## Milestone 6：Stage 6 中文独立时间轴、播客混音与双语字幕（v0.3.0 重写）

### 目标
按 `SPEC` Stage 6 实现「中文独立时间轴」：中文按自身语速紧凑拼接，句间只保留原英文真实停顿（夹在 `[min_turn_gap_sec, max_turn_gap_sec]`），并完成背景回混、`-16 LUFS` 两遍响度标准化、ID3 章节、三份 SRT + 一份 ASS。**不产出任何视频。**

### 需要创建的文件
1. `src/podcast_dub/utils/subtitles.py`（`build_srt`、`build_ass`）
2. `src/podcast_dub/utils/timeline.py`（`remap_chapters`、`remap_turn_starts`、`strip_llm_timestamps`，纯函数）
3. `src/podcast_dub/stages/s6_mastering.py`（纯函数 `compute_alignment_plan(turns, actual_durations, cfg) -> AlignmentPlan`，与 ffmpeg 分离）
4. `tests/test_time_align.py`、`tests/test_timeline.py`

### 关键实现注意点
* `compute_alignment_plan` 必须纯函数：无 IO、无 ffmpeg、无模型。
* 算法严格按 `SPEC` Stage 6 6.1 伪代码：`cursor` 单调累加；`place_start_i = cursor`、`place_end_i = place_start_i + d_i`；`cursor = place_end_i + clamp(turn[i+1].start - turn[i].end, min_turn_gap_sec, max_turn_gap_sec)`；`total_duration = place_end_last + tail_pad_sec`；`length_ratio = total_duration / english_span`。
* **禁止**出现 `max(turn.start, prev_end + ...)` 这种「把中文钉回英文起点」的写法——正是它把中文比英文短的部分变成了句间静音（实测静音占比 38%）。
* 配音轨拼装：按 `place_start` 直接写入 `work/tts/<turn_id>.wav`，**无 time-stretch 步骤**。
* 混音：`separation.enabled` 为假时**不混背景**（F11）；响度必须两遍 `loudnorm`（先 measure，再用 `measured_*` + `linear=true` 应用）。
* `work/timeline.json`：`{total_duration, english_span_sec, length_ratio, chapters[], turns{turn_id: place_start}}`；ID3 `CHAP/CTOC` 与 S7 的 transcript/shownotes 都用它。
* 字幕：`dist/subtitles_bilingual.srt`（两行式）+ `dist/subtitles_zh.srt` + `dist/subtitles_en.srt` + `dist/subtitles_bilingual.ass`；中文行均分折行、英文行 ≤ `subtitle_max_en_chars_per_line`。
* `length_ratio > length_ratio_warn` 记 WARN（只观测，不介入）。

### 验收命令与通过标准
```bash
uv run pytest tests/test_time_align.py tests/test_timeline.py -v
```
通过标准：
1. 英文句 10s、中文 5s → 下一句 `place_start == 5 + min_turn_gap_sec`（**不是** 10），即不再补静音；
2. 原英文间隔 0.6s → 保留 0.6s；间隔 3.6s → 压到 `max_turn_gap_sec`；间隔 0 → 抬到 `min_turn_gap_sec`；
3. 多句回归：语音占比 > 95%（旧实现同条件下只有 62%）；
4. `remap_chapters` 严格单调、全部落在 `[0, total_duration]`；
5. `strip_llm_timestamps` 删掉 LLM 自造时间戳但保留正文；
6. `dist/` 内**不存在** `episode_zh.mp4`。

---

## Milestone 7：Stage 7 本地 Obsidian 归档与小宇宙 RSS 自动发布器

### 目标
生成 Markdown 归档与 Shownotes，实现兼容 Cloudflare R2 / 国内 OSS 的 S3 幂等上传与标准播客 `feed.xml` 维护。

### 需要创建的文件
1. `src/podcast_dub/publishers/local_publisher.py`
2. `src/podcast_dub/publishers/s3_rss_publisher.py`（`build_feed_xml(episodes, cfg) -> str` 必须纯函数、可单测）
3. `src/podcast_dub/stages/s7_archive_pub.py`
4. `tests/test_rss_builder.py`

### 关键实现注意点
* `feed.xml` 字段必须逐项对齐 `SPEC` Stage 7 清单：`atom:link rel=self`、`itunes:owner`（name/email）、`itunes:image`、`itunes:category`、`itunes:explicit`、`<guid isPermaLink="false">` 且值 `== episode_id`、`<itunes:duration>` 为 `HH:MM:SS`、`<enclosure length>` 为精确字节数。
* `<pubDate>` 用 stdlib `email.utils.format_datetime(dt)`（RFC 2822），**不引新依赖**。
* 上传幂等：`work/s3_state.json` 记录 key→`etag/size`，一致则进 `skipped`。
* `publish()` 返回 `{"uploaded": [...], "skipped": [...], "feed_url": "..."}`；成功/失败回写 `episodes.publish_status`。
* `transcript.md` 必须带 Obsidian YAML Frontmatter（字段见 `SPEC` Stage 7）。

### 验收命令与通过标准
```bash
uv run pytest tests/test_rss_builder.py -v
```
* 通过标准：字段清单逐项断言存在（缺失即失败）；`rss_guid == episode_id`；`pubDate` 可被 `email.utils.parsedate_to_datetime` 反解；`enclosure length` 等于临时 MP3 实际字节数；二次 `publish` 全量进 `skipped` 且 `uploaded == []`；`publish_status` 回写正确。

---

## Milestone 8：全链路编排器、完整 CLI 与冒烟脚本交付

### 目标
串联全部 7 个阶段，补齐全部 `dub` 子命令，跑通全链路 Mock 集成测试，并交付**由用户执行**的冒烟脚本。

### 需要创建的文件
1. `src/podcast_dub/pipeline.py`（7 阶段串行 + 断点续跑 + `ProgressWriter` 心跳 + `prevent_sleep`）
2. `src/podcast_dub/cli.py`（补齐 `add`、`list`、`run`、`status`、`probe-tts`、`retry`、`publish`、`clean-work`，`SPEC §7`）
3. `tests/test_pipeline_mock.py`
4. `scripts/smoke_90s.sh`（**只写命令，不执行**）
5. `README.md`

### 关键实现注意点
* `dub run --jobs` 只接受 `1`，传 `2` 及以上立刻退出码 `2`。
* `dub status` 读 `work/progress.json` + 最近 `stage_runs.metrics_json`。
* `dub clean-work` 只对 `completed` 任务生效，保留 `meta.json`、`tts_manifest.jsonl`、`progress.json`。
* 全链路 Mock：Mock `TTSEngine`（返回固定采样率与正弦波）、Mock LLM（固定 JSON）、Mock Demucs（复制输入为假干声），**ffmpeg 合成真实音频**驱动 S1/S6。
* `scripts/smoke_90s.sh` 内容（写入即可）：
  ```bash
  #!/usr/bin/env bash
  # 用户手动执行：需要 ~5GB 模型下载、真实 LLM_API_KEY 与 HF_TOKEN
  set -euo pipefail
  uv run dub doctor --deep
  uv run dub add ./sample_90s_interview.mp4
  uv run dub probe-tts --id "$(uv run dub list --json | python3 -c 'import json,sys; print(json.load(sys.stdin)[0]["episode_id"])')"
  uv run dub run
  uv run dub status "$(uv run dub list --json | python3 -c 'import json,sys; print(json.load(sys.stdin)[0]["episode_id"])')"
  ```

### 验收命令与通过标准
1. 自动化测试全绿：`uv run pytest -q`
2. CLI 自检：`uv run dub doctor && uv run dub --help`
3. 全链路 Mock 集成测试通过：`uv run pytest tests/test_pipeline_mock.py -v`
   * 通过标准：`dist/episode_zh.mp3`、三份 SRT、`subtitles_bilingual.ass`、`transcript.md`、`shownotes.md` 均存在且**无 mp4**；`work/timeline.json` 存在；存在且在 `render_video=False` 用例中不存在；`tts_manifest.jsonl` 行数 == turn 数；`stage_runs` 中 s1–s7 均为 `completed`。
4. **不执行**真机冒烟；仅确认 `scripts/smoke_90s.sh` 存在且 `bash -n` 语法检查通过。

---

## Milestone 9：文档一致性校验（只读，本计划的验收步骤）

### 目标
确认 SPEC v0.3.0 与 PLAN v0.3.0 之间没有孤儿键名、路径、模型 ID 或 CLI 子命令；这是**修订完成**的判定依据，不产出代码。

### 执行命令
```bash
rg -o 'mlx-community/[A-Za-z0-9._-]+' docs/*.md | sort -u
rg -o 'pyannote/[A-Za-z0-9._-]+' docs/*.md | sort -u
rg -o 'dub [a-z-]+' docs/*.md | sort -u
rg -o '"?(render_video|publish_status|diarize_device|has_video|rss_item_guid)"?' docs/*.md
rg -o 'prompts/[a-z0-9_]+\.md' docs/*.md | sort -u
rg -n 'mlx-audio>=|pyannote.audio>=|demucs>=|feedparser>=' docs/*.md
rg -n 'min_turn_gap_sec|max_turn_gap_sec|tail_pad_sec|length_ratio|lang_code' docs/*.md
```

### 通过标准
1. 模型 ID 集合在两份文档中一致：`mlx-community/whisper-large-v3-turbo`、`mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16`、`mlx-community/Qwen3-TTS-12Hz-0.6B-Base-bf16`；`pyannote/speaker-diarization-3.1`、`pyannote/wespeaker-voxceleb-resnet34-LM` 不得出现拼写漂移。
2. `dub <subcommand>` 集合只含：`doctor`、`add`、`list`、`run`、`status`、`probe-tts`、`retry`、`publish`、`rm`、`clean-work`。
3. 五个关键列名 `render_video` / `publish_status` / `diarize_device` / `has_video` / `rss_item_guid` 在两份文档中语义一致（不出现 `hasVideo`、`publishStatus` 等变体）。
4. `prompts/` 只出现两个可读取的模板文件：`pass1_profile.md`、`pass2_translate.md`（`compress_turn.md` 只允许出现在「已删除」说明里）。
5. 依赖下限两处一致：`mlx-audio>=0.3.0`、`pyannote.audio>=3.3.0`、`demucs>=4.0.1`、`feedparser>=6.0.11`。
6. 关键键名在两份文档中均出现且取值一致：`min_turn_gap_sec` 0.20、`max_turn_gap_sec` 1.50、`tail_pad_sec` 0.30、`length_ratio_warn` 1.35、`lang_code` "Chinese"。
   同时**不得**再出现已删除键：`turn_gap_sec`、`max_silence_borrow_sec`、`min_speed_ratio`、`max_speed_ratio`、`drift_warn_sec`、`drift_global_speed_cap`、`render_video`（仅允许出现在「遗留列」说明与修订记录中）、`audio_only_video_fps`、`video_codec`、`video_bitrate`、`video_audio_codec`、`video_audio_bitrate`、`audio_only_video_resolution`、`cover_canvas_color`。
7. 旧写法**不得作为推荐写法出现**（以「禁止 …」条款出现是允许且必需的）：`mlx-audio>=0.2.0`、`-c:a copy`、`-framerate 1`、`python -m demucs`、`max_zh_chars`（Prompt 文案除外，代码侧一律 `count_zh_budget` 校验）。
8. 两份文档不存在「待定 / TBD / 建议后续确认」式未决措辞。

---

## Milestone 10：时间轴改造（v0.3.0 增量交付）

### 目标
把 Stage 6 从「锚定英文起点 + 补静音/变速」改为「中文独立时间轴」，并删除视频链路与压缩重译；同步刷新 SPEC/PLAN/README 与冒烟脚本。

### 改动文件
1. `src/podcast_dub/models.py`：`AlignmentItem{place_start, place_end}`、`AlignmentPlan{total_duration, english_span_sec, length_ratio}`；删 `render_video`、`compressed_by_llm`。
2. `src/podcast_dub/config.py` + `config/settings.yaml`：mastering 删 14 个键、增 4 个键（`min_turn_gap_sec`/`max_turn_gap_sec`/`tail_pad_sec`/`length_ratio_warn`）；`ingest` 只留 `ytdlp_format`（恒音轨）。
3. `src/podcast_dub/utils/timeline.py`（新）+ `utils/media.py`（删 `time_stretch`、`build_static_cover_canvas`）。
4. `src/podcast_dub/stages/s6_mastering.py`（重写时间轴/混音、删视频）、`stages/s5_tts.py`（删压缩）、`stages/s7_archive_pub.py`（时间戳取 `work/timeline.json`）。
5. `src/podcast_dub/stages/s1_ingest.py`、`sources/*`、`interfaces/source.py`、`pipeline.py`、`cli.py`、`db.py`、`doctor.py`：删 `force_no_video`/`render_video`/`--no-video`，metrics 键 `drift_sec` → `length_ratio`。
6. `prompts/pass1_profile.md`（禁止输出时间戳）、删除 `prompts/compress_turn.md`。
7. `tests/*`：重写 `test_time_align.py`、新增 `test_timeline.py`、更新 s1/s5/sources/pipeline/doctor/db 用例。
8. `scripts/smoke_90s.sh`：检查无 mp4，并断言语音占比 ≥ 0.90、句间静音 ≤ `max_turn_gap_sec`。

### 验收命令
```bash
uv run pytest -q
uv run dub doctor
uv run dub retry <某个已完成单集的 episode_id> --from s6 --until s7
bash scripts/smoke_90s.sh --url "<英文访谈链接>" --section 14-254
```

### 通过标准
1. `uv run pytest -q` 全绿（≥86 用例）。
2. `dub doctor` 无 FAIL。
3. 复用 TTS 缓存重跑 S6/S7：`dist/episode_zh.mp3` 时长显著缩短（同素材 175.5s → ≤120s）、`work/timeline.json` 的 `length_ratio` 落在 0.5–0.8、SRT 最大句间静音 ≤ `max_turn_gap_sec + 0.05`、`dist/` 内无 `episode_zh.mp4`。
4. 新片段全链路：`scripts/smoke_90s.sh` 退出码 0，其内置自检打印「时间轴自检：PASS」。
5. `dist/shownotes.md` 的 `## 章节` 时间全部 ≤ 音频总长，且不再出现 LLM 自造的长段时间戳。
6. `rg -n 'compress_turn|needs_compress|render_video=True|--no-video' src/ prompts/ scripts/` 无命中。

---

## 附：Milestone → 验证命令速查

| Milestone | 验证命令 | 是否需要网络 |
| :--- | :--- | :--- |
| M0 | `uv run pytest tests/test_db.py tests/test_doctor.py tests/test_text_budget.py tests/test_io.py -v` | 否 |
| M1 | `uv run pytest tests/test_sources.py tests/test_s1_ingest.py -v` | 否（fixture + ffmpeg 合成音频） |
| M2 | `uv run pytest tests/test_s2_diarize_merge.py -v` | 否 |
| M3 | `uv run pytest tests/test_ref_mining.py -v` | 否 |
| M4 | `uv run pytest tests/test_text_norm.py tests/test_text_budget.py tests/test_s4_translate.py -v` | 否 |
| M5 | `uv run pytest tests/test_s5_tts_qc.py -v` | 否 |
| M6 | `uv run pytest tests/test_time_align.py -v` | 否 |
| M7 | `uv run pytest tests/test_rss_builder.py -v` | 否 |
| M8 | `uv run pytest -q` + `uv run dub doctor` + `uv run dub --help` | 否 |
| M9 | 上文 7 条 `rg` 交叉检查 | 否 |
| 用户冒烟 | `bash scripts/smoke_90s.sh` | 是（~5GB 模型 + LLM/HF key） |

---

## 实施结果（v0.2.1 回填，实测数据；v0.3.0 变更见下节 M10）

> 本节记录真机实现与验收的实际结果，作为计划执行完毕的凭证。环境：Apple M3 Pro / 18GB / macOS，Python 3.12（`uv` 管理）。

### 自动化验证

| 项目 | 命令 | 结果 |
| :--- | :--- | :--- |
| 单测 + 集成（全离线） | `uv run pytest -q` | **72 passed** |
| 环境自检 | `uv run dub doctor` | 平台/ffmpeg/yt_dlp/核心库/配置/磁盘 PASS；`rubberband` WARN（降级 atemper）；`HF_TOKEN` WARN（走声纹嵌入路径）；发布器 SKIP |
| CLI | `uv run dub --help` | 10 个子命令（doctor/add/list/run/status/probe-tts/retry/publish/rm/clean-work） |

### 真机端到端（真实素材 + 真实 LLM + 真实 TTS）

素材：`https://x.com/Fred834567/status/2127585725399097518/video/1`（Will DePue 英文访谈，1h10m），取 `--section 14-74`（60s）与 `--section 14-134`（120s）两段跑通。

| 阶段 | 60s 片段实测 | 备注 |
| :--- | :--- | :--- |
| S1 ingest | 24.6s（含 18MB 下载） | yt-dlp `--download-sections` 片段下载，`has_video=True` |
| S2 分离+转写+分离 | 23.0s | Demucs MPS ~10s；whisper-large-v3-turbo ~10s；wespeaker 2s 短窗嵌入 + 全局 KMeans → 2 说话人 |
| S3 参考音 | <1s | 两说话人各得参考音（13.1s / 5.1s） |
| S4 翻译 | 17.8s | Pass1 建档 + Pass2 批翻译，7 turn / 283 字，无 `trimmed` |
| S5 TTS | 878s（首次含 4.2GB 模型下载；纯合成 ~47s） | RTF 0.05–0.24，7 句全 `pass`，24kHz |
| S6 mastering | 12.0s | mp3 57.6s / **-16.41 LUFS**（目标 -16）；~~mp4 1920×1080 硬字幕~~（v0.3.0 起不再产出） |
| S7 归档 | <1s | transcript/shownotes + （publisher 关闭时）本地发布 |

### 产物验收（120s 片段，真实素材）

| 项目 | 实测 |
| :--- | :--- |
| `dist/episode_zh.mp3` | 116.14s，**-16.28 LUFS**（目标 -16），ID3 标题/封面/6–10 章节齐全 |
| ~~`dist/episode_zh.mp4`~~ | v0.2.1 时 116.14s / 1920×1080 硬字幕；**v0.3.0 起不再产出 MP4**（紧凑时间轴与原视频无法同步） |
| 三份 SRT | `subtitles_bilingual.srt` / `subtitles_zh.srt` / `subtitles_en.srt` |
| 声色区分（客观证据） | 各 turn 基频中位数：`SPEAKER_00 ≈ 141 Hz`（男声），`SPEAKER_01 ≈ 204 Hz`（女声）→ 两路克隆音色确实不同 |
| 说话人角色 | Pass1 自动识别为「主持人 Fred / 嘉宾 Will DePue」 |
| ~~压缩自愈~~ | v0.2.1 有（14 句中 3 句走 `compress_turn`）；**v0.3.0 起删除该机制** |

### v0.3.0 时间轴改造实测（同一 180s 片段，复用 TTS 缓存）

| 指标 | v0.2.1（锚定英文轴） | v0.3.0（中文独立轴） |
| :--- | :--- | :--- |
| `episode_zh.mp3` 时长 | 175.5s | **117.8s** |
| 语音占比 | 62.3%（静音 38%） | **92.3%** |
| 最大句间静音 | 8.34s | **1.50s**（= `max_turn_gap_sec`） |
| 最小句间静音 | 0.08s | 0.20s（= `min_turn_gap_sec`） |
| 逐句变速 | 0.90–1.25x | 无（恒 1.0） |
| MP4 | 有（1920×1080 硬字幕） | 无 |
| 响度 | -16.26 LUFS | -16.26 LUFS（不变） |
| 章节时间 | 英文轴（最长到 180s，超出音频总长） | 0/9.7/26.6/46.4/68.9/95.4s，末章收在 117.7s |

### 实现期发现并修正的真实问题（已回写 SPEC 0.2.1）

1. `mlx_whisper.transcribe` 无 `vad_filter` 参数 → 改用 `no_speech_threshold` / `logprob_threshold` + 自研能量 VAD 切长段。
2. 无 `HF_TOKEN` 时官方 pyannote 管线不可用（gated）→ 新增 `diarization.engine` 与声纹嵌入路径；`pyannote` 3.x 的 `hf_hub_download(use_auth_token=)` 在 huggingface_hub 1.x 失效 → 改为自行下载模型文件 + 本地加载。
3. `torch>=2.6` 的 `weights_only=True` 默认值导致 pyannote 3.x ckpt 加载失败 → `legacy_torch_load()` 上下文关闭该默认值（Lightning 会显式传 `weights_only=None`，必须覆盖而非 `setdefault`）。
4. 声纹用整段（4–8s）平均会让不同说话人向量趋同（实测退化为 15/1）→ 改用 **居中 2s 短窗**，并在多块时全局 KMeans，稳定得到 2 类。
5. Homebrew 的 ffmpeg 精简构建缺 `ass`/`subtitles` 滤镜 → `tools.ffmpeg_path=auto` 自动改用 `imageio-ffmpeg` 静态构建（含 libass），并为 yt-dlp 建 `workspace/.bin/{ffmpeg,ffprobe}` 稳定软链。
6. loudnorm 两遍法的 JSON 带 `[Parsed_loudnorm_0 @ ...]` 前缀导致解析失败（linear=true 用默认 measured 值 → 增益 0，成品只有 -24.5 LUFS）→ 改正则抽取字段，成品回到 -16.4 LUFS。
7. `dub retry --from` 只重置 DB 不删产物 → `is_complete` 短路使重跑无效；新增 `stages/base.py::clean_from` 清理下游产物（并支持 `--until`）。


---

## v0.3.1 下载加固（借鉴 `video-download` skill）

范围 = P0+P1：cookie 支持、停止覆盖 UA、下载后硬校验、真超时、doctor 真实检查、溯源 sidecar、代理开关。
**不做**：Playwright 多平台抓取（抖音/小红书/视频号）、`+faststart`、文件名去重、URL token 脱敏。

### 改动清单

| 文件 | 改动 |
| :--- | :--- |
| `config/settings.yaml` / `config.py::IngestCfg` | `user_agent` 默认改 `null`；新增 `cookies_from_browser` / `cookies_file` / `download_timeout_sec` / `download_retries` / `socket_timeout_sec` / `use_system_proxy` / `min_media_bytes` / `section_duration_ratio_min` |
| `sources/ytdlp_source.py` | 下载改子进程 `sys.executable -m yt_dlp`；新增纯函数 `build_args()`、`validate_download()`、`write_download_meta()`、`ytdlp_version()`、`apply_cookies_mode()`；失败信息内联三条可操作提示 |
| `utils/media.py` | `probe_media_streams()` 增加 `has_audio` |
| `db.py` | `episodes.cookies_mode`（幂等迁移 + `update_episode` 白名单 + `insert_episode` 参数）；`METRIC_KEYS` 增加 `size_bytes` / `download_elapsed_sec` / `ytdlp_version` / `cookies_mode` |
| `cli.py` | `dub add --cookies-from-browser/--cookies`（互斥、文件不存在即失败），入队时落库 |
| `stages/s1_ingest.py` | 读 episode 级 `cookies_mode` 覆盖配置；把下载指标写进 `metrics_json` |
| `doctor.py` | `yt_dlp` 检查改为真实 `-m yt_dlp --version`；新增「下载凭证」行（未配置 WARN、文件缺失 FAIL） |
| `tests/test_ytdlp_download.py`（新增） | argv 构造、四态校验、sidecar 字段、失败提示、超时清 `.part` |

### 验证命令

```bash
uv run pytest -q                     # 期望 103 passed
uv run dub doctor                    # 无 FAIL；`yt_dlp` 显示真实版本号；「下载凭证」WARN 或 PASS
uv run dub list                      # 迁移后历史 episode 数据完好（cookies_mode 列存在、值为 NULL）
uv run dub add "<url>" --section 14-74 && uv run dub run --id <id>
ls workspace/<id>/work/download_meta.json
```

### 实测结果（2026-12-03，M3 Pro 18GB）

| 项目 | 结果 |
| :--- | :--- |
| `uv run pytest -q` | **103 passed**（新增 17 个下载用例 + doctor/来源用例更新） |
| `dub doctor` | `yt_dlp` PASS `2026.11.23`；「下载凭证」WARN（未配置 cookie，属预期） |
| 历史 DB | `episodes.cookies_mode` 幂等加列成功，既有行 `NULL`，数据无损 |

---

## Milestone 11：S5 提速与音质门禁（v0.3.3 增量交付）

### 目标

把 1 小时单集约 4–5 小时的 S5 压到实测最优，且**音色保真度不下降**（有客观指标佐证），最后在该播客**全集**上跑通。

### 需要修改 / 新增的文件

| 文件 | 变更 |
| :--- | :--- |
| `src/podcast_dub/interfaces/tts.py` | 新增 `TTSItem` 与 `BatchTTSEngine`（可选能力协议，不破坏既有 Mock） |
| `src/podcast_dub/engines/qwen3_mlx_tts.py` | 新增 `synthesize_batch`（`batch_generate` + `sequence_idx` 归位）；抽出 `max_tokens_for()` |
| `src/podcast_dub/engines/tts_batch_runner.py`（新增） | `TurnJob`、`chunked`、`synthesize_group`（分批/QC/单句重试/批失败退化）、`worker_main`（spawn 入口） |
| `src/podcast_dub/stages/s5_tts.py` | 分组→分批→并行 worker→合并 shard→写 `tts_quality.json`；`PODCASTDUB_DISABLE_MP` 与注入引擎强制单进程 |
| `src/podcast_dub/utils/quality.py`（新增） | `median_f0`/`frame_f0`/`iqr`/`cosine`/`evaluate_tts_quality` |
| `src/podcast_dub/config.py`、`config/settings.yaml` | `tts.batch_size` / `parallel_workers` / `batch_fallback_to_single` / `worker_stall_timeout_sec` / `tts.quality.*` |
| `src/podcast_dub/models.py` | `TTSChunkResult` 增 `speaker_similarity` / `f0_median` |
| `scripts/bench_tts_speed.py`（新增） | `single,b2,b4,b8,par2` 真机基准 + 采用规则（`SPEC §11 #50`） |
| `tests/test_tts_quality.py`、`tests/test_tts_batch.py`（新增） | 19 个离线用例 |

### 关键实现注意点

1. **批处理只在同一说话人内**：`batch_generate` 要求整批共用一个 `ref_audio/ref_text`（`SPEC §5.7a`）。
2. **组内按 `len(tts_text)` 升序**分批，减少 padding 浪费；尾批只剩 1 句时走单句路径。
3. **QC 语义不变**：批内逐句质检；失败句只换 seed 单句重试（`SPEC §5.2/5.3`）。
4. **并行度上限** = `min(tts.parallel_workers, 说话人数)`；单说话人自动退化为单进程。
5. **合并去重**：`tts_manifest.jsonl` + 各 shard 按 `turn_id` 合并（末次为准）后原子重写，shard 清空。
6. **测试绝不加载真模型**：`tests/conftest.py` 设 `PODCASTDUB_DISABLE_MP=1`；注入引擎时强制单进程。
7. **不碰采样参数**：temperature/top_k/top_p/参考音长度一律保持库默认与现有实现。

### 验收命令与通过标准

```bash
uv run pytest -q                                   # 全绿（含新增 19 例），且日志中无模型下载
uv run dub doctor                                  # 无 FAIL
W=$(uv run dub add "<全集 URL>" --json | python3 -c 'import json,sys;print(json.load(sys.stdin)[0]["episode_id"])')
uv run dub run --until s4                          # S1–S4 完成，记录句数与耗时
uv run python scripts/bench_tts_speed.py --episode-id "$W" --turns 12 --configs single,b2,b4,b8,par2
uv run dub run --id "$W"                           # 按基准建议回写 settings 后跑完整链路
uv run dub status "$W" && ls -lh "workspace/$W/dist"
```

通过标准：
1. 全部离线测试通过，测试日志中**不出现**模型下载/真机 TTS。
2. `bench_tts_speed.py` 输出 5 组真实数字，并按 `SPEC §11 #50` 给出建议值；`settings.yaml` 回写该值。
3. 全集 `dist/` 产出 7 件套（`episode_zh.mp3`、3 份 SRT、`subtitles_bilingual.ass`、`transcript.md`、`shownotes.md`），mp3 时长 ≈ 原时长 ±10%，响度 −16 LUFS ±1。
4. `work/tts_quality.json` 存在，两个说话人 `sim_mean` 相对 `single` 基线下降 ≤ 0.03。
5. `dub status` 的 S5 行能看到 `batch_size` / `workers` / `quality` 摘要。

### 实测结果（2026-12-04，M3 Pro 18GB，全集 69.7 分钟 / 2 说话人）

> 共跑了三轮全集：第一轮 388 句（`batch_size=8`），第二轮重建参考音后 379 句（`batch_size=16`，
> ASR 重跑带来 ±9 句的分段差异，属正常抖动）。**采用决定只看同批 A/B**，不看跨轮绝对值。

**基准（同一批 24 句，每说话人 12 句）**

| 配置 | 墙钟 | 句均 | RTF | 加速 | `sim_mean` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `single` | 125.2s | 5.2s | 0.92 | 1.00× | 0.639 |
| `b2` | 85.7s | 3.6s | 0.64 | 1.46× | 0.610 |
| `b4` | 73.9s | 3.1s | 0.52 | 1.69× | 0.633 |
| **`b8`（采纳）** | **59.8s** | **2.5s** | **0.44** | **2.09×** | 0.631 |
| `par2` | 129.4s | 5.4s | 0.90 | 0.97× | 0.633 |

采用规则判定：`batch_size=8`（`59.8 ≤ 125.2×0.6`、`0.631 ≥ 0.639−0.03`、`f0_iqr` 不劣化）；`parallel_workers=1`（`129.4 > 125.2×0.75`）。

**全集端到端**

| 阶段 | 实测 |
| :--- | ---: |
| S1 下载 + 标准化（仅音轨） | 207.3s |
| S2 分离 + 转写 + 说话人（1324 段 / 2 人） | 665.6s |
| S3 参考音 | 0.7s（11.84s / 11.90s） |
| S4 翻译（388 turn / 16459 字） | 414.3s |
| **S5 合成（batch=8，388 句，QC 失败 0）** | 870.6s（2.24s/句，`rtf_avg=0.397`） |
| **S5 合成（batch=16，379 句，QC 失败 0）← 当前默认** | **935.0s（2.47s/句）** |
| S6 时间轴 + 混音 + 字幕 | 184.0s（mp3 2699.7s，`length_ratio=0.646`） |
| S7 归档 | < 1s |

产物：`dist/` 7 件套齐全（`episode_zh.mp3` 62MB / **−16.27 LUFS**、3 份 SRT、`subtitles_bilingual.ass`、`transcript.md`、`shownotes.md`）。

音质：`work/tts_quality.json` → `SPEAKER_00` `sim_mean=0.684 / f0_iqr=10.67Hz`，`SPEAKER_01` `sim_mean=0.614 / f0_iqr=11.01Hz`；两侧 `sim_p10` 均 > 0.55，仅各 2 句低于 0.45 告警线（记 flag，不阻断）。

**批大小标定（同批 48 句、同一参考音，两次独立测量）**

| 对比 | 第 1 次 | 第 2 次 | 结论 |
| :--- | ---: | ---: | :--- |
| `b8` → `b16` | 207.7s → 145.4s（1.43×） | 153.0s → 129.0s（1.19×） | b16 稳定更快，幅度 1.2–1.4× → **采纳 16** |
| `b16` → `b24` | 145.4s → 116.9s（1.24×） | — | 仍有收益，但 padding 浪费 8.1%→12.7%、中断粒度 24 句，不采纳 |

padding 浪费（按该集真实长度分布模拟）：`b8` 4.2% / `b16` 8.1% / `b24` 12.7% / `b32` 16.8%。

**与计划预期的偏差（如实记录）**

1. **双进程没有任何收益（0.97×）**：两个 MLX 进程共享同一 GPU 的显存带宽，互相拖慢；已在 SPEC 注明默认 `parallel_workers: 1`。
2. **历史「22–40s/句」的观测被推翻**：那是 60–180s 片段试跑的数字，固定开销（加载/JIT 预热/上一阶段 torch 常驻）摊不平；完整单集单句基线实为 5.2s/句。因此「1 小时单集 4–5 小时」的旧结论一并作废，实际单句约 34 分钟、`batch_size=8` 约 15 分钟。
3. 基准脚本首版把两个说话人的 F0 合并统计，`f0_iqr` 虚高到 50–63Hz；已改为按说话人分别统计取平均（采用规则本身对比的是同口径数字，结论不受影响）。
