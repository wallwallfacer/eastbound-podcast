#!/usr/bin/env bash
# PodcastDub 端到端冒烟脚本（用户手动执行）
#
# 需要：~5GB 模型下载（Qwen3-TTS 1.7B + whisper-large-v3-turbo + demucs + wespeaker）、
#       真实 LLM_API_KEY（或 GRABGPT_API_KEY）与可选 HF_TOKEN。
#
# 用法：
#   bash scripts/smoke_90s.sh                 # 本地 90 秒样本
#   bash scripts/smoke_90s.sh --url <链接>     # 直接从链接抓取（可配合 --section）
set -euo pipefail

cd "$(dirname "$0")/.."

URL=""
SECTION=""
ARGS=("$@")
for ((i=0; i<${#ARGS[@]}; i++)); do
  case "${ARGS[$i]}" in
    --url) URL="${ARGS[$((i+1))]}" ;;
    --section) SECTION="${ARGS[$((i+1))]}" ;;
  esac
done

echo "== 0/5 doctor =="
uv run dub doctor

if [ -n "$URL" ]; then
  echo "== 1/5 add (URL) =="
  uv run dub add "$URL" ${SECTION:+--section "$SECTION"} || true
  EPISODE_ID="$(uv run dub list --json | python3 -c '
import json, sys
rows = json.load(sys.stdin)
key = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] else None
cand = [r for r in rows if (key is None or r["source_uri"].endswith(key))] or rows
print(cand[-1]["episode_id"])' "${SECTION:+#section=$SECTION}")"
  echo "episode_id=$EPISODE_ID"
  echo "== 2/5 run (含下载) =="
  uv run dub run --id "$EPISODE_ID" ${SECTION:+--section "$SECTION"}
else
  SAMPLE="${SAMPLE:-./sample_90s_interview.mp4}"
  [ -f "$SAMPLE" ] || { echo "缺少样本文件 $SAMPLE（或用 --url 指定链接）" >&2; exit 2; }
  echo "== 1/5 add (local) =="
  uv run dub add "$SAMPLE" || true
  EPISODE_ID="$(uv run dub list --json | python3 -c 'import json,sys; print(json.load(sys.stdin)[-1]["episode_id"])')"
  echo "episode_id=$EPISODE_ID"
  echo "== 2/5 run =="
  uv run dub run --id "$EPISODE_ID"
fi

echo "== 3/5 status =="
uv run dub status "$EPISODE_ID"

echo "== 4/5 产物与时间轴自检 =="
EPISODE_DIR="$(uv run dub list --json | python3 -c "import json,sys; print([r['workspace_path'] for r in json.load(sys.stdin) if r['episode_id']=='$EPISODE_ID'][0])")"
ls -lh "workspace/$EPISODE_DIR/dist"
[ -f "workspace/$EPISODE_DIR/dist/episode_zh.mp4" ] && { echo "FAIL: v0.3.0 不应再产出 MP4" >&2; exit 1; }
uv run python - "$EPISODE_DIR" <<'PYEOF'
import json, sys
from pathlib import Path

ep = Path("workspace") / sys.argv[1]
tl = json.loads((ep / "work" / "timeline.json").read_text())
turns = sorted(tl["turns"].items(), key=lambda kv: kv[1])

# 每条时长来自 tts_manifest
man = json.loads((ep / "work" / "tts_manifest.json").read_text())
durs = {str(i["turn_id"]): i["actual_duration"] for i in man["items"]}
speech = sum(durs.get(tid, 0.0) for tid, _ in turns)
total = tl["total_duration"]
ratio = speech / total if total else 0.0

gaps = []
for i in range(len(turns) - 1):
    tid_a, start_a = turns[i]
    _, start_b = turns[i + 1]
    gaps.append(start_b - (start_a + durs.get(tid_a, 0.0)))

print(f"语音 {speech:.1f}s / 总长 {total:.1f}s = {ratio:.1%}；原英文轴 {tl['english_span_sec']:.1f}s；比例 {tl['length_ratio']:.2f}")
print(f"句间静音：max={max(gaps or [0]):.2f}s min={min(gaps or [0]):.2f}s 共 {len(gaps)} 段")

import yaml

cfg = yaml.safe_load(Path("config/settings.yaml").read_text())
max_gap = float(cfg["mastering"]["max_turn_gap_sec"])
ok = ratio >= 0.90 and (not gaps or max(gaps) <= max_gap + 0.05)
print("时间轴自检：" + ("PASS" if ok else "FAIL"))
sys.exit(0 if ok else 1)
PYEOF

echo "== 5/5 人工验收 =="
cat <<'EOF'
请检查：
  1. dist/episode_zh.mp3 中主持人与嘉宾声色与原始英文一致，且两人可区分；
  2. 中英混读自然（LLM / PMF / Agent / Scaling Law 等保持英文）；
  3. **句间没有明显长停顿**（中文比英文短是正常的，不应补静音）；
  4. dist/subtitles_bilingual.srt / subtitles_zh.srt / subtitles_en.srt 齐全；
  5. dist/transcript.md 与 dist/shownotes.md 内容完整，且章节时间不超过音频总长；
  6. publisher.enabled=true 时把 feed.xml 丢给 Podcast Validator 校验。
EOF
