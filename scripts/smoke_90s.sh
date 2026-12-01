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

echo "== 4/5 产物 =="
EPISODE_DIR="$(uv run dub list --json | python3 -c "import json,sys; print([r['workspace_path'] for r in json.load(sys.stdin) if r['episode_id']=='$EPISODE_ID'][0])")"
ls -lh "workspace/$EPISODE_DIR/dist"

echo "== 5/5 人工验收 =="
cat <<'EOF'
请检查：
  1. dist/episode_zh.mp3 中主持人与嘉宾声色与原始英文一致，且两人可区分；
  2. 中英混读自然（LLM / PMF / Agent / Scaling Law 等保持英文）；
  3. dist/episode_zh.mp4 字幕与语音同步（静态封面分支帧率 5fps）；
  4. dist/subtitles_bilingual.srt / subtitles_zh.srt / subtitles_en.srt 齐全；
  5. dist/transcript.md 与 dist/shownotes.md 内容完整；
  6. publisher.enabled=true 时把 feed.xml 丢给 Podcast Validator 校验。
EOF
