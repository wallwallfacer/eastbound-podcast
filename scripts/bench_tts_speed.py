#!/usr/bin/env python
"""S5 真机提速基准（不进 CI，会真正加载 TTS 模型）。

对同一批句子跑多组配置，输出墙钟/RTF/内存/音质，用于决定 `tts.batch_size` 与
`tts.parallel_workers`（SPEC §Stage 5 提速采用规则）。

用法::

    uv run python scripts/bench_tts_speed.py --episode-id 20261201_xxx \
        --turns 12 --configs single,b2,b4,b8,par2
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from podcast_dub.config import load_settings  # noqa: E402
from podcast_dub.engines.qwen3_mlx_tts import Qwen3MlxTTSEngine  # noqa: E402
from podcast_dub.engines.tts_batch_runner import (  # noqa: E402
    TurnJob,
    synthesize_group,
    worker_main,
)
from podcast_dub.models import SpeakerRefs, TranslatedDocument  # noqa: E402
from podcast_dub.utils.media import read_wav_mono  # noqa: E402
from podcast_dub.utils.quality import (  # noqa: E402
    _SpeakerEmbedder,
    cosine,
    iqr,
    median_f0,
)

log = logging.getLogger("bench")


def pick_jobs(doc: TranslatedDocument, per_speaker: int) -> dict[str, list[TurnJob]]:
    """每个说话人均匀抽取 per_speaker 句（固定顺序，保证各配置可比）。"""
    groups: dict[str, list] = {}
    for turn in doc.turns:
        groups.setdefault(turn.speaker, []).append(turn)
    picked: dict[str, list[TurnJob]] = {}
    for speaker, turns in groups.items():
        ordered = sorted(turns, key=lambda t: t.turn_id)
        if len(ordered) > per_speaker:
            idx = np.linspace(0, len(ordered) - 1, per_speaker).round().astype(int)
            ordered = [ordered[int(i)] for i in sorted(set(idx.tolist()))]
        picked[speaker] = [TurnJob.from_turn(t) for t in ordered]
    return picked


def run_serial(cfg, groups, refs, out_dir: Path) -> list[tuple[str, Path]]:
    engine = Qwen3MlxTTSEngine(cfg)
    produced: list[tuple[str, Path]] = []
    try:
        for speaker, jobs in groups.items():
            ref = refs[speaker] if speaker in refs else next(iter(refs.values()))
            synthesize_group(
                cfg,
                engine,
                out_dir,
                speaker,
                Path(ref.ref_audio_path),
                ref.ref_text,
                jobs,
                lambda r, spk=speaker: produced.append((spk, Path(r.wav_path))),
            )
    finally:
        engine.unload()
    return produced


def run_parallel(cfg, groups, refs, out_dir: Path) -> list[tuple[str, Path]]:
    ctx = mp.get_context("spawn")
    procs = []
    for speaker, jobs in groups.items():
        ref = refs[speaker] if speaker in refs else next(iter(refs.values()))
        payload = {
            "cfg": cfg.model_dump(),
            "work": str(out_dir),
            "shard": str(out_dir / f"shard_{speaker}.jsonl"),
            "speaker": speaker,
            "ref_audio_path": str(ref.ref_audio_path),
            "ref_text": ref.ref_text,
            "jobs": [job.to_dict() for job in jobs],
        }
        proc = ctx.Process(target=worker_main, args=(payload,))
        proc.start()
        procs.append(proc)
    for proc in procs:
        proc.join()
    produced: list[tuple[str, Path]] = []
    for speaker in groups:
        shard = out_dir / f"shard_{speaker}.jsonl"
        if not shard.exists():
            continue
        for line in shard.read_text(encoding="utf-8").split("\n"):
            if not line.strip():
                continue
            item = json.loads(line)
            produced.append((item.get("speaker", speaker), Path(item["wav_path"])))
    return produced


def score_quality(pairs: list[tuple[str, Path]], refs, cfg) -> dict:
    """按说话人分别统计后取平均（跨说话人合并会虚高 F0 IQR）。"""
    embedder = _SpeakerEmbedder(cfg)
    sims: list[float] = []
    f0s: list[float] = []
    per_speaker_f0: dict[str, list[float]] = {}
    per_speaker_sim: dict[str, list[float]] = {}
    try:
        ref_emb: dict[str, np.ndarray] = {}
        for speaker, ref in refs.items():
            audio, sr = read_wav_mono(ref.ref_audio_path)
            emb = embedder.embed(audio, sr)
            if emb is not None:
                ref_emb[speaker] = emb
        for speaker, path in pairs:
            if not path.exists():
                continue
            audio, sr = read_wav_mono(path)
            f0 = median_f0(audio, sr)
            if f0:
                f0s.append(f0)
                per_speaker_f0.setdefault(speaker, []).append(f0)
            ref_vec = ref_emb.get(speaker)
            if ref_vec is None and ref_emb:
                ref_vec = next(iter(ref_emb.values()))
            emb = embedder.embed(audio, sr)
            if emb is not None and ref_vec is not None:
                sim = cosine(ref_vec, emb)
                sims.append(sim)
                per_speaker_sim.setdefault(speaker, []).append(sim)
    finally:
        embedder.unload()
    return {
        "sim_mean": round(float(np.mean(sims)), 4) if sims else None,
        "f0_median": round(float(np.median(f0s)), 2) if f0s else None,
        "f0_iqr": round(iqr(f0s), 2) if f0s else None,
        "n_audio": len(pairs),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode-id", required=True)
    ap.add_argument("--turns", type=int, default=12, help="每个说话人抽多少句")
    ap.add_argument("--configs", default="single,b2,b4,b8")
    ap.add_argument("--parallel-batch", type=int, default=4)
    ap.add_argument("--out", default=".scratch/bench_tts.json")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_settings()
    base = cfg.episode_dir(args.episode_id)
    work = base / "work"
    if not (work / "translated_zh.json").exists():
        print(f"[x] {work}/translated_zh.json 不存在，先跑 dub run --until s4")
        return 2

    doc = TranslatedDocument.model_validate(json.loads((work / "translated_zh.json").read_text()))
    refs = SpeakerRefs.model_validate(json.loads((work / "speaker_refs.json").read_text())).refs
    groups = pick_jobs(doc, args.turns)
    total = sum(len(v) for v in groups.values())
    print(f"[i] 抽到 {total} 句 / {len(groups)} 个说话人：{[f'{k}={len(v)}' for k, v in groups.items()]}")

    results: list[dict] = []
    baseline: dict | None = None
    for name in [c.strip() for c in args.configs.split(",") if c.strip()]:
        out_dir = Path(".scratch") / f"bench_{name}"
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg.tts.batch_size = 1
        cfg.tts.parallel_workers = 1
        runner = run_serial
        if name.startswith("b") and name[1:].isdigit():
            cfg.tts.batch_size = int(name[1:])
        elif name == "par2":
            cfg.tts.parallel_workers = 2
            cfg.tts.batch_size = args.parallel_batch
            runner = run_parallel
        elif name != "single":
            print(f"[!] 跳过未知配置 {name}")
            continue

        t0 = time.time()
        try:
            produced = runner(cfg, groups, refs, out_dir)
        except Exception as exc:  # noqa: BLE001
            print(f"[x] 配置 {name} 失败：{exc}")
            logging.exception("配置 %s 失败", name)
            continue
        elapsed = time.time() - t0
        audio_seconds = 0.0
        for _speaker, path in produced:
            if path.exists():
                audio, sr = read_wav_mono(path)
                audio_seconds += len(audio) / sr
        quality = score_quality(produced, refs, cfg)
        entry = {
            "config": name,
            "batch_size": cfg.tts.batch_size,
            "workers": 1 if runner is run_serial else 2,
            "turns": len(produced),
            "wall_sec": round(elapsed, 1),
            "per_turn_sec": round(elapsed / max(1, len(produced)), 1),
            "audio_sec": round(audio_seconds, 1),
            "rtf": round(elapsed / audio_seconds, 3) if audio_seconds else None,
            **quality,
        }
        if baseline is None:
            baseline = entry
        entry["speedup"] = round(baseline["wall_sec"] / elapsed, 2) if elapsed else None
        results.append(entry)
        print(
            f"[{name}] {entry['wall_sec']}s / {entry['turns']} 句 = {entry['per_turn_sec']}s/句 "
            f"(RTF {entry['rtf']}, 加速 {entry['speedup']}x, sim {entry['sim_mean']}, f0iqr {entry['f0_iqr']})"
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"episode_id": args.episode_id, "results": results}, ensure_ascii=False, indent=2))

    print("\n| 配置 | 句子 | 墙钟(s) | 句均(s) | RTF | 加速 | sim_mean | f0_iqr |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for entry in results:
        print(
            f"| {entry['config']} | {entry['turns']} | {entry['wall_sec']} | {entry['per_turn_sec']} | "
            f"{entry['rtf']} | {entry['speedup']}x | {entry['sim_mean']} | {entry['f0_iqr']} |"
        )

    # 采用规则（SPEC §Stage 5）
    base = results[0]
    best_batch = 1
    for entry in results[1:]:
        if not entry["config"].startswith("b") or entry["sim_mean"] is None or base["sim_mean"] is None:
            continue
        faster = entry["wall_sec"] <= base["wall_sec"] * 0.6
        sim_ok = entry["sim_mean"] >= base["sim_mean"] - 0.03
        f0_ok = (entry["f0_iqr"] or 0) <= (base["f0_iqr"] or 0) * 1.25
        if faster and sim_ok and f0_ok:
            best_batch = max(best_batch, entry["batch_size"])
    par = next((e for e in results if e["config"] == "par2"), None)
    workers = 2 if par and par["wall_sec"] <= base["wall_sec"] * 0.75 else 1
    print(f"\n建议：tts.batch_size={best_batch}  tts.parallel_workers={workers}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
