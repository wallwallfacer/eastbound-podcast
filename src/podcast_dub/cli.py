"""Typer CLI（SPEC §7）。"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

from .config import Settings, load_settings
from .db import Database
from .models import EpisodeMeta, SourceCandidate
from .utils.io import attach_section_suffix, make_episode_id

app = typer.Typer(add_completion=False, help="PodcastDub — 英文长访谈全自动中文译制流水线")
console = Console()


def setup_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(message)s",
        datefmt="%H:%M:%S",
        handlers=[RichHandler(console=console, rich_tracebacks=False, show_path=False)],
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)


ASR_SOURCES = ("auto", "captions", "whisper")


def apply_asr_override(cfg: Settings, value: str | None) -> None:
    """`--asr` 单次覆盖（不落库），用于某集字幕不可信时的逃生。"""
    if not value:
        return
    if value not in ASR_SOURCES:
        console.print(f"[red]--asr 只支持 {' / '.join(ASR_SOURCES)}[/red]")
        raise typer.Exit(code=2)
    cfg.asr.source = value


def candidate_to_meta(candidate: SourceCandidate, cfg: Settings) -> EpisodeMeta:
    meta = EpisodeMeta(
        episode_id=make_episode_id(
            candidate.title_en or candidate.source_uri, candidate.source_uri, candidate.upload_date
        ),
        source_uri=candidate.source_uri,
        source_type=candidate.source_type,
        feed_url=candidate.feed_url,
        rss_item_guid=candidate.rss_item_guid,
        title_en=candidate.title_en or candidate.source_uri,
        channel_name=candidate.channel_name or "",
        upload_date=candidate.upload_date,
        duration_sec=float(candidate.duration_sec or 0.0),
        description_en=candidate.description_en,
        has_video=False,
    )
    return meta


@app.command()
def doctor(deep: bool = typer.Option(False, "--deep", help="真实加载 pyannote/TTS 模型各一次（慢，需要 HF Token）")):
    """Apple Silicon 环境自检。"""
    from .doctor import FAIL, run_checks

    setup_logging(False)
    cfg = load_settings()
    results = run_checks(cfg, deep=deep)
    table = Table(title="PodcastDub doctor")
    table.add_column("检查项")
    table.add_column("状态")
    table.add_column("详情", overflow="fold")
    for item in results:
        style = {"PASS": "green", "WARN": "yellow", "FAIL": "red", "SKIP": "dim"}.get(item.status, "")
        table.add_row(item.name, f"[{style}]{item.status}[/{style}]", item.detail)
    console.print(table)
    if any(r.status == FAIL for r in results):
        raise typer.Exit(code=1)


@app.command()
def add(
    uri: str = typer.Argument(..., help="本地文件 / 单集 URL / 播客 RSS"),
    latest: int = typer.Option(1, "--latest", help="RSS 模式下拉取最新 N 期"),
    match: str | None = typer.Option(None, "--match", help="RSS 模式按标题关键词过滤"),
    force: bool = typer.Option(False, "--force", help="source_uri 已存在时重新入队"),
    section: str | None = typer.Option(None, "--section", help="只下载片段，如 14-74（秒）"),
    cookies_from_browser: str | None = typer.Option(
        None, "--cookies-from-browser", help="反爬：读浏览器 cookie，如 chrome / 'chrome:Profile 1'"
    ),
    cookies: str | None = typer.Option(None, "--cookies", help="反爬：Netscape cookies.txt 路径"),
    as_json: bool = typer.Option(False, "--json", help="输出可解析的 JSON（含 episode_id，便于脚本接力）"),
):
    """发现单集并写入 SQLite 队列。"""
    setup_logging()
    cfg = load_settings()
    if cookies_from_browser and cookies:
        console.print("[red]--cookies-from-browser 与 --cookies 不能同时使用[/red]")
        raise typer.Exit(code=2)
    if cookies and not Path(cookies).expanduser().exists():
        console.print(f"[red]cookie 文件不存在：{cookies}[/red]")
        raise typer.Exit(code=2)
    cookies_mode: str | None = None
    if cookies_from_browser:
        cookies_mode = f"browser:{cookies_from_browser}"
    elif cookies:
        cookies_mode = f"file:{Path(cookies).expanduser()}"
    if section:
        cfg.ingest.section = section
    db = Database(cfg.db_path)
    from .stages.s1_ingest import pick_adapter

    try:
        adapter = pick_adapter(cfg, uri)
    except RuntimeError:
        console.print(f"[red]无法识别的输入：{uri}[/red]")
        raise typer.Exit(code=2) from None

    candidates = adapter.discover(uri, latest=latest, match=match)
    if not candidates:
        console.print("[red]没有发现任何候选单集[/red]")
        raise typer.Exit(code=1)

    results: list[dict] = []
    added = 0
    for candidate in candidates:
        # 同一 URL 的不同片段视为不同单集（去重键带 #section=）
        candidate.source_uri = attach_section_suffix(candidate.source_uri, section or cfg.ingest.section)
        existing = db.find_by_source_uri(candidate.source_uri)
        if existing:
            if not force:
                results.append(
                    {
                        "episode_id": existing["episode_id"],
                        "added": False,
                        "reason": "duplicate",
                        "source_uri": candidate.source_uri,
                        "title_en": existing["title_en"],
                        "status": existing["status"],
                    }
                )
                if not as_json:
                    console.print(
                        f"[yellow]已存在，跳过：{existing['episode_id']}[/yellow] "
                        f"（查看进度：dub status {existing['episode_id']}）"
                    )
                continue
            db.delete_episode(existing["episode_id"])
        meta = candidate_to_meta(candidate, cfg)
        workspace_path = meta.episode_id
        episode_dir = cfg.episode_dir(workspace_path)
        episode_dir.mkdir(parents=True, exist_ok=True)
        (episode_dir / "work").mkdir(exist_ok=True)
        from .utils.io import atomic_write_json

        atomic_write_json(episode_dir / "meta.json", meta)
        if db.insert_episode(meta, workspace_path, cookies_mode=cookies_mode):
            added += 1
            row = db.get_episode(meta.episode_id) or {}
            results.append(
                {
                    "episode_id": meta.episode_id,
                    "added": True,
                    "reason": None,
                    "source_uri": candidate.source_uri,
                    "title_en": meta.title_en,
                    "status": row.get("status", "pending"),
                    "workspace_path": workspace_path,
                }
            )
            if not as_json:
                console.print(f"[green]已入队[/green] {meta.episode_id}  {meta.title_en[:70]}")
        elif not as_json:
            console.print("[yellow]source_uri 冲突，跳过[/yellow]")
    db.close()

    if as_json:
        # 纯 JSON：rich 会按终端宽度折行，脚本解析会挂
        print(json.dumps(results, ensure_ascii=False, default=str))
        return

    console.print(f"共入队 {added} 条")
    for row in results:
        if row.get("added"):
            console.print(
                f"[dim]下一步：dub status {row['episode_id']}  或  dub run --id {row['episode_id']}[/dim]"
            )
            break


EPISODE_STATUSES = ("pending", "running", "completed", "failed")


@app.command("list")
def list_cmd(
    as_json: bool = typer.Option(False, "--json", help="输出 JSON"),
    status: str | None = typer.Option(None, "--status", help="只看某个状态：pending/running/completed/failed"),
):
    """列出所有任务（可用 --status 过滤）。"""
    setup_logging(False)
    if status is not None and status not in EPISODE_STATUSES:
        console.print(f"[red]未知状态 {status}，可选：{', '.join(EPISODE_STATUSES)}[/red]")
        raise typer.Exit(code=2)
    cfg = load_settings()
    db = Database(cfg.db_path)
    rows = db.list_episodes(status=status)
    if as_json:
        # 必须是可解析的纯 JSON：rich 会按终端宽度折行，不能用 console.print
        print(json.dumps(rows, ensure_ascii=False, default=str))
        db.close()
        return
    # 窄终端（含管道）下表格会把 episode_id 截断，而 id 是要复制去 status/retry/rm 的
    if console.width < 128:
        for row in rows:
            duration = f"{row['duration_sec'] or 0:.0f}s" if row["duration_sec"] else "-"
            console.print(
                f"{row['episode_id']}  {row['status']:<9} {row['current_stage'] or '-':<3} {duration:>6}"
            )
        console.print("[dim]窄终端精简视图；标题/来源等请用 `dub list --json`[/dim]")
        db.close()
        return

    title_text = f"PodcastDub tasks ({status})" if status else "PodcastDub tasks"
    table = Table(title=title_text)
    table.add_column("episode_id", no_wrap=True)
    table.add_column("title", max_width=32, overflow="ellipsis", no_wrap=True)
    for column in ("status", "stage", "时长", "源视频", "publish"):
        table.add_column(column, no_wrap=True)
    for row in rows:
        table.add_row(
            row["episode_id"],
            row["title_en"] or "",
            row["status"],
            row["current_stage"] or "-",
            f"{row['duration_sec'] or 0:.0f}s" if row["duration_sec"] else "-",
            "yes" if row["has_video"] else "no",
            row["publish_status"],
        )
    console.print(table)
    db.close()


@app.command()
def run(
    id: str | None = typer.Option(None, "--id", help="只跑指定 episode_id"),
    until: str | None = typer.Option(None, "--until", help="跑到指定阶段（s1..s7）"),
    jobs: int = typer.Option(1, "--jobs", help="并行任务数（MVP 仅支持 1）"),
    no_caffeinate: bool = typer.Option(False, "--no-caffeinate"),
    section: str | None = typer.Option(None, "--section", help="只下载片段，如 14-74（秒）"),
    asr: str | None = typer.Option(
        None, "--asr", help="本次运行的转写来源：auto | captions | whisper"
    ),
):
    """串行执行流水线。"""
    setup_logging()
    if jobs != 1:
        console.print("[red]--jobs 目前仅支持 1（并行编排属于 Phase 2）[/red]")
        raise typer.Exit(code=2)
    cfg = load_settings()
    if section:
        cfg.ingest.section = section
    apply_asr_override(cfg, asr)
    db = Database(cfg.db_path)
    from .pipeline import run_episode

    targets = [id] if id else [row["episode_id"] for row in db.list_episodes(status="pending")]
    if not targets:
        console.print("[yellow]没有待执行任务[/yellow]")
        return
    failures = 0
    for episode_id in targets:
        log_path = cfg.episode_dir(db.get_episode(episode_id)["workspace_path"]) / "pipeline.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logging.getLogger().addHandler(file_handler)
        try:
            run_episode(cfg, db, episode_id, until=until, caffeinate=not no_caffeinate)
            console.print(f"[green]完成[/green] {episode_id}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            console.print(f"[red]失败[/red] {episode_id}: {str(exc)[:300]}")
        finally:
            logging.getLogger().removeHandler(file_handler)
    db.close()
    if failures and id:
        raise typer.Exit(code=1)


@app.command()
def status(episode_id: str = typer.Argument(..., metavar="EPISODE_ID")):
    """打印心跳进度与最近阶段 metrics。"""
    setup_logging(False)
    cfg = load_settings()
    db = Database(cfg.db_path)
    row = db.get_episode(episode_id)
    if row is None:
        console.print("[red]未知任务[/red]")
        raise typer.Exit(code=1)
    episode_dir = cfg.episode_dir(row["workspace_path"])
    progress = episode_dir / "work" / "progress.json"
    if progress.exists():
        console.print(progress.read_text(encoding="utf-8"))
    table = Table(title=f"{episode_id} stage_runs")
    for column in ("stage", "status", "started", "metrics"):
        table.add_column(column, overflow="fold")
    for stage in db.stage_runs(episode_id):
        table.add_row(stage["stage_name"], stage["status"], stage["started_at"] or "", stage["metrics_json"] or "")
    console.print(table)
    db.close()


@app.command("probe-tts")
def probe_tts_cmd(
    id: str = typer.Option(..., "--id", help="episode_id"),
    turns_per_speaker: int = typer.Option(3, "--turns-per-speaker"),
    modes: str | None = typer.Option(
        None,
        "--modes",
        help="逗号分隔的路线，例如 native,xvector,voxcpm2（默认用 settings 里的配置）",
    ),
):
    """为每位说话人渲染试听样音（不写清单、不做质检门禁）。

    传 `--modes native,xvector,voxcpm2` 时，同一批句子分别用每条路线渲染到
    `work/probe/<mode>/`，并打印耗时/RTF 对比表，便于盲听验收。
    """
    setup_logging()
    cfg = load_settings()
    db = Database(cfg.db_path)
    row = db.get_episode(id)
    if row is None:
        console.print("[red]未知任务[/red]")
        raise typer.Exit(code=1)
    from .pipeline import build_context
    from .stages.base import load_meta
    from .stages.s5_tts import PROBE_MODES, probe_tts, probe_tts_modes

    episode_dir = cfg.episode_dir(row["workspace_path"])
    meta = load_meta(episode_dir)
    ctx = build_context(cfg, db, meta, row["workspace_path"], logging.getLogger("probe"))
    if modes:
        wanted = [m.strip() for m in modes.split(",") if m.strip()]
        unknown = [m for m in wanted if m not in PROBE_MODES]
        if unknown:
            console.print(f"[red]未知模式：{', '.join(unknown)}[/red]（可选：{', '.join(PROBE_MODES)}）")
            db.close()
            raise typer.Exit(code=2)
        runs = probe_tts_modes(ctx, wanted, turns_per_speaker)
        table = Table(title=f"{id} 试听对比")
        for column in ("mode", "files", "load(s)", "synth(s)", "audio(s)", "rtf"):
            table.add_column(column)
        for run in runs:
            table.add_row(
                run.mode,
                str(len(run.files)),
                f"{run.load_sec:.1f}",
                f"{run.elapsed_sec:.1f}",
                f"{run.audio_sec:.1f}",
                f"{run.rtf_avg:.2f}" if run.rtf_avg is not None else "-",
            )
        console.print(table)
        for run in runs:
            for path in run.files:
                console.print(f"[{run.mode}] {path}")
    else:
        produced = probe_tts(ctx, turns_per_speaker)
        for path in produced:
            console.print(str(path))
    db.close()


@app.command()
def retry(
    episode_id: str = typer.Argument(..., metavar="EPISODE_ID"),
    from_stage: str = typer.Option("s1", "--from", help="从该阶段起重跑"),
    until: str | None = typer.Option(None, "--until", help="跑到指定阶段（s1..s7）"),
    asr: str | None = typer.Option(
        None, "--asr", help="本次运行的转写来源：auto | captions | whisper"
    ),
):
    """重置指定阶段及之后的状态并重新执行。"""
    setup_logging()
    cfg = load_settings()
    apply_asr_override(cfg, asr)
    db = Database(cfg.db_path)
    row = db.get_episode(episode_id)
    if row is None:
        console.print("[red]未知任务[/red]")
        raise typer.Exit(code=1)
    db.reset_from_stage(episode_id, from_stage)
    from .pipeline import build_context, run_episode
    from .stages.base import clean_from, load_meta

    episode_dir = cfg.episode_dir(row["workspace_path"])
    if (episode_dir / "meta.json").exists():
        ctx = build_context(cfg, db, load_meta(episode_dir), row["workspace_path"], logging.getLogger("retry"))
        removed = clean_from(ctx, from_stage)
        console.print(f"[yellow]已清理 {len(removed)} 个下游产物[/yellow]")
    run_episode(cfg, db, episode_id, until=until)
    db.close()


@app.command()
def publish(episode_id: str = typer.Argument(..., metavar="EPISODE_ID")):
    """单独重新触发 Stage 7。"""
    setup_logging()
    cfg = load_settings()
    db = Database(cfg.db_path)
    row = db.get_episode(episode_id)
    if row is None:
        console.print("[red]未知任务[/red]")
        raise typer.Exit(code=1)
    from .pipeline import build_context
    from .stages.base import load_meta
    from .stages.s7_archive_pub import ArchivePublishStage

    episode_dir = cfg.episode_dir(row["workspace_path"])
    ctx = build_context(cfg, db, load_meta(episode_dir), row["workspace_path"], logging.getLogger("publish"))
    previous_status = row["status"]
    run_id = db.start_stage(episode_id, "s7_archive_pub")
    try:
        metrics = ArchivePublishStage().run(ctx)
    except Exception:
        db.finish_stage(run_id, "failed", error_message="publish failed")
        db.mark_failed(episode_id, "s7_archive_pub: publish failed")
        raise
    db.finish_stage(run_id, "completed", metrics=metrics)
    # 单独重推不改变任务整体状态；七个阶段都完成时恢复 completed
    from .stages.base import STAGE_NAMES

    if previous_status == "completed" or set(STAGE_NAMES) <= db.completed_stages(episode_id):
        db.mark_completed(episode_id)
    console.print("[green]发布完成[/green]")
    db.close()


@app.command()
def rm(
    episode_id: str = typer.Argument(..., metavar="EPISODE_ID"),
    yes: bool = typer.Option(False, "--yes", "-y", help="跳过确认"),
    keep_files: bool = typer.Option(False, "--keep-files", help="只删数据库记录，保留 workspace 目录"),
    force: bool = typer.Option(False, "--force", help="任务处于 running 时也允许删除"),
):
    """删除任务（数据库记录 + workspace 目录）。"""
    setup_logging(False)
    cfg = load_settings()
    db = Database(cfg.db_path)
    row = db.get_episode(episode_id)
    if row is None:
        console.print(f"[red]未知任务 {episode_id}[/red]")
        raise typer.Exit(code=1)
    if row["status"] == "running" and not force:
        console.print(
            "[red]任务处于 running 状态，请先确认没有进程在跑，再加 --force[/red]"
        )
        raise typer.Exit(code=2)

    workspace_root = cfg.workspace.resolve()
    target = cfg.episode_dir(row["workspace_path"]).resolve()
    if target != workspace_root and workspace_root not in target.parents:
        console.print(
            f"[red]workspace_path 越界（{row['workspace_path']}），拒绝删除 workspace 之外的内容[/red]"
        )
        raise typer.Exit(code=2)

    freed = 0
    if target.is_dir():
        freed = sum(f.stat().st_size for f in target.rglob("*") if f.is_file())

    if not yes:
        action = "删除数据库记录（保留文件）" if keep_files else "删除数据库记录与 workspace 目录"
        typer.confirm(f"确认{action}：{episode_id}？", abort=True)

    db.delete_episode(episode_id)
    db.close()
    if not keep_files and target.is_dir():
        shutil.rmtree(target, ignore_errors=True)
        size = f"{freed / 1024 / 1024:.1f} MiB" if freed >= 1024 * 1024 else f"{freed / 1024:.0f} KiB"
        console.print(f"[green]已删除[/green] {episode_id}（释放 {size}）")
    else:
        console.print(f"[green]已删除记录[/green] {episode_id}（文件保留在 {target}）")


@app.command("clean-work")
def clean_work(episode_id: str = typer.Argument(..., metavar="EPISODE_ID")):
    """清理已完成任务的大体积中间 WAV。"""
    setup_logging(False)
    cfg = load_settings()
    db = Database(cfg.db_path)
    row = db.get_episode(episode_id)
    if row is None:
        console.print("[red]未知任务[/red]")
        raise typer.Exit(code=1)
    if row["status"] != "completed":
        console.print("[red]仅允许清理 status=completed 的任务[/red]")
        raise typer.Exit(code=2)
    work = cfg.episode_dir(row["workspace_path"]) / "work"
    # 必须保留重跑/试听所需的小体积文件：参考音（S3 产物）与试听样音。
    # 删掉它们会让 `dub retry --from s5` 与 `dub probe-tts` 直接失败。
    keep_dirs = {"speaker_refs", "probe"}
    keep = {"meta.json", "tts_manifest.jsonl", "tts_manifest.json", "progress.json"}
    removed = 0
    freed = 0
    for path in work.rglob("*.wav"):
        if path.name in keep or keep_dirs & set(path.relative_to(work).parts[:-1]):
            continue
        freed += path.stat().st_size
        path.unlink(missing_ok=True)
        removed += 1
    console.print(
        f"已清理 {removed} 个中间 WAV 文件（释放 {freed / 1024 / 1024:.0f} MiB；"
        "保留 work/speaker_refs 与 work/probe）"
    )
    db.close()


if __name__ == "__main__":  # pragma: no cover
    app()
