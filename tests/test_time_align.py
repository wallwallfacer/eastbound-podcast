from __future__ import annotations

import pytest

from podcast_dub.models import TranslatedTurn
from podcast_dub.stages.s6_mastering import _render_video, compute_alignment_plan


def T(i, start, end, duration=None):
    dur = duration if duration is not None else end - start
    return TranslatedTurn(
        turn_id=i,
        speaker="SPEAKER_00",
        start=start,
        end=end,
        target_duration=dur,
        max_zh_chars=max(4, int(dur * 4.4)),
        text_en="hello",
        text_zh="你好",
        tts_text="你好",
    )


def test_plan_exact_fit(cfg):
    turns = [T(0, 0.0, 10.0)]
    plan = compute_alignment_plan(turns, {0: 9.9}, cfg)
    item = plan.items[0]
    assert item.speed_ratio == 1.0
    assert item.borrowed_sec == 0.0
    assert item.needs_compress is False


def test_plan_borrows_silence(cfg):
    turns = [T(0, 0.0, 10.0)]
    plan = compute_alignment_plan(turns, {0: 10.2}, cfg)
    item = plan.items[0]
    assert item.speed_ratio == 1.0
    assert 0 < item.borrowed_sec <= cfg.mastering.max_silence_borrow_sec
    assert item.place_start == pytest.approx(cfg.mastering.turn_gap_sec)


def test_plan_speed_exactly_at_cap(cfg):
    turns = [T(0, 0.0, 10.0)]
    # avail = 10 - 0.08 = 9.92；借 0.40 -> 10.32；12.9 / 10.32 = 1.25
    plan = compute_alignment_plan(turns, {0: 12.9}, cfg)
    item = plan.items[0]
    assert item.needs_compress is False
    assert item.speed_ratio == pytest.approx(1.25, abs=1e-3)
    assert item.borrowed_sec <= cfg.mastering.max_silence_borrow_sec


def test_plan_needs_compress(cfg):
    turns = [T(0, 0.0, 10.0)]
    plan = compute_alignment_plan(turns, {0: 13.5}, cfg)
    item = plan.items[0]
    assert item.needs_compress is True
    assert item.speed_ratio == pytest.approx(cfg.mastering.max_speed_ratio)


def test_plan_shorter_audio_keeps_natural_speed(cfg):
    turns = [T(0, 5.0, 15.0)]
    plan = compute_alignment_plan(turns, {0: 6.0}, cfg)
    item = plan.items[0]
    assert item.place_start == pytest.approx(5.0)
    assert item.speed_ratio == 1.0
    assert item.needs_compress is False


def test_plan_gap_between_turns(cfg):
    turns = [T(0, 0.0, 5.0), T(1, 5.0, 10.0)]
    plan = compute_alignment_plan(turns, {0: 5.0, 1: 5.0}, cfg)
    first, second = plan.items
    assert second.place_start >= first.place_start + 5.0 + cfg.mastering.turn_gap_sec - 1e-6


def test_plan_global_drift_correction(cfg):
    turns = [T(i, i * 10.0, (i + 1) * 10.0) for i in range(5)]
    durations = {t.turn_id: 11.8 for t in turns}
    plan = compute_alignment_plan(turns, durations, cfg)
    assert plan.drift_sec != 0.0
    assert 1.0 <= plan.global_speed_ratio <= cfg.mastering.drift_global_speed_cap
    assert all(item.speed_ratio <= cfg.mastering.max_speed_ratio for item in plan.items)
    assert all(item.speed_ratio >= cfg.mastering.min_speed_ratio for item in plan.items)


def test_plan_empty():
    from podcast_dub.config import Settings

    assert compute_alignment_plan([], {}, Settings.model_construct()).items == []


# --------------------------- ffmpeg argv ---------------------------
class Recorder:
    def __init__(self):
        self.calls: list[list[str]] = []

    def __call__(self, args, ffmpeg_path="auto", check=True):
        self.calls.append([str(a) for a in args])
        return None


def test_branch_b_static_cover_argv(make_ctx, monkeypatch, tmp_path):
    ctx = make_ctx()
    ctx.meta.render_video = True
    ctx.meta.has_video = False
    recorder = Recorder()
    monkeypatch.setattr("podcast_dub.stages.s6_mastering.ffmpeg", recorder)
    monkeypatch.setattr(
        "podcast_dub.stages.s6_mastering.build_static_cover_canvas",
        lambda *a, **k: tmp_path / "bg.png",
    )
    audio = tmp_path / "episode_zh.mp3"
    audio.write_bytes(b"0")
    out = _render_video(ctx, audio, tmp_path / "subs.ass", 12.5)
    argv = recorder.calls[-1]
    joined = " ".join(argv)
    assert "-c:a" in argv and "aac" in argv
    assert "-b:a" in argv and "192k" in argv
    assert "format=yuv420p" in joined
    assert "-framerate" in argv and argv[argv.index("-framerate") + 1] == "5"
    assert "-framerate 1" not in joined
    assert "-t" in argv
    assert "-shortest" in argv
    assert out == ctx.dist / "episode_zh.mp4"


def test_branch_a_replaces_audio_and_pads(make_ctx, monkeypatch, tmp_path):
    ctx = make_ctx()
    ctx.meta.render_video = True
    ctx.meta.has_video = True
    ctx.meta.raw_media_path = str(tmp_path / "raw.mp4")
    recorder = Recorder()
    monkeypatch.setattr("podcast_dub.stages.s6_mastering.ffmpeg", recorder)
    monkeypatch.setattr("podcast_dub.stages.s6_mastering.media_duration", lambda _p: 8.0)
    audio = tmp_path / "episode_zh.mp3"
    audio.write_bytes(b"0")
    _render_video(ctx, audio, tmp_path / "subs.ass", 12.0)
    joined = " ".join(recorder.calls[-1])
    assert "tpad=stop_mode=clone:stop_duration=4.000" in joined
    assert "-c:a" in recorder.calls[-1] and "aac" in recorder.calls[-1]
    assert "copy" not in recorder.calls[-1]

    # 视频更长 -> 用 -t 截断并 WARN
    recorder.calls.clear()
    monkeypatch.setattr("podcast_dub.stages.s6_mastering.media_duration", lambda _p: 20.0)
    _render_video(ctx, audio, tmp_path / "subs.ass", 12.0)
    argv = recorder.calls[-1]
    assert "-t" in argv and argv[argv.index("-t") + 1] == "12.000"


def test_render_video_skipped_when_disabled(make_ctx):
    ctx = make_ctx()
    ctx.meta.render_video = False
    assert _render_video(ctx, ctx.work / "x.mp3", ctx.work / "x.ass", 10.0) is None
