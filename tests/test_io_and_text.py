from __future__ import annotations

import json

from podcast_dub.utils.io import atomic_write_json, atomic_write_text, make_episode_id, slug
from podcast_dub.utils.text_budget import count_zh_budget, trim_to_budget
from podcast_dub.utils.text_norm import normalize_tts_text


def test_atomic_write_is_atomic_on_failure(tmp_path, monkeypatch):
    path = tmp_path / "a.json"
    atomic_write_json(path, {"a": 1})
    assert json.loads(path.read_text())["a"] == 1

    real_replace = __import__("os").replace

    def boom(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr("os.replace", boom)
    try:
        atomic_write_text(path, "new")
    except OSError:
        pass
    monkeypatch.setattr("os.replace", real_replace)
    assert json.loads(path.read_text())["a"] == 1
    assert not list(tmp_path.glob(".*tmp"))


def test_episode_id_stable_and_deterministic():
    a = make_episode_id("Will DePue on OpenAI!", "https://x.com/a/1", None)
    b = make_episode_id("Will DePue on OpenAI!", "https://x.com/a/1", None)
    assert a == b
    assert a.endswith("_%s" % a.split("_")[-1])
    assert len(a.split("_")[-1]) == 6
    c = make_episode_id("Will DePue on OpenAI!", "https://x.com/a/2", None)
    assert a != c
    assert slug("  Hello --- World  ") == "hello-world"
    assert slug("") == "episode"


def test_count_zh_budget():
    assert count_zh_budget("你好世界") == 4
    assert count_zh_budget("hello world") == 3.0
    assert count_zh_budget("我们用 LLM 做 PMF") == 4 + 3.0
    assert count_zh_budget("你好，世界。") == 4  # 标点不计


def test_trim_to_budget_clause_level():
    text = "第一句话内容比较长，第二句话也同样很长，第三句话依然很长。"
    trimmed = trim_to_budget(text, 10)
    assert count_zh_budget(trimmed) <= 10
    assert trimmed.endswith("。")


def test_trim_single_clause_hard_cut():
    text = "这是一个没有任何标点分隔的超长句子需要被硬切处理掉多余部分"
    trimmed = trim_to_budget(text, 8)
    assert count_zh_budget(trimmed) <= 8


def test_normalize_tts_text():
    raw = "**你好**\n世界（笑）[音乐] -- 我们用 LLM 做产品"
    out = normalize_tts_text(raw, ("LLM",), spell_out=False)
    assert "\n" not in out
    assert "*" not in out
    assert "（笑）" not in out and "笑" not in out
    assert "LLM" in out
    spelled = normalize_tts_text("我们用 LLM 做产品", ("LLM",), spell_out=True)
    assert "L L M" in spelled
