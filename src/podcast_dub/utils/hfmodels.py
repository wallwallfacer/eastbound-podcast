"""HuggingFace 模型文件本地化下载（绕过 gated 仓库的 token 参数问题）。

pyannote.audio 3.x 调用 `hf_hub_download(use_auth_token=...)`，在 huggingface_hub 1.x
已移除该参数；这里的做法是自行把公开模型文件下载到本地目录，再用本地路径加载。
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import httpx

log = logging.getLogger(__name__)

DEFAULT_FILES = ("config.yaml", "pytorch_model.bin")


def hf_endpoint() -> str:
    return (os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")


def model_cache_root() -> Path:
    env = os.environ.get("PODCAST_DUB_MODEL_CACHE")
    if env:
        return Path(env).expanduser()
    return Path.home() / ".cache" / "podcastdub" / "models"


def ensure_model_files(
    model_id: str,
    files: tuple[str, ...] = DEFAULT_FILES,
    cache_root: Path | None = None,
    timeout: float = 120.0,
) -> Path:
    """下载模型必要文件并返回本地目录（已存在则跳过）。"""
    root = (cache_root or model_cache_root()) / model_id.replace("/", "--")
    root.mkdir(parents=True, exist_ok=True)
    headers = {}
    token = os.environ.get("HF_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as client:
        for name in files:
            target = root / name
            if target.exists() and target.stat().st_size > 0:
                continue
            url = f"{hf_endpoint()}/{model_id}/resolve/main/{name}"
            log.info("下载模型文件 %s ...", url)
            resp = client.get(url)
            if resp.status_code != 200:
                raise RuntimeError(f"下载失败 {url} (HTTP {resp.status_code})")
            tmp = target.with_suffix(target.suffix + ".tmp")
            tmp.write_bytes(resp.content)
            tmp.replace(target)
    return root
