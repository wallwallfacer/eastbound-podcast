"""内存释放（SPEC §2.2 铁律 1）与防休眠。"""

from __future__ import annotations

import gc
import subprocess
import sys
from contextlib import contextmanager
from typing import Iterator


def release_memory() -> None:
    """逐级能力探测 mlx 缓存清理 API，缺失静默跳过（SPEC F14）。"""
    gc.collect()
    mx = sys.modules.get("mlx.core")
    if mx is None:
        try:  # 只在已经用过 mlx 时清理，避免无谓导入
            import mlx.core as mx  # type: ignore
        except Exception:
            mx = None
    if mx is not None:
        clear = getattr(mx, "clear_cache", None) or getattr(
            getattr(mx, "metal", None), "clear_cache", None
        )
        if callable(clear):
            try:
                clear()
            except Exception:
                pass
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()
        except Exception:
            pass


@contextmanager
def prevent_sleep() -> Iterator[None]:
    """macOS `caffeinate -i -w <pid>` 包裹长任务（SPEC §2.2 铁律 3）。"""
    proc: subprocess.Popen | None = None
    try:
        proc = subprocess.Popen(
            ["caffeinate", "-i", "-w", str(__import__("os").getpid())],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        proc = None
    try:
        yield
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
