"""心跳与 work/progress.json（SPEC §2.2 铁律 5、§4.4 ProgressSnapshot）。"""

from __future__ import annotations

import time
from pathlib import Path

from ..models import ProgressSnapshot
from .io import atomic_write_json, utcnow_iso


class ProgressWriter:
    """按 heartbeat_sec 限流写 progress.json，并输出统一的进度日志。"""

    def __init__(self, path: str | Path | None, stage: str, total: int = 0, interval: float = 30.0):
        self.path = Path(path) if path else None
        self.stage = stage
        self.total = total
        self.interval = max(1.0, interval)
        self.done = 0
        self._last = 0.0
        self._started = time.monotonic()

    @property
    def last_write(self) -> float:
        """上次写盘时间（monotonic）；供并行调度器判断是否需要强制刷新。"""
        return self._last

    def set_total(self, total: int) -> None:
        self.total = total
        self.force()

    def tick(self, n: int = 1, note: str = "") -> None:
        self.done += n
        now = time.monotonic()
        if self.path is None:
            return
        if now - self._last >= self.interval:
            self._write(now)
            if note:
                print(f"[{self.stage}] {note}", flush=True)

    def force(self, note: str = "") -> None:
        if self.path is not None:
            self._write(time.monotonic())
        if note:
            print(f"[{self.stage}] {note}", flush=True)

    def _write(self, now: float) -> None:
        self._last = now
        pct = (self.done / self.total * 100.0) if self.total else 0.0
        elapsed = now - self._started
        eta = None
        if self.done and self.total:
            eta = max(0.0, elapsed / self.done * max(0, self.total - self.done))
        snap = ProgressSnapshot(
            stage=self.stage,
            done=self.done,
            total=self.total,
            pct=round(pct, 1),
            eta_sec=round(eta, 1) if eta is not None else None,
            updated_at=utcnow_iso(),
        )
        atomic_write_json(self.path, snap)
