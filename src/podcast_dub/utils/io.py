"""原子写入、slug 与 episode_id 生成（SPEC §2.2 铁律 2、§4.5）。"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any


def atomic_write_text(path: str | Path, text: str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path


def atomic_write_json(path: str | Path, data: Any) -> Path:
    if hasattr(data, "model_dump"):
        data = data.model_dump(mode="json")
    return atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=2))


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def slug(text: str, maxlen: int = 40) -> str:
    base = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return (base[:maxlen].strip("-")) or "episode"


def make_episode_id(title_en: str, source_uri: str, upload_date: str | None = None) -> str:
    """`YYYYMMDD_slug(title)[:40]_sha1(source_uri)[:6]`，同源重跑稳定（SPEC §4.5）。"""
    if upload_date:
        day = upload_date.replace("-", "")[:8]
    else:
        day = date.today().strftime("%Y%m%d")
    digest = hashlib.sha1(source_uri.encode("utf-8")).hexdigest()[:6]
    return f"{day}_{slug(title_en, 40)}_{digest}"


SECTION_SUFFIX = "#section="


def split_section_suffix(uri: str) -> tuple[str, str | None]:
    """把 `#section=a-b` 后缀与实际 URI 拆开（同一 URL 的不同片段是不同单集）。"""
    if SECTION_SUFFIX in uri:
        base, _, section = uri.partition(SECTION_SUFFIX)
        return base, section or None
    return uri, None


def attach_section_suffix(uri: str, section: str | None) -> str:
    return f"{uri}{SECTION_SUFFIX}{section}" if section else uri


def parse_section(section: str | None) -> tuple[float, float] | None:
    """`"14-74"` / `"00:00:14-00:01:14"` -> (start, end)。

    也接受 `"MM:SS-MM:SS"` / `"HH:MM:SS-HH:MM:SS"` 形式的冒号时间。
    """
    if not section:
        return None
    parts = section.split("-")
    if len(parts) != 2:
        raise ValueError(f"非法 --section: {section}（应为 start-end）")
    start, end = (_parse_time(p) for p in parts)
    if end <= start:
        raise ValueError(f"--section 结束时间必须大于开始时间: {section}")
    return start, end


def _parse_time(value: str) -> float:
    value = value.strip()
    if ":" not in value:
        return float(value)
    total = 0.0
    for chunk in value.split(":"):
        total = total * 60 + float(chunk)
    return total


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def human_ts(sec: float) -> str:
    sec = max(0, int(round(sec)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"
