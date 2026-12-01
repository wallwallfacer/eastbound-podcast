"""OpenAI 兼容 LLM 客户端：JSON 输出 + 重试 + 代码块剥离（SPEC §9）。"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from ..config import Settings

log = logging.getLogger(__name__)

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


class LLMError(RuntimeError):
    pass


def strip_json_fence(text: str) -> str:
    text = (text or "").strip()
    if text.startswith("```"):
        text = _FENCE_RE.sub("", text).strip()
    # 兜底：截取第一个 { 到最后一个 }
    if not text.startswith("{") and "{" in text:
        start = text.find("{")
        end = text.rfind("}")
        if end > start:
            text = text[start : end + 1]
    return text


class LLMClient:
    def __init__(self, cfg: Settings):
        self.cfg = cfg
        self.cfg_llm = cfg.llm
        self._client = None
        self.calls = 0

    @property
    def client(self):
        if self._client is None:
            from openai import OpenAI

            if not self.cfg_llm.api_key:
                raise LLMError("缺少 LLM_API_KEY / GRABGPT_API_KEY 环境变量")
            self._client = OpenAI(
                base_url=self.cfg_llm.base_url,
                api_key=self.cfg_llm.api_key,
                timeout=self.cfg_llm.timeout_sec,
                max_retries=0,
            )
        return self._client

    def chat_text(self, system: str, user: str, json_mode: bool = False) -> str:
        last_error: Exception | None = None
        for attempt in range(self.cfg_llm.max_retries):
            try:
                kwargs: dict[str, Any] = {
                    "model": self.cfg_llm.model,
                    "temperature": self.cfg_llm.temperature,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                }
                if json_mode:
                    kwargs["response_format"] = {"type": "json_object"}
                self.calls += 1
                resp = self.client.chat.completions.create(**kwargs)
                return resp.choices[0].message.content or ""
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                message = str(exc)
                if json_mode and "response_format" in message:
                    json_mode = False
                    log.warning("接口不支持 response_format，改纯文本 JSON 约束重试")
                    continue
                log.warning("LLM 调用失败（第 %d/%d 次）：%s", attempt + 1, self.cfg_llm.max_retries, message[:300])
        raise LLMError(f"LLM 调用失败：{last_error}")

    def chat_json(self, system: str, user: str) -> dict:
        raw = self.chat_text(system, user, json_mode=True)
        cleaned = strip_json_fence(raw)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise LLMError(f"LLM 返回非法 JSON：{exc}: {cleaned[:300]}") from exc
