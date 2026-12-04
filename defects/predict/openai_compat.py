#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""OpenAI Chat Completions 兼容：从图消息取出 bytes，并组装 chat.completion 响应。"""

from __future__ import annotations

import base64
import json
import re
import uuid
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

_DATA_URL_RE = re.compile(
    r"^data:(image/[a-zA-Z0-9.+-]+)?;base64,(.+)$", re.DOTALL | re.IGNORECASE
)


def _ext_from_mime(mime: str) -> str:
    m = (mime or "").lower().strip()
    if "png" in m:
        return ".png"
    if "bmp" in m:
        return ".bmp"
    if "webp" in m:
        return ".webp"
    if "gif" in m:
        return ".gif"
    return ".jpg"


def decode_image_url(url: str, *, timeout_s: float = 60.0) -> tuple[bytes, str]:
    """返回 (image_bytes, file_suffix)。支持 data URL 与 http(s)。"""
    text = str(url or "").strip()
    if not text:
        raise ValueError("缺少图片")
    m = _DATA_URL_RE.match(text)
    if m:
        mime = m.group(1) or "image/jpeg"
        raw_b64 = m.group(2).strip()
        try:
            data = base64.b64decode(raw_b64, validate=False)
        except Exception as exc:  # noqa: BLE001
            raise ValueError("图片 base64 无法解码") from exc
        if not data:
            raise ValueError("图片为空")
        return data, _ext_from_mime(mime)
    if text.startswith("http://") or text.startswith("https://"):
        req = Request(text, headers={"User-Agent": "scanly-defects/openai-compat"})
        try:
            with urlopen(req, timeout=timeout_s) as resp:  # noqa: S310
                data = resp.read()
                ctype = str(resp.headers.get("Content-Type") or "")
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            raise ValueError("下载图片失败") from exc
        if not data:
            raise ValueError("图片为空")
        return data, _ext_from_mime(ctype)
    raise ValueError("图片须为 data URL 或 http(s) 地址")


def extract_last_image_url(messages: Any) -> str:
    """从 OpenAI messages 中取最后一张 image_url.url。"""
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages 须为非空数组")
    last = ""
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if isinstance(content, str):
            continue
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            ptype = str(part.get("type") or "").strip()
            if ptype and ptype != "image_url":
                continue
            image = part.get("image_url")
            if isinstance(image, str) and image.strip():
                last = image.strip()
                continue
            if isinstance(image, dict):
                url = str(image.get("url") or "").strip()
                if url:
                    last = url
    if not last:
        raise ValueError("messages 中缺少图片")
    return last


def wrap_chat_completion(
    *,
    predict_payload: dict[str, Any],
    model: str = "scanly-defects",
) -> dict[str, Any]:
    content = json.dumps(predict_payload, ensure_ascii=False, separators=(",", ":"))
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "model": str(model or "scanly-defects").strip() or "scanly-defects",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        },
    }


def predict_error_body(msg: str, *, code: int = 500) -> dict[str, Any]:
    return {"code": int(code), "msg": str(msg)}
