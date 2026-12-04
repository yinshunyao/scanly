#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Qwen3-VL-4B LoRA 分类（scanly 缺陷裁剪）。与 train_qwen_vlm 的 best.pt 格式一致。"""

from __future__ import annotations

import json
import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

logger = logging.getLogger(__name__)

QWEN3_VL_FORMAT = "qwen3_vl_4b_lora_cls"
QWEN3_VL_PROMPT = "Identify the category of the subject in this image."
_DEFAULT_BASE = Path("/root/autodl-tmp/models/Qwen3-VL-4B-Instruct")
_FORWARD_KEYS = {
    "input_ids",
    "attention_mask",
    "position_ids",
    "pixel_values",
    "image_grid_thw",
    "pixel_values_videos",
    "video_grid_thw",
    "mm_token_type_ids",
}


def _normalize_path(path: str | Path) -> str:
    p = Path(path).expanduser()
    if not p.is_file() and not p.is_dir():
        return str(p)
    try:
        return str(p.resolve())
    except OSError:
        return str(p)


@lru_cache(maxsize=64)
def _is_qwen_vlm_cls_checkpoint_cached(path: str) -> bool:
    p = Path(path)
    if not p.is_file():
        return False
    try:
        try:
            obj = torch.load(str(p), map_location="cpu", weights_only=False)
        except TypeError:
            obj = torch.load(str(p), map_location="cpu")
    except Exception as exc:
        logger.debug("非 Qwen-VLM checkpoint 或无法读取 %s: %s", p, exc)
        return False
    return (
        isinstance(obj, dict)
        and obj.get("format") == QWEN3_VL_FORMAT
        and "lora" in obj
        and "head" in obj
    )


def is_qwen_vlm_cls_checkpoint(path: str | Path) -> bool:
    return _is_qwen_vlm_cls_checkpoint_cached(_normalize_path(path))


def load_qwen_vlm_cls_checkpoint(path: str | Path) -> dict[str, Any]:
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Qwen-VLM 分类 checkpoint 不存在: {p}")
    try:
        try:
            obj = torch.load(str(p), map_location="cpu", weights_only=False)
        except TypeError:
            obj = torch.load(str(p), map_location="cpu")
    except Exception as exc:
        raise ValueError(f"无法读取 Qwen-VLM checkpoint: {p} ({exc})") from exc
    if not isinstance(obj, dict) or obj.get("format") != QWEN3_VL_FORMAT:
        raise ValueError(f"非 Qwen-VLM 分类 checkpoint（format 不符）: {p}")
    if "lora" not in obj or "head" not in obj:
        raise ValueError(f"Qwen-VLM checkpoint 缺少 lora/head: {p}")
    return obj


def resolve_vlm_base_dir(vlm_base: str | Path | None = None) -> Path:
    candidates: list[Path] = []
    if vlm_base:
        candidates.append(Path(vlm_base).expanduser())
    env = (os.environ.get("QWEN3_VL_MODEL_DIR") or "").strip()
    if env:
        candidates.append(Path(env).expanduser())
    candidates.append(_DEFAULT_BASE)
    tried: list[str] = []
    for root in candidates:
        tried.append(str(root))
        if not root.is_dir():
            continue
        weights = list(root.glob("*.safetensors")) + list(root.glob("pytorch_model*.bin"))
        if (root / "config.json").is_file() and weights:
            return root.resolve()
    raise FileNotFoundError(
        "缺少 Qwen3-VL-4B-Instruct 底座。Tried: "
        + "; ".join(tried)
        + "。请配置 cls_vlm_base / QWEN3_VL_MODEL_DIR。"
    )


def _hidden_size(config) -> int:
    text = getattr(config, "text_config", None)
    size = getattr(text, "hidden_size", None) if text is not None else None
    if size is None:
        size = getattr(config, "hidden_size", None)
    if size is None:
        raise RuntimeError("Qwen3-VL config has no hidden_size")
    return int(size)


def _resolve_class_to_idx(
    model_path: Path,
    ckpt: dict[str, Any],
    class_map: str | Path | dict[str, int] | list[str] | None,
) -> dict[str, int]:
    if isinstance(class_map, dict) and class_map:
        return {str(k): int(v) for k, v in class_map.items()}
    if isinstance(class_map, (list, tuple)) and class_map:
        return {str(name): i for i, name in enumerate(class_map)}
    if class_map:
        p = Path(class_map).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"class_map 不存在: {p}")
        raw = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(raw, list) and raw:
            return {str(name): i for i, name in enumerate(raw)}
        if not isinstance(raw, dict) or not raw:
            raise ValueError(f"class_map 须为非空 JSON 对象或类名数组: {p}")
        return {str(k): int(v) for k, v in raw.items()}
    embedded = ckpt.get("class_to_idx")
    if isinstance(embedded, dict) and embedded:
        return {str(k): int(v) for k, v in embedded.items()}
    sidecar = model_path.with_name("class_to_idx.json")
    if sidecar.is_file():
        raw = json.loads(sidecar.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and raw:
            return {str(k): int(v) for k, v in raw.items()}
        if isinstance(raw, list) and raw:
            return {str(name): i for i, name in enumerate(raw)}
    raise FileNotFoundError(
        f"Qwen-VLM 缺少类别表：请配置 cls_class_names，或 checkpoint/同目录 class_to_idx: {model_path}"
    )


class _Qwen3VLCls(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        head: nn.Linear,
        *,
        freeze_vit: bool,
        target_modules: list[str],
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.freeze_vit = bool(freeze_vit)
        self.target_modules = list(target_modules)

    def _model_kwargs(self, inputs: dict) -> dict:
        keep: dict = {}
        for key, value in inputs.items():
            if key in _FORWARD_KEYS or key.endswith("_grid_thw") or key.startswith("pixel_"):
                keep[key] = value
        if "input_ids" not in keep or "attention_mask" not in keep:
            raise RuntimeError("Qwen3-VL processor batch missing input_ids/attention_mask")
        return keep

    def _last_hidden(self, inputs: dict) -> torch.Tensor:
        kwargs = self._model_kwargs(inputs)
        base = self.backbone.get_base_model()
        inner = getattr(base, "model", None)
        if inner is not None:
            out = inner(**kwargs, return_dict=True)
            hidden = getattr(out, "last_hidden_state", None)
            if hidden is None and isinstance(out, tuple):
                hidden = out[0]
            if hidden is not None:
                return hidden
        out = self.backbone(**kwargs, output_hidden_states=True, return_dict=True)
        states = getattr(out, "hidden_states", None)
        if not states:
            raise RuntimeError("Qwen3-VL forward did not return hidden states")
        return states[-1]

    def forward(self, inputs: dict) -> torch.Tensor:
        hidden = self._last_hidden(inputs)
        mask = inputs["attention_mask"]
        index = mask.long().sum(dim=1) - 1
        pooled = hidden[torch.arange(hidden.shape[0], device=hidden.device), index]
        return self.head(pooled.float())


class ModelClsQwenVlm:
    """Qwen3-VL-4B + LoRA + 线性头。"""

    def __init__(
        self,
        model_path: str | Path,
        device: str | None = None,
        *,
        vlm_base: str | Path | None = None,
        image_size: int | None = None,
        class_map: str | Path | dict[str, int] | list[str] | None = None,
        batch_size: int | None = None,
    ):
        try:
            from peft import LoraConfig, TaskType, get_peft_model, set_peft_model_state_dict
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        except ImportError as exc:
            raise ImportError(
                "Qwen-VLM 分类需要 transformers 与 peft（建议 transformers==5.20.2、peft==0.21.2）"
            ) from exc

        self.model_path = str(Path(model_path).expanduser())
        ckpt = load_qwen_vlm_cls_checkpoint(self.model_path)
        model_file = Path(self.model_path).resolve()
        self.class_to_idx = _resolve_class_to_idx(model_file, ckpt, class_map)
        self.names = {idx: name for name, idx in self.class_to_idx.items()}
        n_class = len(self.class_to_idx)
        head_w = ckpt["head"]["weight"]
        if int(head_w.shape[0]) != n_class:
            raise RuntimeError(
                f"class_to_idx 类数 {n_class} 与 head 输出 {tuple(head_w.shape)} 不一致: "
                f"{self.model_path}"
            )

        self.image_size = int(image_size or ckpt.get("image_size") or 224)
        self.prompt = str(ckpt.get("prompt") or QWEN3_VL_PROMPT)
        self.batch_size = max(1, int(batch_size or 4))
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = str(device)

        base_dir = resolve_vlm_base_dir(vlm_base)
        dtype = (
            torch.bfloat16
            if str(self.device).startswith("cuda") and torch.cuda.is_bf16_supported()
            else torch.float32
        )
        base = Qwen3VLForConditionalGeneration.from_pretrained(
            base_dir, dtype=dtype, local_files_only=True
        )
        if getattr(base.config, "use_cache", None) is not None:
            base.config.use_cache = False
        targets = list(ckpt.get("target_modules") or [])
        if not targets:
            raise ValueError(f"checkpoint 缺少 target_modules: {self.model_path}")
        peft_config = LoraConfig(
            r=int(ckpt["lora_r"]),
            lora_alpha=int(ckpt["lora_alpha"]),
            lora_dropout=float(ckpt["lora_dropout"]),
            target_modules=targets,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        backbone = get_peft_model(base, peft_config)
        set_peft_model_state_dict(backbone, ckpt["lora"])
        head = nn.Linear(_hidden_size(base.config), n_class)
        head.load_state_dict(ckpt["head"])
        self.model = _Qwen3VLCls(
            backbone,
            head,
            freeze_vit=bool(ckpt.get("freeze_vit", False)),
            target_modules=targets,
        )
        self.model.to(self.device)
        self.model.head.to(device=self.device, dtype=torch.float32)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)

        self.processor = AutoProcessor.from_pretrained(base_dir, local_files_only=True)
        self._dtype = dtype
        logger.info(
            "已加载 Qwen-VLM 分类: %s base=%s classes=%d imgsz=%d device=%s",
            self.model_path,
            base_dir,
            n_class,
            self.image_size,
            self.device,
        )

    def _bgr_to_pil(self, image_bgr: np.ndarray) -> Image.Image:
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("空图像")
        if image_bgr.ndim == 2:
            image_bgr = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        sz = int(self.image_size)
        return pil.resize((sz, sz), Image.Resampling.BILINEAR)

    def _build_batch(self, pils: list[Image.Image]) -> dict:
        texts: list[str] = []
        for image in pils:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": self.prompt},
                    ],
                }
            ]
            text = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            if isinstance(text, list):
                text = text[0]
            texts.append(str(text))
        inputs = self.processor(
            text=texts, images=pils, return_tensors="pt", padding=True
        )
        if hasattr(inputs, "to_dict"):
            return inputs.to_dict()
        return dict(inputs)

    def _batch_to_device(self, inputs: dict) -> dict:
        moved = {}
        for key, value in inputs.items():
            if torch.is_tensor(value):
                if value.is_floating_point():
                    moved[key] = value.to(device=self.device, dtype=self._dtype)
                else:
                    moved[key] = value.to(device=self.device)
            else:
                moved[key] = value
        return moved

    def _probs_to_result(self, probs: torch.Tensor) -> dict[str, Any]:
        conf, cid = torch.max(probs, dim=0)
        class_id = int(cid.item())
        return {
            "class_id": class_id,
            "class_name": self.names.get(class_id, str(class_id)),
            "conf": float(conf.item()),
        }

    def _forward_probs(self, pils: list[Image.Image]) -> torch.Tensor:
        inputs = self._batch_to_device(self._build_batch(pils))
        amp = str(self.device).startswith("cuda") and self._dtype == torch.bfloat16
        with torch.no_grad():
            with torch.autocast(
                device_type="cuda" if amp else "cpu",
                dtype=self._dtype,
                enabled=amp,
            ):
                logits = self.model(inputs)
        return F.softmax(logits.float(), dim=1).detach().cpu()

    def predict(self, image: np.ndarray) -> dict[str, Any] | None:
        try:
            probs = self._forward_probs([self._bgr_to_pil(image)])[0]
            return self._probs_to_result(probs)
        except Exception as exc:
            logger.error("Qwen-VLM 分类异常 %s: %s", self.model_path, exc, exc_info=True)
            return None

    def predict_batch(
        self,
        images: list[np.ndarray],
        *,
        max_batch: int | None = None,
    ) -> list[dict[str, Any] | None]:
        if not images:
            return []
        chunk_limit = int(max_batch) if max_batch and int(max_batch) > 0 else self.batch_size
        chunk_limit = max(1, chunk_limit)
        out: list[dict[str, Any] | None] = []
        try:
            for start in range(0, len(images), chunk_limit):
                chunk = images[start : start + chunk_limit]
                pils = [self._bgr_to_pil(image) for image in chunk]
                probs = self._forward_probs(pils)
                for i in range(probs.shape[0]):
                    out.append(self._probs_to_result(probs[i]))
            return out[: len(images)]
        except Exception as exc:
            logger.error(
                "Qwen-VLM 批分类异常 %s: %s", self.model_path, exc, exc_info=True
            )
            return [None] * len(images)
