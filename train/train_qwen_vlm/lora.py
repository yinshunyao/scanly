#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Qwen3-VL-4B classification with LoRA (Low-Rank Adaptation, 低秩适配).

Adapted from FgBgAug/qwen3_vl/lora.py for scanly defect crops.
Weights are read from a local snapshot path; training never downloads.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

QWEN3_VL_LORA = {"r": 16, "alpha": 32, "dropout": 0.05}
QWEN3_VL_4B_DIRNAME = "Qwen3-VL-4B-Instruct"
QWEN3_VL_PROMPT = "Identify the category of the subject in this image."
_LLM_LINEAR_LEAVES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
_VISUAL_LINEAR_LEAVES = _LLM_LINEAR_LEAVES + ("qkv", "proj", "linear_fc1", "linear_fc2")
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

# Set by train.py before load; absolute path to HF snapshot.
_MODEL_ROOT: Path | None = None


def set_model_root(path: str | Path) -> Path:
    global _MODEL_ROOT
    root = Path(path).expanduser().resolve()
    _MODEL_ROOT = root
    return root


def _under_visual(name: str) -> bool:
    return "visual" in name.split(".")


def _leaf(name: str) -> str:
    return name.rsplit(".", 1)[-1]


def select_lora_targets(model: nn.Module, *, freeze_vit: bool) -> list[str]:
    names: list[str] = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        leaf = _leaf(name)
        visual = _under_visual(name)
        if visual:
            if freeze_vit or leaf not in _VISUAL_LINEAR_LEAVES:
                continue
        elif leaf not in _LLM_LINEAR_LEAVES:
            continue
        names.append(name)
    if not names:
        raise RuntimeError("Qwen3-VL LoRA found no target linear layers")
    n_visual = sum(1 for name in names if _under_visual(name))
    if freeze_vit and n_visual:
        raise RuntimeError("freeze_vit=True but visual layers were selected for LoRA")
    if not freeze_vit and n_visual == 0:
        raise RuntimeError(
            "freeze_vit=False but no visual linear layer matched "
            f"{_VISUAL_LINEAR_LEAVES}"
        )
    if len(names) == n_visual:
        raise RuntimeError("Qwen3-VL LoRA found no language-model target")
    return names


def qwen3_vl_4b_dir() -> Path:
    if _MODEL_ROOT is not None:
        root = Path(_MODEL_ROOT)
    else:
        root = Path(__file__).resolve().parents[1] / "models" / QWEN3_VL_4B_DIRNAME
    weights = list(root.glob("*.safetensors")) + list(root.glob("pytorch_model*.bin"))
    if not (root / "config.json").is_file() or not weights:
        raise FileNotFoundError(
            f"missing Qwen3-VL-4B-Instruct snapshot under {root}. "
            "Copy the full Hugging Face repo (config, tokenizer, weights). "
            "Training does not download it."
        )
    return root


def _require_qwen_stack():
    try:
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    except ImportError as exc:
        raise ImportError(
            "Qwen3-VL-4B LoRA needs transformers==5.20.2 and peft==0.21.2. "
            "Install those two only; do not reinstall torch."
        ) from exc
    return AutoProcessor, Qwen3VLForConditionalGeneration, LoraConfig, TaskType, get_peft_model


def load_qwen_processor():
    AutoProcessor, _, _, _, _ = _require_qwen_stack()
    return AutoProcessor.from_pretrained(qwen3_vl_4b_dir(), local_files_only=True)


def _hidden_size(config) -> int:
    text = getattr(config, "text_config", None)
    size = getattr(text, "hidden_size", None) if text is not None else None
    if size is None:
        size = getattr(config, "hidden_size", None)
    if size is None:
        raise RuntimeError("Qwen3-VL config has no hidden_size")
    return int(size)


def _lora_hparams(lora: dict | None) -> tuple[int, int, float]:
    src = dict(QWEN3_VL_LORA)
    if lora:
        src.update(lora)
    return int(src["r"]), int(src["alpha"]), float(src["dropout"])


class Qwen3VLCls(nn.Module):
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
            raise RuntimeError(
                "Qwen3-VL processor batch is missing input_ids or attention_mask"
            )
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
        if not isinstance(inputs, dict):
            raise TypeError("Qwen3VLCls expects a processor batch dict, not an image tensor")
        hidden = self._last_hidden(inputs)
        mask = inputs["attention_mask"]
        index = mask.long().sum(dim=1) - 1
        pooled = hidden[torch.arange(hidden.shape[0], device=hidden.device), index]
        return self.head(pooled.float())


def _assert_freeze(backbone: nn.Module, *, freeze_vit: bool) -> tuple[int, int]:
    n_lora_llm = 0
    n_lora_visual = 0
    for name, param in backbone.named_parameters():
        if not param.requires_grad:
            continue
        if _under_visual(name):
            if freeze_vit:
                raise RuntimeError(f"freeze_vit=True but trainable visual param {name}")
            n_lora_visual += param.numel()
        else:
            n_lora_llm += param.numel()
    if n_lora_llm == 0:
        raise RuntimeError("Qwen3-VL LoRA has no trainable language-model parameters")
    if not freeze_vit and n_lora_visual == 0:
        raise RuntimeError("freeze_vit=False but no trainable visual LoRA parameters")
    return n_lora_llm, n_lora_visual


def load_qwen3_vl_cls(
    n_class: int,
    *,
    freeze_vit: bool,
    target_modules: list[str] | None = None,
    lora: dict | None = None,
) -> Qwen3VLCls:
    _, model_cls, lora_config_cls, task_type, get_peft_model = _require_qwen_stack()
    root = qwen3_vl_4b_dir()
    device = _pick_device()
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    base = model_cls.from_pretrained(root, dtype=dtype, local_files_only=True)
    if getattr(base.config, "use_cache", None) is not None:
        base.config.use_cache = False
    targets = list(target_modules) if target_modules is not None else select_lora_targets(
        base, freeze_vit=bool(freeze_vit)
    )
    rank, alpha, dropout = _lora_hparams(lora)
    peft_config = lora_config_cls(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=targets,
        bias="none",
        task_type=task_type.CAUSAL_LM,
    )
    backbone = get_peft_model(base, peft_config)
    if hasattr(backbone, "enable_input_require_grads"):
        backbone.enable_input_require_grads()
    if hasattr(backbone, "gradient_checkpointing_enable"):
        try:
            backbone.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        except TypeError:
            backbone.gradient_checkpointing_enable()
    n_lora_llm, n_lora_visual = _assert_freeze(backbone, freeze_vit=bool(freeze_vit))
    head = nn.Linear(_hidden_size(base.config), int(n_class))
    model = Qwen3VLCls(
        backbone,
        head,
        freeze_vit=bool(freeze_vit),
        target_modules=targets,
    )
    model.to(device)
    model.head.to(device=device, dtype=torch.float32)
    print(
        f"loaded Qwen3-VL-4B from {root} | freeze_vit={bool(freeze_vit)} "
        f"lora_r={rank} alpha={alpha} dropout={dropout} "
        f"targets_llm={sum(not _under_visual(n) for n in targets)} "
        f"targets_visual={sum(_under_visual(n) for n in targets)} "
        f"trainable_llm={n_lora_llm} trainable_visual={n_lora_visual} "
        f"dtype={dtype}"
    )
    return model


def restore_qwen3_vl_checkpoint(model: Qwen3VLCls, path: Path) -> None:
    from peft import set_peft_model_state_dict

    try:
        state = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        state = torch.load(path, map_location="cpu")
    if not isinstance(state, dict) or state.get("format") != "qwen3_vl_4b_lora_cls":
        raise RuntimeError(f"unexpected Qwen3-VL checkpoint format in {path}")
    set_peft_model_state_dict(model.backbone, state["lora"])
    model.head.load_state_dict(state["head"])


def load_qwen3_vl_checkpoint(path: Path, *, n_class: int) -> Qwen3VLCls:
    from peft import set_peft_model_state_dict

    try:
        state = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        state = torch.load(path, map_location="cpu")
    if not isinstance(state, dict) or state.get("format") != "qwen3_vl_4b_lora_cls":
        raise RuntimeError(f"unexpected Qwen3-VL checkpoint format in {path}")
    head_weight = state["head"]["weight"]
    if int(head_weight.shape[0]) != int(n_class):
        raise RuntimeError(
            f"checkpoint head classes {tuple(head_weight.shape)} != n_class={n_class}"
        )
    model = load_qwen3_vl_cls(
        n_class,
        freeze_vit=bool(state["freeze_vit"]),
        target_modules=list(state["target_modules"]),
        lora={
            "r": int(state["lora_r"]),
            "alpha": int(state["lora_alpha"]),
            "dropout": float(state["lora_dropout"]),
        },
    )
    set_peft_model_state_dict(model.backbone, state["lora"])
    model.head.load_state_dict(state["head"])
    model.prompt = str(state.get("prompt") or QWEN3_VL_PROMPT)
    return model


def save_qwen3_vl_checkpoint(model: Qwen3VLCls, path: Path) -> None:
    from peft import get_peft_model_state_dict

    rank, alpha, dropout = _lora_hparams(None)
    cfg = model.backbone.peft_config
    adapter = cfg["default"] if isinstance(cfg, dict) else cfg
    payload = {
        "format": "qwen3_vl_4b_lora_cls",
        "freeze_vit": bool(model.freeze_vit),
        "lora": get_peft_model_state_dict(model.backbone),
        "head": {key: value.detach().cpu() for key, value in model.head.state_dict().items()},
        "target_modules": list(model.target_modules),
        "lora_r": int(getattr(adapter, "r", rank)),
        "lora_alpha": int(getattr(adapter, "lora_alpha", alpha)),
        "lora_dropout": float(getattr(adapter, "lora_dropout", dropout)),
        "prompt": QWEN3_VL_PROMPT,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def make_collate(processor, prompt: str = QWEN3_VL_PROMPT):
    def collate(batch: list[tuple[Image.Image, int]]):
        images = [item[0] for item in batch]
        labels = torch.tensor([int(item[1]) for item in batch], dtype=torch.long)
        texts: list[str] = []
        for image in images:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            text = processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            if isinstance(text, list):
                text = text[0]
            texts.append(str(text))
        inputs = processor(text=texts, images=images, return_tensors="pt", padding=True)
        if hasattr(inputs, "to_dict"):
            payload = inputs.to_dict()
        else:
            payload = dict(inputs)
        return payload, labels

    return collate


def _pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _batch_to_device(inputs: dict, device: torch.device, dtype: torch.dtype) -> dict:
    moved = {}
    for key, value in inputs.items():
        if torch.is_tensor(value):
            if value.is_floating_point():
                moved[key] = value.to(device=device, dtype=dtype)
            else:
                moved[key] = value.to(device=device)
        else:
            moved[key] = value
    return moved


def _backbone_dtype(model: Qwen3VLCls) -> torch.dtype:
    for param in model.backbone.parameters():
        if param.is_floating_point():
            return param.dtype
    return torch.float32


def qwen_accuracy(model: Qwen3VLCls, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    dtype = _backbone_dtype(model)
    amp = device.type == "cuda" and dtype == torch.bfloat16
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, y in loader:
            inputs = _batch_to_device(inputs, device, dtype)
            y = y.to(device)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=amp):
                logits = model(inputs)
            pred = logits.float().argmax(dim=1)
            correct += int((pred == y).sum().item())
            total += int(y.numel())
    return correct / max(total, 1)


def fit_qwen3_vl(
    *,
    model: Qwen3VLCls,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    epochs: int,
    patience: int,
    lr: float,
    weight_decay: float,
    cos_lr: bool,
    lrf: float,
    run_dir: Path,
    mode: str,
) -> tuple[float, float, list[dict]]:
    """Early-stop on val top-1. Test scored once on best.pt."""
    device = _pick_device()
    model.to(device)
    model.head.to(device=device, dtype=torch.float32)
    dtype = _backbone_dtype(model)
    amp = device.type == "cuda" and dtype == torch.bfloat16
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        leaf = _leaf(name)
        if param.ndim <= 1 or leaf == "bias" or "norm" in name:
            no_decay.append(param)
        else:
            decay.append(param)
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": float(weight_decay)})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    if not groups:
        raise RuntimeError("Qwen3-VL LoRA found no trainable parameters")
    opt = torch.optim.AdamW(groups, lr=float(lr))
    sched = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            opt,
            T_max=max(int(epochs), 1),
            eta_min=float(lr) * float(lrf),
        )
        if cos_lr
        else None
    )
    loss_fn = nn.CrossEntropyLoss()
    history: list[dict] = []
    best_val = -1.0
    bad_epochs = 0
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, int(epochs) + 1):
        model.train()
        running = 0.0
        n = 0
        for inputs, y in tqdm(train_loader, desc=f"{mode} ep{epoch}", leave=False):
            inputs = _batch_to_device(inputs, device, dtype)
            y = y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=amp):
                logits = model(inputs)
            loss = loss_fn(logits.float(), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            running += float(loss.item()) * int(y.numel())
            n += int(y.numel())
        used_lr = float(opt.param_groups[0]["lr"])
        if sched is not None:
            sched.step()
        val_acc = qwen_accuracy(model, val_loader, device)
        row = {
            "epoch": epoch,
            "loss": running / max(n, 1),
            "val_top1": val_acc,
            "lr": used_lr,
        }
        history.append(row)
        print(
            f"mode={mode} epoch={epoch} loss={row['loss']:.4f} "
            f"val_top1={val_acc:.4f} "
            f"lr={row['lr']:.6g} freeze_vit={model.freeze_vit}"
        )
        if val_acc >= best_val:
            best_val = val_acc
            bad_epochs = 0
            save_qwen3_vl_checkpoint(model, run_dir / "best.pt")
        else:
            bad_epochs += 1
            if patience > 0 and bad_epochs >= int(patience):
                print(f"early stop at epoch={epoch} (patience={patience}, best_val={best_val:.4f})")
                break
    restore_qwen3_vl_checkpoint(model, run_dir / "best.pt")
    test_acc = qwen_accuracy(model, test_loader, device)
    print(
        f"mode={mode} best_val_top1={best_val:.4f} test_top1={test_acc:.4f} "
        "(test once on best.pt)"
    )
    return best_val, test_acc, history


def lora_public(model: Qwen3VLCls) -> dict:
    rank, alpha, dropout = _lora_hparams(None)
    cfg = model.backbone.peft_config
    adapter = cfg["default"] if isinstance(cfg, dict) else cfg
    n_visual = sum(1 for name in model.target_modules if _under_visual(name))
    return {
        "r": int(getattr(adapter, "r", rank)),
        "alpha": int(getattr(adapter, "lora_alpha", alpha)),
        "dropout": float(getattr(adapter, "lora_dropout", dropout)),
        "freeze_vit": bool(model.freeze_vit),
        "n_targets_llm": len(model.target_modules) - n_visual,
        "n_targets_visual": n_visual,
        "prompt": QWEN3_VL_PROMPT,
    }
