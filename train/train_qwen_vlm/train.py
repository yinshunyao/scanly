#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Train Qwen3-VL-4B LoRA classifier on scanly-class ImageFolder.

Four classes: GlueSeam / Tackless / GlueGap / other.
Flat layout: ``DATA_ROOT/<class>/*.{jpg,png,...}``. Split by seed into
train/val/test. Parameters live in ``train_config.json`` and the ``__main__``
block (JSON path only). Weights are local; nothing is downloaded.

    python train_qwen_vlm/train.py
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

_DIR = Path(__file__).resolve().parent
if str(_DIR) not in sys.path:
    sys.path.insert(0, str(_DIR))

from lora import (  # noqa: E402
    fit_qwen3_vl,
    load_qwen3_vl_cls,
    load_qwen_processor,
    lora_public,
    make_collate,
    set_model_root,
)

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Stable product order (not alphabetical: other last).
DEFAULT_CLASS_NAMES = ["GlueSeam", "Tackless", "GlueGap", "other"]


def load_config(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


class SquareSamples(Dataset):
    def __init__(self, samples: list[tuple[Path, int]], img_size: int, train: bool) -> None:
        self.img_size = int(img_size)
        self.train = bool(train)
        self.samples = [(Path(path), int(label)) for path, label in samples]
        if not self.samples:
            raise RuntimeError("empty image list")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        img = img.resize((self.img_size, self.img_size), Image.Resampling.BILINEAR)
        if self.train and random.random() < 0.5:
            img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        return img, int(label)


def collect_by_class(data_root: Path, class_names: list[str]) -> dict[str, list[Path]]:
    data_root = Path(data_root)
    out: dict[str, list[Path]] = {}
    missing = []
    for name in class_names:
        folder = data_root / name
        if not folder.is_dir():
            missing.append(name)
            continue
        paths = sorted(
            p
            for p in folder.iterdir()
            if p.is_file()
            and p.suffix.lower() in _IMAGE_EXTS
            and not p.name.startswith("._")
        )
        if not paths:
            missing.append(name)
            continue
        out[name] = paths
    if missing:
        raise FileNotFoundError(
            f"missing or empty class folders under {data_root}: {missing}"
        )
    return out


def split_per_class(
    by_class: dict[str, list[Path]],
    class_to_idx: dict[str, int],
    *,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]], list[tuple[Path, int]]]:
    """Stratified split inside each class folder."""
    rng = random.Random(int(seed))
    train_s: list[tuple[Path, int]] = []
    val_s: list[tuple[Path, int]] = []
    test_s: list[tuple[Path, int]] = []
    for name, paths in by_class.items():
        label = int(class_to_idx[name])
        ids = list(paths)
        rng.shuffle(ids)
        n = len(ids)
        n_test = int(round(n * float(test_ratio)))
        n_val = int(round(n * float(val_ratio)))
        if n >= 3:
            n_test = max(1, min(n_test, n - 2))
            n_val = max(1, min(n_val, n - n_test - 1))
        else:
            n_test = min(n_test, max(0, n - 1))
            n_val = min(n_val, max(0, n - n_test - 1))
        test_part = ids[:n_test]
        val_part = ids[n_test : n_test + n_val]
        train_part = ids[n_test + n_val :]
        train_s.extend((p, label) for p in train_part)
        val_s.extend((p, label) for p in val_part)
        test_s.extend((p, label) for p in test_part)
    if not train_s or not val_s or not test_s:
        raise RuntimeError(
            f"bad split: train={len(train_s)} val={len(val_s)} test={len(test_s)}"
        )
    return train_s, val_s, test_s


def _worker_init(worker_id: int) -> None:
    del worker_id
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def _count_labels(samples: list[tuple[Path, int]], n_class: int) -> list[int]:
    counts = [0] * n_class
    for _, y in samples:
        counts[int(y)] += 1
    return counts


def train_once(cfg: dict) -> dict:
    data_root = Path(cfg["data_root"])
    model_root = Path(cfg["model_root"])
    output_dir = Path(cfg["output_dir"])
    class_names = list(cfg.get("class_names") or DEFAULT_CLASS_NAMES)
    seed = int(cfg.get("seed", 42))
    val_ratio = float(cfg.get("val_ratio", 0.1))
    test_ratio = float(cfg.get("test_ratio", 0.1))
    freeze_vit = bool(cfg.get("freeze_vit", False))
    epochs = int(cfg.get("epochs", 30))
    patience = int(cfg.get("patience", 8))
    batch = int(cfg.get("batch", 8))
    lr = float(cfg.get("lr", 1e-4))
    lrf = float(cfg.get("lrf", 0.01))
    weight_decay = float(cfg.get("weight_decay", 0.01))
    img_size = int(cfg.get("img_size", 224))
    num_workers = int(cfg.get("num_workers", 8))
    skip_existing = bool(cfg.get("skip_existing", False))
    run_name = str(cfg.get("run_name") or f"scanly_cls_s{seed}")

    set_model_root(model_root)
    run_dir = output_dir / run_name
    metrics_path = run_dir / "metrics.json"
    if skip_existing and metrics_path.is_file():
        print(f"skip existing → {metrics_path}")
        return json.loads(metrics_path.read_text(encoding="utf-8"))

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    class_to_idx = {name: i for i, name in enumerate(class_names)}
    by_class = collect_by_class(data_root, class_names)
    train_samples, val_samples, test_samples = split_per_class(
        by_class,
        class_to_idx,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )
    # Persist split lists for audit
    run_dir.mkdir(parents=True, exist_ok=True)
    split_dump = {
        "seed": seed,
        "val_ratio": val_ratio,
        "test_ratio": test_ratio,
        "class_names": class_names,
        "train": [f"{class_names[y]}/{p.name}" for p, y in train_samples],
        "val": [f"{class_names[y]}/{p.name}" for p, y in val_samples],
        "test": [f"{class_names[y]}/{p.name}" for p, y in test_samples],
    }
    (run_dir / "split.json").write_text(
        json.dumps(split_dump, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    train_ds = SquareSamples(train_samples, img_size, train=True)
    val_ds = SquareSamples(val_samples, img_size, train=False)
    test_ds = SquareSamples(test_samples, img_size, train=False)
    processor = load_qwen_processor()
    collate = make_collate(processor)
    loader_kw = dict(
        batch_size=batch,
        num_workers=num_workers,
        worker_init_fn=_worker_init,
        pin_memory=False,
        collate_fn=collate,
    )
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kw)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kw)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_kw)

    print(
        f"scanly qwen3_vl data={data_root} classes={class_names} "
        f"train/val/test={len(train_ds)}/{len(val_ds)}/{len(test_ds)} "
        f"per_class_train={_count_labels(train_samples, len(class_names))} "
        f"freeze_vit={freeze_vit} img={img_size} batch={batch}"
    )
    model = load_qwen3_vl_cls(len(class_names), freeze_vit=freeze_vit)
    best_val, best_test, history = fit_qwen3_vl(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        epochs=epochs,
        patience=patience,
        lr=lr,
        weight_decay=weight_decay,
        cos_lr=True,
        lrf=lrf,
        run_dir=run_dir,
        mode="scanly_cls",
    )
    result = {
        "task": "scanly_class_qwen3_vl_4b",
        "data_root": str(data_root),
        "model_root": str(model_root),
        "run_dir": str(run_dir),
        "class_names": class_names,
        "class_to_idx": class_to_idx,
        "seed": seed,
        "val_ratio": val_ratio,
        "test_ratio": test_ratio,
        "best_val_top1": best_val,
        "test_top1_at_best_val": best_test,
        "n_train": len(train_ds),
        "n_val": len(val_ds),
        "n_test": len(test_ds),
        "n_per_class_train": dict(
            zip(class_names, _count_labels(train_samples, len(class_names)))
        ),
        "n_per_class_val": dict(
            zip(class_names, _count_labels(val_samples, len(class_names)))
        ),
        "n_per_class_test": dict(
            zip(class_names, _count_labels(test_samples, len(class_names)))
        ),
        "n_class": len(class_names),
        "backbone": "qwen3_vl_4b",
        "train_aug": "hflip; val/test clean square resize",
        "optimizer": "AdamW",
        "lr0": lr,
        "lrf": lrf,
        "weight_decay": weight_decay,
        "cos_lr": True,
        "patience": patience,
        "epochs": epochs,
        "batch": batch,
        "img_size": img_size,
        "freeze_vit": freeze_vit,
        "lora": lora_public(model),
        "history": history,
    }
    metrics_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {metrics_path}")
    return result


def main(config_path: str) -> dict:
    cfg = load_config(Path(config_path))
    return train_once(cfg)


if __name__ == "__main__":
    # 改同目录 train_config.json，或换下面路径
    CONFIG_PATH = str(_DIR / "train_config.json")
    out = main(CONFIG_PATH)
    print(
        json.dumps(
            {k: v for k, v in out.items() if k != "history"},
            indent=2,
            ensure_ascii=False,
        )
    )
