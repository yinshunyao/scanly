#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v3.3.20：仅评 cam-all-1105 test-1111（重标外卷）。不评旧 test。六类与训练一致。"""
from __future__ import annotations

import logging
import os
import shutil
import sys
from pathlib import Path

TRAIN_DIR = Path(__file__).resolve().parent
if str(TRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TRAIN_DIR))

import importlib.util  # noqa: E402

_test_spec = importlib.util.spec_from_file_location(
    "scanly_train_test_helpers",
    TRAIN_DIR / "test.py",
)
if _test_spec is None or _test_spec.loader is None:
    raise ImportError(f"无法加载 {TRAIN_DIR / 'test.py'}")
_test_mod = importlib.util.module_from_spec(_test_spec)
_test_spec.loader.exec_module(_test_mod)
resolve_model_path = _test_mod.resolve_model_path

from test_core import run_val  # noqa: E402
from train_core import DETECT_CORE_ROOT, read_class_names, solver_device  # noqa: E402
from train_detect_cfg.load_cfg import load_merged_cfg, resolve_val_classes  # noqa: E402
from train_detect_cfg.prepare_dataset import prepare_dataset  # noqa: E402

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    WEIGHT_ROOT = Path("/data/samples/output/v3.3.20")
    RUN_DIR = WEIGHT_ROOT / "core_r50"
    STAGING = Path("/data/samples/output/v3.3.20-eval-test1111")
    VOC = Path("/data/samples/base/cam-all-1105-voc/test-1111")
    # 与训练 classes.txt 顺序一致，避免 ONNX 类索引错位
    CLASSES = [
        "GlueSeam",
        "Tackless",
        "GlueGap",
        "ClampGlue",
        "GlueResidue",
        "ResidualTape",
    ]

    prepare_dataset(
        source_root=VOC,
        output_dir=STAGING,
        train_classes=CLASSES,
        val_ratio=0.0,
        test_ratio=0.0,
        seed=42,
        keep_empty_labels=True,
        copy_images=False,
        label_format="detect",
        use_existing_splits=False,
    )
    train_img = STAGING / "images" / "train"
    train_lbl = STAGING / "labels" / "train"
    test_img = STAGING / "images" / "test"
    test_lbl = STAGING / "labels" / "test"
    if test_img.exists() or test_img.is_symlink():
        if test_img.is_symlink() or test_img.is_file():
            test_img.unlink()
        else:
            shutil.rmtree(test_img)
    if test_lbl.exists() or test_lbl.is_symlink():
        if test_lbl.is_symlink() or test_lbl.is_file():
            test_lbl.unlink()
        else:
            shutil.rmtree(test_lbl)
    test_img.symlink_to(train_img.resolve())
    test_lbl.symlink_to(train_lbl.resolve())
    (STAGING / "data.yaml").write_text(
        "\n".join(
            [
                f"path: {STAGING.resolve()}",
                "train: images/train",
                "val: images/train",
                "test: images/test",
                f"nc: {len(CLASSES)}",
                "names:",
                *[f"  - {n}" for n in CLASSES],
                "",
            ]
        ),
        encoding="utf-8",
    )

    onnx = RUN_DIR / "best.onnx"
    pth = RUN_DIR / "best.pth"
    MODEL_PATH = onnx if onnx.is_file() else pth
    MODEL_YML = DETECT_CORE_ROOT / "configs" / "core" / "core_r50vd_scanly.yml"
    _cfg, _, _ = load_merged_cfg(TRAIN_DIR / "train_detect_core" / "train_config.json")
    VAL_CLASSES = resolve_val_classes(
        _cfg.get("val_classes") or CLASSES[:5],
        read_class_names(STAGING),
        single_cls=False,
    )
    prev = Path.cwd()
    if str(DETECT_CORE_ROOT) not in sys.path:
        sys.path.insert(0, str(DETECT_CORE_ROOT))
    os.chdir(DETECT_CORE_ROOT)
    try:
        run_val(
            output_dir=STAGING,
            model_path=resolve_model_path(MODEL_PATH, train_dir=TRAIN_DIR),
            model_yml=MODEL_YML,
            project=STAGING,
            run_name="eval_test1111",
            device=solver_device("cuda"),
            imgsz=1024,
            batch=1,
            workers=0,
            split="test",
            seed=42,
            single_cls=False,
            save_vis=True,
            vis_conf=0.01,
            vis_iou=0.5,
            val_classes=VAL_CLASSES,
            val_fitness_metric=str(_cfg.get("val_fitness_metric") or "ap"),
            record_latency=True,
        )
    finally:
        os.chdir(prev)
