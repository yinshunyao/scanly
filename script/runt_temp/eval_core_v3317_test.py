#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v3.3.17：cam-all-1118 test 集评测（优先 ONNX）。"""
from __future__ import annotations

import logging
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

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    OUTPUT_DIR = Path("/data/samples/output/v3.3.17")
    RUN_DIR = OUTPUT_DIR / "core_r50"
    # 有 ONNX 用 ONNX；否则回退 best.pth
    onnx = RUN_DIR / "best.onnx"
    pth = RUN_DIR / "best.pth"
    MODEL_PATH = onnx if onnx.is_file() else pth
    MODEL_YML = DETECT_CORE_ROOT / "configs" / "core" / "core_r50vd_scanly.yml"
    _cfg, _, _ = load_merged_cfg(TRAIN_DIR / "train_detect_core" / "train_config.json")
    VAL_CLASSES = resolve_val_classes(
        _cfg.get("val_classes") or ["GlueSeam", "Tackless", "GlueGap"],
        read_class_names(OUTPUT_DIR),
        single_cls=False,
    )
    prev = Path.cwd()
    import os

    if str(DETECT_CORE_ROOT) not in sys.path:
        sys.path.insert(0, str(DETECT_CORE_ROOT))
    os.chdir(DETECT_CORE_ROOT)
    try:
        run_val(
            output_dir=OUTPUT_DIR,
            model_path=resolve_model_path(MODEL_PATH, train_dir=TRAIN_DIR),
            model_yml=MODEL_YML,
            project=OUTPUT_DIR,
            run_name="core_r50",
            device=solver_device("cuda"),
            imgsz=1024,
            batch=1,
            workers=0,
            split="test",
            seed=42,
            single_cls=False,
            save_vis=True,
            vis_conf=0.5,
            vis_iou=0.5,
            val_classes=VAL_CLASSES,
            val_fitness_metric=str(_cfg.get("val_fitness_metric") or "ap"),
            record_latency=True,
        )
    finally:
        os.chdir(prev)
