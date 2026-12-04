#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""One-shot RT-DETRv2 r50 (v3.3.8) eval on cam-all-1105 test-1111 (5080).

Expects YOLO staging at OUTPUT_DIR with images/test + labels/test (3 classes).
Writes test_metrics.json + predictions.jsonl under TRAIN_PROJECT/RUN_NAME.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

# When encrypted, this file lives inside the train package root.
TRAIN_DIR = Path(__file__).resolve().parent
if str(TRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TRAIN_DIR))

from test import resolve_model_path  # noqa: E402
from test_core import main  # noqa: E402
from train_core import DETECT_CORE_ROOT, read_class_names  # noqa: E402
from train_detect_cfg.load_cfg import load_merged_cfg, resolve_val_classes  # noqa: E402

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    OUTPUT_DIR = Path("/data/samples/output/v3.3.8-eval-test1111")
    MODEL_PATH = Path("/data/samples/output/v3.3.8-eval-test1111/3.3.8.onnx")
    MODEL_YML = DETECT_CORE_ROOT / "configs" / "core" / "core_r50vd_scanly.yml"
    TRAIN_PROJECT = OUTPUT_DIR
    RUN_NAME = "eval_test1111"

    IMGSZ = 1024
    BATCH = 1
    WORKERS = 0
    DEVICE = "cuda"
    SINGLE_CLS = False
    SPLIT = "test"
    SEED = 42
    SAVE_VIS = True
    VIS_CONF = 0.01
    VIS_IOU = 0.5

    _cfg, _, _ = load_merged_cfg(TRAIN_DIR / "train_detect_core" / "train_config.json")
    VAL_CLASSES = resolve_val_classes(
        _cfg.get("val_classes") or ["GlueSeam", "Tackless", "GlueGap"],
        read_class_names(OUTPUT_DIR),
        single_cls=SINGLE_CLS,
    )
    VAL_FITNESS_METRIC = str(_cfg.get("val_fitness_metric") or "ap")

    main(
        output_dir=OUTPUT_DIR,
        model_path=resolve_model_path(MODEL_PATH, train_dir=TRAIN_DIR),
        model_yml=MODEL_YML,
        train_project=TRAIN_PROJECT,
        run_name=RUN_NAME,
        imgsz=IMGSZ,
        batch=BATCH,
        workers=WORKERS,
        device=DEVICE,
        split=SPLIT,
        seed=SEED,
        single_cls=SINGLE_CLS,
        save_vis=SAVE_VIS,
        vis_conf=VIS_CONF,
        vis_iou=VIS_IOU,
        val_classes=VAL_CLASSES,
        val_fitness_metric=VAL_FITNESS_METRIC,
    )
