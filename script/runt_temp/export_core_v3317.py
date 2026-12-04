#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v3.3.17：best.pth → best.onnx（5080 staging）。"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

TRAIN_DIR = Path(__file__).resolve().parent
if str(TRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TRAIN_DIR))

from export_core import main  # noqa: E402
from train_core import DETECT_CORE_ROOT  # noqa: E402

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main(
        checkpoint=Path("/data/samples/output/v3.3.17/core_r50/best.pth"),
        model_yml=DETECT_CORE_ROOT / "configs" / "core" / "core_r50vd_scanly.yml",
        output_onnx=Path("/data/samples/output/v3.3.17/core_r50/best.onnx"),
        output_dir=Path("/data/samples/output/v3.3.17"),
        imgsz=1024,
        single_cls=False,
        num_classes=3,
        check=True,
        simplify=False,
    )
