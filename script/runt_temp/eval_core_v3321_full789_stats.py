#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v3.3.21 全量 789 张逐类最优 F1 扫描（离线，不重新推理）。

口径：
- 成都四线 386 + 过长-voc 126  → 吃 `v3321_test02_predictions.jsonl`（conf=0.2 低阈产物）
- test-1111 重标 277           → 吃 `eval_test1111/predictions.jsonl`（本地归档）
- 混合 test 里旧标 `cam-all-1105-voc` 按规则剔除（不作 1105 能力口径）
- 逐类独立扫阈 conf∈[0.2, 0.9]，步长 0.01；匹配 IoU>=0.5 贪心
输出：训练结果/v3.3/v3.3.21/subset_stats_full789.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from eval_core_v3320_by_source import (  # noqa: E402
    CHENGDU_SOURCES,
    _filter_classes,
    _parse_row,
    _stem_of,
    load_rows,
    scan_best_f1,
)

CLASSES = [
    "GlueSeam",
    "Tackless",
    "GlueGap",
    "ClampGlue",
    "GlueResidue",
    "Longer",
    "ResidualTape",
]
DOC = HERE.parents[1] / "训练结果" / "v3.3" / "v3.3.21"
MAP_PATH = DOC / "test_source_map.json"
MIXED_PRED = HERE / "v3321_test02_predictions.jsonl"
T1111_PRED = DOC / "eval_test1111" / "predictions.jsonl"
OUT = DOC / "subset_stats_full789.json"


def main() -> None:
    source_map = json.loads(MAP_PATH.read_text(encoding="utf-8"))
    pool_src = set(list(CHENGDU_SOURCES) + ["过长-voc"])
    mixed = load_rows(MIXED_PRED)
    chengdu_guochang = [
        r for r in mixed if source_map.get(_stem_of(r)) in pool_src
    ]
    t1111 = load_rows(T1111_PRED)
    full = chengdu_guochang + t1111

    t0 = time.time()
    rep = scan_best_f1(
        full, class_names=CLASSES, conf_min=0.2, conf_max=0.9, step=0.01
    )

    report = {
        "scope": "full789 = 成都四线386 + 过长-voc126 + test-1111重标277; 旧标cam-all-1105-voc剔除",
        "sources": {
            "chengdu_guochang": str(MIXED_PRED),
            "test_1111": str(T1111_PRED),
        },
        "images": len(full),
        "scan_seconds": round(time.time() - t0, 2),
        "conf_floor": 0.2,
        "conf_ceil": 0.9,
        "step": 0.01,
        "iou_thr": 0.5,
        **rep,
    }
    OUT.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    best = rep["best_f1"]
    print(
        f"[全量789 统一阈值] F1={best['f1']}@{best['conf']} "
        f"P={best['precision']} R={best['recall']} "
        f"TP/FP/FN={best['tp']}/{best['fp']}/{best['fn']}"
    )
    agg = rep["per_class_agg"]["overall"]
    print(
        f"[全量789 逐类最优聚合] F1={agg['f1']} P={agg['precision']} "
        f"R={agg['recall']} TP/FP/FN={agg['tp']}/{agg['fp']}/{agg['fn']}"
    )
    print(f"逐类最优阈值: {rep['per_class_best_thresholds']}")
    for name in CLASSES:
        info = rep["by_class"][name]
        if info.get("skipped"):
            print(f"  {name}: 无GT/预测")
            continue
        b = info["class_best_f1"]
        print(
            f"  {name} gt={info['gt_boxes']} best@{b['conf']} "
            f"F1={b['f1']} P={b['precision']} R={b['recall']} "
            f"TP/FP/FN={b['tp']}/{b['fp']}/{b['fn']}"
        )
    print(f"written: {OUT}")


if __name__ == "__main__":
    main()
