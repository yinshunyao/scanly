#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v3.3.21 conf=0.2 复评：成都四线七类阈值扫描 + 胶缝低阈值曲线。

口径同 v3.3.21 归档：剔除 cam-all-1105-voc，成都四线=4 个来源；
GT 取自 predictions.jsonl 自带 ground_truth；匹配 IoU>=0.5 贪心。
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from eval_core_v3320_by_source import (  # noqa: E402
    CHENGDU_SOURCES,
    EXCLUDE_SOURCES,
    _counts_at,
    _counts_at_per_class_thr,
    _filter_class,
    _parse_row,
    _filter_classes,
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
CLASS_CN = {
    "GlueSeam": "胶缝",
    "Tackless": "开胶",
    "GlueGap": "崩缺",
    "ClampGlue": "夹胶",
    "GlueResidue": "残胶",
    "Longer": "过长",
    "ResidualTape": "残带",
}
PROD_THR = {
    "GlueSeam": 0.76,
    "Tackless": 0.73,
    "GlueGap": 0.66,
    "ClampGlue": 0.5,
    "GlueResidue": 0.5,
    "Longer": 0.72,
    "ResidualTape": 0.5,
}
DOC = HERE.parents[1] / "训练结果" / "v3.3" / "v3.3.21"
MAP_PATH = DOC / "test_source_map.json"
PRED = HERE / "v3321_test02_predictions.jsonl"
OUT = HERE / "v3321_test02_stats.json"


def main() -> None:
    source_map = json.loads(MAP_PATH.read_text(encoding="utf-8"))
    rows = load_rows(PRED)
    by_source: dict[str, list[dict]] = defaultdict(list)
    missing = 0
    excluded = 0
    for row in rows:
        source = source_map.get(_stem_of(row))
        if source is None:
            missing += 1
            source = "__unknown__"
        if source in EXCLUDE_SOURCES:
            excluded += 1
            continue
        by_source[source].append(row)
    chengdu_rows = []
    for name in CHENGDU_SOURCES:
        chengdu_rows.extend(by_source.get(name) or [])
    parsed = _filter_classes([_parse_row(r) for r in chengdu_rows], set(CLASSES))

    report = {
        "predictions": str(PRED),
        "conf_floor": 0.2,
        "images_chengdu": len(chengdu_rows),
        "missing_map": missing,
        "excluded_cam_all_1105_test": excluded,
        "overall": scan_best_f1(
            chengdu_rows, class_names=CLASSES, conf_min=0.2, conf_max=0.9, step=0.01
        ),
        "at_production_scheme_thr": _counts_at_per_class_thr(
            parsed, PROD_THR, iou_thr=0.5, class_names=CLASSES
        ),
        "glues_seam_curve": {},
        "glues_seam_by_source": {},
    }

    glue_parsed = _filter_class(parsed, "GlueSeam")
    conf = 0.2
    while conf <= 0.8 + 1e-9:
        report["glues_seam_curve"][f"{conf:.2f}"] = _counts_at(
            glue_parsed, conf=conf, iou_thr=0.5
        )
        conf = round(conf + 0.02, 2)
    for src in CHENGDU_SOURCES:
        src_rows = by_source.get(src) or []
        src_parsed = _filter_classes(
            [_parse_row(r) for r in src_rows], {"GlueSeam"}
        )
        src_glue = _filter_class(src_parsed, "GlueSeam")
        report["glues_seam_by_source"][src] = {
            "gt_boxes": sum(len(g) for g, _ in src_glue),
            "at_0.76": _counts_at(src_glue, conf=0.76, iou_thr=0.5),
            "at_0.30": _counts_at(src_glue, conf=0.30, iou_thr=0.5),
            "at_0.20": _counts_at(src_glue, conf=0.20, iou_thr=0.5),
        }

    OUT.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    best = report["overall"]["best_f1"]
    print(
        f"[成都四线七类 conf>=0.2] images={len(chengdu_rows)} "
        f"all-best F1={best['f1']}@{best['conf']} "
        f"GT_images={report['overall']['n_gt_images']}"
    )
    agg = report["at_production_scheme_thr"]
    ov = agg["overall"]
    print(
        f"[生产 scheme 阈值] F1={ov['f1']} P={ov['precision']} R={ov['recall']} "
        f"TP/FP/FN={ov['tp']}/{ov['fp']}/{ov['fn']}"
    )
    for name in CLASSES:
        c = agg["by_class"][name]
        print(
            f"  {CLASS_CN[name]}: thr={c['conf']} GT={c['gt_boxes']} "
            f"TP/FP/FN={c['tp']}/{c['fp']}/{c['fn']} P={c['precision']} R={c['recall']}"
        )
    print("[胶缝阈值曲线] thr -> TP/FP/FN P R")
    for thr, pt in report["glues_seam_curve"].items():
        print(
            f"  {thr}: {pt['tp']}/{pt['fp']}/{pt['fn']} "
            f"P={pt['precision']} R={pt['recall']}"
        )
    print("[胶缝分来源] src GT / @0.76 / @0.30 / @0.20 (TP-FP-FN-R)")
    for src, blk in report["glues_seam_by_source"].items():
        def fmt(p):
            return f"{p['tp']}-{p['fp']}-{p['fn']}-{p['recall']}"
        print(
            f"  {src}: GT={blk['gt_boxes']} "
            f"@{0.76}={fmt(blk['at_0.76'])} "
            f"@{0.30}={fmt(blk['at_0.30'])} "
            f"@{0.20}={fmt(blk['at_0.20'])}"
        )


if __name__ == "__main__":
    main()
