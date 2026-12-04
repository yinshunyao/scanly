#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v3.3.21：分来源 × 分缺陷离线统计（七类 + 过长包）。

口径：
- 混合 test 的 predictions 里剔除 `cam-all-1105-voc`（旧标 test 不作 1105 能力口径）
- 成都四线 / 过长-voc 仍用混合 test 预测
- 主口径：成都七类；过长包单独报；共享六类旁注对 3.3.20；共享三类旁注对 19
- test-1111 若本地有预测则一并扫，否则跳过
不重新推理。
"""
from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

# 复用 v3.3.20 扫阈核心
from eval_core_v3320_by_source import (  # type: ignore
    SHARED3,
    _print_scope,
    load_rows,
    scan_best_f1,
    _stem_of,
)

logger = logging.getLogger(__name__)

CLASS_ORDER = [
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
SHARED6 = [
    "GlueSeam",
    "Tackless",
    "GlueGap",
    "ClampGlue",
    "GlueResidue",
    "ResidualTape",
]
EXCLUDE_SOURCES = {"cam-all-1105-voc"}
CHENGDU_SOURCES = ("A线大板_1120", "A线小板", "B线大板", "B线小板")
LONGER_SOURCE = "过长-voc"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    DOC = Path(__file__).resolve().parents[2] / "训练结果" / "v3.3" / "v3.3.21"
    MAP_PATH = DOC / "test_source_map.json"
    PRED_PATH = DOC / "predictions.jsonl"
    TEST1111_PRED = DOC / "eval_test1111" / "predictions.jsonl"
    OUT_PATH = DOC / "subset_stats.json"
    OUT_PER_CLASS = DOC / "subset_stats_per_class_thr.json"
    OUT_SHARED6 = DOC / "subset_stats_shared6.json"
    OUT_SHARED3 = DOC / "subset_stats_shared3.json"

    # monkeypatch class labels used in print helpers via module globals is not needed;
    # we pass class_names explicitly.
    source_map = json.loads(MAP_PATH.read_text(encoding="utf-8"))
    rows = load_rows(PRED_PATH)
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    missing = 0
    excluded_1105 = 0
    for row in rows:
        stem = _stem_of(row)
        source = source_map.get(stem)
        if source is None:
            missing += 1
            source = "__unknown__"
        if source in EXCLUDE_SOURCES:
            excluded_1105 += 1
            continue
        by_source[source].append(row)

    chengdu_rows: list[dict[str, Any]] = []
    for name in CHENGDU_SOURCES:
        chengdu_rows.extend(by_source.get(name) or [])
    longer_rows = list(by_source.get(LONGER_SOURCE) or [])
    eplus_rows = chengdu_rows + longer_rows

    report: dict[str, Any] = {
        "predictions": str(PRED_PATH),
        "test_source_map": str(MAP_PATH),
        "test1111_predictions": str(TEST1111_PRED) if TEST1111_PRED.is_file() else None,
        "missing_map": missing,
        "excluded_cam_all_1105_test": excluded_1105,
        "policy": (
            "exclude_old_1105_test; overall=chengdu_7cls; "
            "longer_source_separate; shared6_vs_20; shared3_vs_19; classes=7"
        ),
        "class_order": CLASS_ORDER,
        "overall_chengdu": scan_best_f1(chengdu_rows, class_names=CLASS_ORDER),
        "overall_eplus": scan_best_f1(eplus_rows, class_names=CLASS_ORDER),
        "by_source": {},
    }
    for source in [*CHENGDU_SOURCES, LONGER_SOURCE]:
        src_rows = by_source.get(source) or []
        if not src_rows:
            continue
        report["by_source"][source] = scan_best_f1(src_rows, class_names=CLASS_ORDER)
        logger.info(
            "source=%s images=%s best=%s",
            source,
            len(src_rows),
            report["by_source"][source]["best_f1"],
        )

    test1111_rows: list[dict[str, Any]] | None = None
    if TEST1111_PRED.is_file():
        test1111_rows = load_rows(TEST1111_PRED)
        report["by_source"]["test-1111"] = scan_best_f1(
            test1111_rows, class_names=CLASS_ORDER
        )
        logger.info(
            "source=test-1111 images=%s best=%s",
            len(test1111_rows),
            report["by_source"]["test-1111"]["best_f1"],
        )
    else:
        logger.warning("skip test-1111: missing %s", TEST1111_PRED)

    OUT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    logger.info("wrote %s", OUT_PATH)

    per_class_report: dict[str, Any] = {
        "policy": "per_class_independent_best_f1_threshold; exclude_old_1105; classes=7",
        "overall_chengdu": report["overall_chengdu"].get("per_class_agg"),
        "overall_eplus": report["overall_eplus"].get("per_class_agg"),
        "by_source": {},
    }
    for scope, block in report["by_source"].items():
        agg = (block or {}).get("per_class_agg")
        if agg:
            per_class_report["by_source"][scope] = agg
    OUT_PER_CLASS.write_text(
        json.dumps(per_class_report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    logger.info("wrote %s", OUT_PER_CLASS)

    shared6 = {
        "policy": "shared6_side_note_vs_v3320; not_primary_baseline",
        "class_order": SHARED6,
        "overall_chengdu": scan_best_f1(chengdu_rows, class_names=SHARED6),
        "by_source": {},
    }
    if test1111_rows is not None:
        shared6["by_source"]["test-1111"] = scan_best_f1(
            test1111_rows, class_names=SHARED6
        )
    OUT_SHARED6.write_text(
        json.dumps(shared6, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    logger.info("wrote %s", OUT_SHARED6)

    shared3 = {
        "policy": "shared3_side_note_vs_v3319; not_primary_baseline",
        "class_order": SHARED3,
        "overall_chengdu": scan_best_f1(chengdu_rows, class_names=SHARED3),
        "by_source": {},
    }
    if test1111_rows is not None:
        shared3["by_source"]["test-1111"] = scan_best_f1(
            test1111_rows, class_names=SHARED3
        )
    OUT_SHARED3.write_text(
        json.dumps(shared3, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    logger.info("wrote %s", OUT_SHARED3)

    _print_scope("成都四线(七类)", report["overall_chengdu"])
    _print_scope("成都+过长(七类)", report["overall_eplus"])
    for scope in [*CHENGDU_SOURCES, LONGER_SOURCE, "test-1111"]:
        if scope in report["by_source"]:
            _print_scope(scope, report["by_source"][scope])
    _print_scope("成都四线(共享六类旁注)", shared6["overall_chengdu"])
    _print_scope("成都四线(共享三类旁注)", shared3["overall_chengdu"])


if __name__ == "__main__":
    main()
