#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""胶缝漏检归因：用 conf=0.2 全量预测逐 GT 框找最佳匹配。

诊断口径（按 GT 找最佳预测，非严格贪心，仅用于归因）：
- hit@0.76：该 GT 有胶缝预测 IoU>=0.5 且分数 >=0.76
- blocked_*：IoU>=0.5 但分数落在阈值以下区间（降阈值可救回）
- class_confusion：胶缝无 IoU>=0.5，但其它类有 IoU>=0.5（归因类混淆）
- localized_low_iou：胶缝最佳 IoU 在 [0.3,0.5)（定位到但框不准）
- no_glue_proposal：胶缝最佳 IoU <0.3（基本没提框）
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from eval_core_v3320_by_source import (  # noqa: E402
    CHENGDU_SOURCES,
    EXCLUDE_SOURCES,
    _iou,
    _stem_of,
    load_rows,
)

DOC = HERE.parents[1] / "训练结果" / "v3.3" / "v3.3.21"
MAP_PATH = DOC / "test_source_map.json"
PRED = HERE / "v3321_test02_predictions.jsonl"
OUT = HERE / "glue_seam_fn_diag.json"
BINS = [(0.76, 1.01), (0.5, 0.76), (0.3, 0.5), (0.2, 0.3)]


def bin_of(score: float) -> str:
    for lo, hi in BINS:
        if lo <= score < hi:
            return f"[{lo},{hi})"
    return f"<{BINS[-1][0]}"


def main() -> None:
    source_map = json.loads(MAP_PATH.read_text(encoding="utf-8"))
    rows = load_rows(PRED)
    chengdu = []
    for row in rows:
        src = source_map.get(_stem_of(row))
        if src in EXCLUDE_SOURCES or src not in CHENGDU_SOURCES:
            continue
        chengdu.append((src, row))

    gts = []
    pred_bins = Counter()
    pred_bins_tp = Counter()
    gt_images = 0
    img_no_glue_pred = 0
    img_has_glue_bad_iou = 0

    for src, row in chengdu:
        stem = _stem_of(row)
        preds = row.get("predictions") or []
        glue_preds = [p for p in preds if p["label"] == "GlueSeam"]
        gt_glue = [g for g in (row.get("ground_truth") or []) if g["label"] == "GlueSeam"]
        if gt_glue:
            gt_images += 1
            if not glue_preds:
                img_no_glue_pred += 1
        for g in gt_glue:
            gbox = [float(x) for x in g["box"]]
            best_glue = (-1.0, 0.0)
            for p in glue_preds:
                v = _iou(gbox, [float(x) for x in p["box"]])
                if v > best_glue[1] or (v == best_glue[1] and p["score"] > best_glue[0]):
                    best_glue = (float(p["score"]), v)
            best_any = ("", -1.0, 0.0)
            for p in preds:
                v = _iou(gbox, [float(x) for x in p["box"]])
                if v > best_any[2]:
                    best_any = (p["label"], float(p["score"]), v)
            w = gbox[2] - gbox[0]
            h = gbox[3] - gbox[1]
            score, iou = best_glue
            if iou >= 0.5:
                cat = "hit@0.76" if score >= 0.76 else "blocked_" + bin_of(score)
            elif best_any[2] >= 0.5:
                cat = "class_confusion"
            elif iou >= 0.3:
                cat = "localized_low_iou"
            else:
                cat = "no_glue_proposal"
            gts.append(
                {
                    "source": src,
                    "stem": stem,
                    "gt_wh": [round(w, 1), round(h, 1)],
                    "glue_score": round(score, 4),
                    "glue_iou": round(iou, 4),
                    "any_label": best_any[0],
                    "any_score": round(best_any[1], 4),
                    "any_iou": round(best_any[2], 4),
                    "category": cat,
                }
            )
        # 预测侧：每条胶缝预测的分数桶及是否命中任一胶缝 GT（逐框诊断，可能同一 GT 被多框命中）
        gt_boxes = [[float(x) for x in g["box"]] for g in gt_glue]
        for p in glue_preds:
            pbox = [float(x) for x in p["box"]]
            is_tp = any(_iou(pbox, gb) >= 0.5 for gb in gt_boxes)
            pred_bins[bin_of(float(p["score"]))] += 1
            if is_tp:
                pred_bins_tp[bin_of(float(p["score"]))] += 1
        if gt_glue and glue_preds and all(
            max((_iou([float(x) for x in p["box"]], [float(y) for y in g["box"]]) for p in glue_preds), default=0.0) < 0.5
            for g in gt_glue
        ):
            img_has_glue_bad_iou += 1

    cats = Counter(g["category"] for g in gts)
    fn076 = [g for g in gts if g["category"] != "hit@0.76"]

    def _median(vals: list[float]) -> float:
        if not vals:
            return 0.0
        s = sorted(vals)
        return s[len(s) // 2]

    hit_wh = [g["gt_wh"] for g in gts if g["category"] == "hit@0.76"]
    miss_wh = [g["gt_wh"] for g in fn076]
    size_stats = {
        "hit_median_wh": [_median([w for w, _ in hit_wh]), _median([h for _, h in hit_wh])],
        "miss_median_wh": [_median([w for w, _ in miss_wh]), _median([h for _, h in miss_wh])],
    }
    report = {
        "images_chengdu": len(chengdu),
        "images_with_glue_gt": gt_images,
        "images_glue_gt_no_any_glue_pred": img_no_glue_pred,
        "images_glue_gt_preds_all_iou_below_0.5": img_has_glue_bad_iou,
        "gt_boxes": len(gts),
        "categories": dict(cats),
        "fn_at_0.76": fn076,
        "size_stats": size_stats,
        "glue_pred_score_bins": {
            k: {"all": pred_bins.get(k, 0), "matching_gt": pred_bins_tp.get(k, 0)}
            for k in ["[0.76,1.01)", "[0.5,0.76)", "[0.3,0.5)", "[0.2,0.3)"]
        },
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"成都四线 386 图中含胶缝 GT 的图 {gt_images} 张；胶缝 GT {len(gts)} 框")
    print("分类:", dict(cats))
    print(
        "含胶缝GT但全图无任何胶缝预测的图:",
        img_no_glue_pred,
        "；有胶缝预测但全部 IoU<0.5 的图:",
        img_has_glue_bad_iou,
    )
    print("\n@0.76 漏检明细（共 %d）:" % len(fn076))
    for g in sorted(fn076, key=lambda x: -x["glue_score"]):
        print(
            f"  {g['category']:<22} glue_score={g['glue_score']:<7} glue_iou={g['glue_iou']:<6} "
            f"any={g['any_label']}@{g['any_score']}/{g['any_iou']} gt_wh={g['gt_wh']} {g['stem'][-40:]}"
        )
    print("\n胶缝预测分数桶（全部 / 命中GT）:")
    for k, v in report["glue_pred_score_bins"].items():
        print(f"  {k}: {v['all']} / {v['matching_gt']}")


if __name__ == "__main__":
    main()
