#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v3.3.21 图像级（位置无关）统计。阈值取各范围框最佳 F1。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

# 复用 18/19 图级核心
_SYS = Path(__file__).resolve().parent / "img_level_v3318_19"
if str(_SYS) not in sys.path:
    sys.path.insert(0, str(_SYS))

import compute_image_level as cil  # noqa: E402

DOC = Path(__file__).resolve().parents[2] / "训练结果" / "v3.3" / "v3.3.21"

CLASS7 = [
    "GlueSeam",
    "Tackless",
    "GlueGap",
    "ClampGlue",
    "GlueResidue",
    "Longer",
    "ResidualTape",
]
CLASS6 = [
    "GlueSeam",
    "Tackless",
    "GlueGap",
    "ClampGlue",
    "GlueResidue",
    "ResidualTape",
]
CLASS3 = ["GlueSeam", "Tackless", "GlueGap"]
CLASS_CN = {
    "GlueSeam": "胶缝",
    "Tackless": "开胶",
    "GlueGap": "崩缺",
    "ClampGlue": "夹胶",
    "GlueResidue": "残胶",
    "Longer": "过长",
    "ResidualTape": "残带",
}
CHENGDU = ("A线大板_1120", "A线小板", "B线大板", "B线小板")


def _with_classes(names: list[str]):
    cil.CLASS_ORDER = list(names)
    cil.CLASS_CN = {k: CLASS_CN[k] for k in names}


def filter_sources(rows, smap, keep: set[str] | None = None, exclude: set[str] | None = None):
    out = []
    for row in rows:
        src = cil.source_of(row, smap)
        if exclude and (src in exclude or src.startswith("cam-all-1105")):
            continue
        if keep is not None and src not in keep:
            continue
        out.append(row)
    return out


def filter_labels(rows, keep: set[str]):
    """只保留指定类的 GT/预测，便于共享子集图级与框级口径对齐。"""
    out = []
    for row in rows:
        gts = [g for g in (row.get("ground_truth") or []) if str(g.get("label")) in keep]
        preds = [p for p in (row.get("predictions") or []) if str(p.get("label")) in keep]
        out.append({**row, "ground_truth": gts, "predictions": preds})
    return out


def main() -> None:
    smap = cil.load_source_map(DOC / "test_source_map.json")
    mixed = cil.load_jsonl(DOC / "predictions.jsonl")
    chengdu = filter_sources(mixed, smap, keep=set(CHENGDU))
    longer = filter_sources(mixed, smap, keep={"过长-voc"})
    t1111 = cil.load_jsonl(DOC / "eval_test1111" / "predictions.jsonl")

    scopes = {
        "chengdu_7": (chengdu, 0.74, CLASS7),
        "chengdu_shared6": (chengdu, 0.74, CLASS6),
        "chengdu_shared3": (chengdu, 0.74, CLASS3),
        "longer_voc_7": (longer, 0.54, CLASS7),
        "test1111_7": (t1111, 0.53, CLASS7),
        "test1111_shared6": (t1111, 0.53, CLASS6),
        "test1111_shared3": (t1111, 0.53, CLASS3),
    }

    out: dict = {
        "version": "v3.3.21",
        "note": "Image-level ignores box location. Thresholds = box best-F1 per scope.",
        "scopes": {},
    }
    for name, (rows, thr, classes) in scopes.items():
        _with_classes(classes)
        rows_f = filter_labels(rows, set(classes))
        block = {
            "n_images": len(rows_f),
            "class_order": list(classes),
            "box_best_f1_threshold": thr,
            "at_0.50": cil.metrics_at(rows_f, 0.50),
            "at_box_best_f1": cil.metrics_at(rows_f, float(thr)),
        }
        out["scopes"][name] = block
        g = block["at_box_best_f1"]["gt_positive_images"]
        print(
            f"[{name}] thr={thr} presence {g['presence_hit']}/{g['count']} "
            f"iou {g['iou_matched_hit']}/{g['count']}"
        )
        for c in classes:
            pc = block["at_box_best_f1"]["per_class"][c]
            if pc["support_pos"] == 0 and pc["tp"] + pc["fp"] == 0:
                continue
            print(
                f"  {CLASS_CN[c]}: F1={pc['f1']:.3f} R={pc['recall']:.3f} "
                f"hit={pc['presence_hit']} iou={pc['iou_matched_hit']}"
            )

    path = DOC / "image_level_stats.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    main()
