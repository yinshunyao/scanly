#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v3.3.20：分来源 × 分缺陷离线统计（六类）。

口径：
- 混合 test 的 predictions 里剔除 `cam-all-1105-voc`（旧标 test 不作 1105 能力口径）
- 成都四线仍用混合 test 预测
- 1105 能力改吃 `test-1111` 预测（重标外卷）
不重新推理。
"""
from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

CLASS_ORDER = [
    "GlueSeam",
    "Tackless",
    "GlueGap",
    "ClampGlue",
    "GlueResidue",
    "ResidualTape",
]
CLASS_CN = {
    "GlueSeam": "胶缝",
    "Tackless": "开胶",
    "GlueGap": "崩缺",
    "ClampGlue": "夹胶",
    "GlueResidue": "残胶",
    "ResidualTape": "残带",
}
SHARED3 = ["GlueSeam", "Tackless", "GlueGap"]
EXCLUDE_SOURCES = {"cam-all-1105-voc"}
CHENGDU_SOURCES = ("A线大板_1120", "A线小板", "B线大板", "B线小板")


def _iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _match_counts(
    gts: list[tuple[str, list[float]]],
    preds: list[tuple[str, float, list[float]]],
    *,
    conf: float,
    iou_thr: float,
) -> tuple[int, int, int]:
    preds_f = [p for p in preds if p[1] >= conf]
    preds_f.sort(key=lambda x: -x[1])
    used = [False] * len(gts)
    tp = fp = 0
    for cls, _score, box in preds_f:
        best_i, best_iou = -1, 0.0
        for i, (gcls, gbox) in enumerate(gts):
            if used[i] or gcls != cls:
                continue
            v = _iou(box, gbox)
            if v > best_iou:
                best_iou, best_i = v, i
        if best_i >= 0 and best_iou >= iou_thr:
            used[best_i] = True
            tp += 1
        else:
            fp += 1
    fn = sum(1 for u in used if not u)
    return tp, fp, fn


def _f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return prec, rec, f1


def _stem_of(row: dict[str, Any]) -> str:
    raw = row.get("file_name") or row.get("stem") or ""
    return Path(str(raw)).stem


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def _parse_row(
    row: dict[str, Any],
) -> tuple[list[tuple[str, list[float]]], list[tuple[str, float, list[float]]]]:
    gts: list[tuple[str, list[float]]] = []
    for g in row.get("ground_truth") or []:
        gts.append((str(g["label"]), [float(x) for x in g["box"]]))
    preds: list[tuple[str, float, list[float]]] = []
    for p in row.get("predictions") or []:
        preds.append(
            (str(p["label"]), float(p["score"]), [float(x) for x in p["box"]])
        )
    return gts, preds


def _filter_classes(
    parsed: list[
        tuple[list[tuple[str, list[float]]], list[tuple[str, float, list[float]]]]
    ],
    keep: set[str],
) -> list[tuple[list[tuple[str, list[float]]], list[tuple[str, float, list[float]]]]]:
    out = []
    for gts, preds in parsed:
        g = [(c, b) for c, b in gts if c in keep]
        p = [(c, s, b) for c, s, b in preds if c in keep]
        out.append((g, p))
    return out


def _image_hit(gts, preds, *, conf: float, iou_thr: float) -> bool:
    if not gts:
        return False
    tp, _fp, _fn = _match_counts(gts, preds, conf=conf, iou_thr=iou_thr)
    return tp > 0


def _point(
    tp: int,
    fp: int,
    fn: int,
    *,
    conf: float,
    n_images: int,
    n_gt_images: int,
    hit: int,
) -> dict[str, Any]:
    prec, rec, f1 = _f1(tp, fp, fn)
    return {
        "conf": round(conf, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 6),
        "recall": round(rec, 6),
        "f1": round(f1, 6),
        "images": n_images,
        "gt_images": n_gt_images,
        "iou_image_hit": hit,
    }


def _filter_class(
    parsed: list[
        tuple[list[tuple[str, list[float]]], list[tuple[str, float, list[float]]]]
    ],
    class_name: str,
) -> list[tuple[list[tuple[str, list[float]]], list[tuple[str, float, list[float]]]]]:
    out = []
    for gts, preds in parsed:
        g = [(c, b) for c, b in gts if c == class_name]
        p = [(c, s, b) for c, s, b in preds if c == class_name]
        out.append((g, p))
    return out


def _counts_at(
    parsed: list[
        tuple[list[tuple[str, list[float]]], list[tuple[str, float, list[float]]]]
    ],
    *,
    conf: float,
    iou_thr: float,
) -> dict[str, Any]:
    tp = fp = fn = hit = 0
    n_gt_images = sum(1 for gts, _ in parsed if gts)
    for gts, preds in parsed:
        t, f, n = _match_counts(gts, preds, conf=conf, iou_thr=iou_thr)
        tp += t
        fp += f
        fn += n
        if _image_hit(gts, preds, conf=conf, iou_thr=iou_thr):
            hit += 1
    return _point(
        tp,
        fp,
        fn,
        conf=conf,
        n_images=len(parsed),
        n_gt_images=n_gt_images,
        hit=hit,
    )


def _counts_at_per_class_thr(
    parsed: list[
        tuple[list[tuple[str, list[float]]], list[tuple[str, float, list[float]]]]
    ],
    thresholds: dict[str, float],
    *,
    iou_thr: float,
    class_names: list[str],
) -> dict[str, Any]:
    """各类用各自阈值匹配后汇总。"""
    tp = fp = fn = hit = 0
    by_class: dict[str, Any] = {}
    n_gt_images = sum(1 for gts, _ in parsed if gts)
    for name in class_names:
        conf = float(thresholds.get(name, 0.5))
        cls_parsed = _filter_class(parsed, name)
        pt = _counts_at(cls_parsed, conf=conf, iou_thr=iou_thr)
        by_class[name] = {
            "conf": conf,
            "tp": pt["tp"],
            "fp": pt["fp"],
            "fn": pt["fn"],
            "precision": pt["precision"],
            "recall": pt["recall"],
            "f1": pt["f1"],
            "gt_boxes": sum(len(g) for g, _ in cls_parsed),
            "name_cn": CLASS_CN.get(name, name),
        }
        tp += pt["tp"]
        fp += pt["fp"]
        fn += pt["fn"]
    # 图命中：任一 GT 类在其阈值下命中即计
    for gts, preds in parsed:
        if not gts:
            continue
        ok = False
        for name in class_names:
            conf = float(thresholds.get(name, 0.5))
            g = [(c, b) for c, b in gts if c == name]
            p = [(c, s, b) for c, s, b in preds if c == name]
            if g and _image_hit(g, p, conf=conf, iou_thr=iou_thr):
                ok = True
                break
        if ok:
            hit += 1
    overall = _point(
        tp,
        fp,
        fn,
        conf=-1.0,
        n_images=len(parsed),
        n_gt_images=n_gt_images,
        hit=hit,
    )
    return {"thresholds": {k: thresholds[k] for k in class_names if k in thresholds}, "overall": overall, "by_class": by_class}


def scan_best_f1(
    rows: list[dict[str, Any]],
    *,
    iou_thr: float = 0.5,
    conf_min: float = 0.5,
    conf_max: float = 0.99,
    step: float = 0.01,
    class_names: list[str] | None = None,
) -> dict[str, Any]:
    names = class_names or CLASS_ORDER
    keep = set(names)
    parsed_all = [_parse_row(row) for row in rows]
    parsed = _filter_classes(parsed_all, keep)
    n_gt_images = sum(1 for gts, _ in parsed if gts)
    best: dict[str, Any] | None = None
    at_05: dict[str, Any] | None = None
    conf = conf_min
    while conf <= conf_max + 1e-9:
        point = _counts_at(parsed, conf=conf, iou_thr=iou_thr)
        if abs(conf - 0.5) < 1e-9:
            at_05 = point
        if best is None or point["f1"] > best["f1"] or (
            abs(point["f1"] - best["f1"]) < 1e-12 and conf < best["conf"]
        ):
            best = point
        conf += step

    by_class: dict[str, Any] = {}
    best_conf = float(best["conf"]) if best else conf_min
    class_best_thresholds: dict[str, float] = {}
    for name in names:
        cls_parsed = _filter_class(parsed, name)
        gt_boxes = sum(len(g) for g, _ in cls_parsed)
        pred_boxes_05 = sum(
            sum(1 for _c, s, _b in p if s >= 0.5) for _g, p in cls_parsed
        )
        if gt_boxes == 0 and pred_boxes_05 == 0:
            by_class[name] = {
                "name_cn": CLASS_CN.get(name, name),
                "gt_boxes": 0,
                "skipped": True,
            }
            continue
        cls_best: dict[str, Any] | None = None
        c = conf_min
        while c <= conf_max + 1e-9:
            pt = _counts_at(cls_parsed, conf=c, iou_thr=iou_thr)
            if cls_best is None or pt["f1"] > cls_best["f1"] or (
                abs(pt["f1"] - cls_best["f1"]) < 1e-12 and c < cls_best["conf"]
            ):
                cls_best = pt
            c += step
        assert cls_best is not None
        class_best_thresholds[name] = float(cls_best["conf"])
        by_class[name] = {
            "name_cn": CLASS_CN.get(name, name),
            "gt_boxes": gt_boxes,
            "at_scope_best_conf": _counts_at(
                cls_parsed, conf=best_conf, iou_thr=iou_thr
            ),
            "class_best_f1": cls_best,
            "at_conf_0.5": _counts_at(cls_parsed, conf=0.5, iou_thr=iou_thr),
        }

    per_class_agg = None
    if class_best_thresholds:
        per_class_agg = _counts_at_per_class_thr(
            parsed, class_best_thresholds, iou_thr=iou_thr, class_names=names
        )

    return {
        "best_f1": best,
        "at_conf_0.5": at_05,
        "n_images": len(parsed),
        "n_gt_images": n_gt_images,
        "conf_floor": conf_min,
        "class_names": names,
        "by_class": by_class,
        "per_class_best_thresholds": class_best_thresholds,
        "per_class_agg": per_class_agg,
    }


def _print_scope(scope: str, block: dict[str, Any]) -> None:
    best = block["best_f1"]
    print(f"\n[{scope}] all F1={best['f1']}@{best['conf']}")
    for name in block.get("class_names") or CLASS_ORDER:
        info = block["by_class"].get(name) or {}
        if info.get("skipped"):
            print(f"  {CLASS_CN.get(name, name)}: (无 GT/预测)")
            continue
        pt = info["at_scope_best_conf"]
        cb = info.get("class_best_f1") or {}
        print(
            f"  {CLASS_CN.get(name, name)}: "
            f"F1={pt['f1']} P={pt['precision']} R={pt['recall']} "
            f"TP/FP/FN={pt['tp']}/{pt['fp']}/{pt['fn']} "
            f"(scope_conf={best['conf']}; class_best={cb.get('f1')}@{cb.get('conf')})"
        )
    agg = block.get("per_class_agg") or {}
    if agg:
        ov = agg["overall"]
        print(
            f"  [分阈值汇总] F1={ov['f1']} P={ov['precision']} R={ov['recall']} "
            f"thr={agg.get('thresholds')}"
        )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    OUTPUT_DIR = Path("/data/samples/output/v3.3.20")
    RUN_DIR = OUTPUT_DIR / "core_r50"
    MAP_PATH = OUTPUT_DIR / "test_source_map.json"
    PRED_PATH = RUN_DIR / "predictions.jsonl"
    TEST1111_PRED = Path(
        "/data/samples/output/v3.3.20-eval-test1111/eval_test1111/predictions.jsonl"
    )
    OUT_PATH = RUN_DIR / "subset_stats.json"
    OUT_PER_CLASS = RUN_DIR / "subset_stats_per_class_thr.json"
    OUT_SHARED3 = RUN_DIR / "subset_stats_shared3.json"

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

    report: dict[str, Any] = {
        "predictions": str(PRED_PATH),
        "test_source_map": str(MAP_PATH),
        "test1111_predictions": str(TEST1111_PRED),
        "missing_map": missing,
        "excluded_cam_all_1105_test": excluded_1105,
        "policy": "exclude_old_1105_test; 1105_use_test1111; overall=chengdu_only; classes=6",
        "class_order": CLASS_ORDER,
        "overall_chengdu": scan_best_f1(chengdu_rows),
        "by_source": {},
    }
    for source in CHENGDU_SOURCES:
        src_rows = by_source.get(source) or []
        if not src_rows:
            continue
        report["by_source"][source] = scan_best_f1(src_rows)
        logger.info(
            "source=%s images=%s best=%s",
            source,
            len(src_rows),
            report["by_source"][source]["best_f1"],
        )

    if not TEST1111_PRED.is_file():
        raise FileNotFoundError(TEST1111_PRED)
    test1111_rows = load_rows(TEST1111_PRED)
    report["by_source"]["test-1111"] = scan_best_f1(test1111_rows)
    logger.info(
        "source=test-1111 images=%s best=%s",
        len(test1111_rows),
        report["by_source"]["test-1111"]["best_f1"],
    )

    OUT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    logger.info("wrote %s", OUT_PATH)

    # 分阈值汇总表（与 3.3.19 subset_stats_per_class_thr 同结构）
    per_class_report: dict[str, Any] = {
        "policy": "per_class_independent_best_f1_threshold; exclude_old_1105; 1105=test1111; classes=6",
        "overall_chengdu": report["overall_chengdu"].get("per_class_agg"),
        "by_source": {},
    }
    for scope, block in [("overall_chengdu", report["overall_chengdu"]), *report["by_source"].items()]:
        if scope == "overall_chengdu":
            continue
        agg = (block or {}).get("per_class_agg")
        if agg:
            per_class_report["by_source"][scope] = agg
    # also store chengdu under overall key already
    OUT_PER_CLASS.write_text(
        json.dumps(per_class_report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    logger.info("wrote %s", OUT_PER_CLASS)

    # 共享三类旁注（与 3.3.19 同池对照用，不作主基线）
    shared_report = {
        "policy": "shared3_side_note_vs_v3319; not_primary_baseline",
        "class_order": SHARED3,
        "overall_chengdu": scan_best_f1(chengdu_rows, class_names=SHARED3),
        "by_source": {
            "test-1111": scan_best_f1(test1111_rows, class_names=SHARED3),
        },
    }
    OUT_SHARED3.write_text(
        json.dumps(shared_report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    logger.info("wrote %s", OUT_SHARED3)

    _print_scope("成都四线(六类)", report["overall_chengdu"])
    for scope in [*CHENGDU_SOURCES, "test-1111"]:
        if scope in report["by_source"]:
            _print_scope(scope, report["by_source"][scope])
    _print_scope("成都四线(共享三类旁注)", shared_report["overall_chengdu"])
    _print_scope("test-1111(共享三类旁注)", shared_report["by_source"]["test-1111"])


if __name__ == "__main__":
    main()
