#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""One-shot YOLO test eval for scanly v3.3.12 (5080).

Writes Ultralytics test metrics, predictions.jsonl (conf>=0.01),
predictions_conf0.5.jsonl, f1_scan.json under ROOT/eval_test.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from ultralytics import YOLO

ROOT = Path("/data/samples/output/v3.3.12")
MODEL = ROOT / "yolo11l_auto/weights/best.pt"
DATA_YAML = ROOT / "data.yaml"
OUT = ROOT / "eval_test"
NAMES = ["GlueSeam", "Tackless", "GlueGap"]
IMGSZ = 1024
IOU_MATCH = 0.5
WRITE_CONF = 0.01
REF_CONF = 0.5


def iou_xyxy(a, b) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    den = aa + bb - inter
    return inter / den if den > 0 else 0.0


def load_yolo_labels(lbl_path: Path, wh: tuple[int, int]) -> list[dict]:
    w, h = wh
    if not lbl_path.is_file():
        return []
    gts: list[dict] = []
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cid = int(float(parts[0]))
        cx, cy, bw, bh = map(float, parts[1:5])
        x1 = (cx - bw / 2.0) * w
        y1 = (cy - bh / 2.0) * h
        x2 = (cx + bw / 2.0) * w
        y2 = (cy + bh / 2.0) * h
        gts.append(
            {
                "label": NAMES[cid] if 0 <= cid < len(NAMES) else str(cid),
                "box": [x1, y1, x2, y2],
            }
        )
    return gts


def match_preds(preds: list[dict], gts: list[dict], iou_thr: float) -> None:
    preds_sorted = sorted(preds, key=lambda p: -float(p["score"]))
    used: set[int] = set()
    for p in preds_sorted:
        best_i, best_iou = None, 0.0
        for i, g in enumerate(gts):
            if i in used or g["label"] != p["label"]:
                continue
            v = iou_xyxy(p["box"], g["box"])
            if v > best_iou:
                best_iou, best_i = v, i
        if best_i is not None and best_iou >= iou_thr:
            p["match"] = True
            p["iou"] = round(best_iou, 4)
            gts[best_i]["match"] = True
            used.add(best_i)
        else:
            p["match"] = False
            p["iou"] = round(best_iou, 4) if best_i is not None else 0.0
    for g in gts:
        g.setdefault("match", False)


def eval_at_threshold(rows: list[dict], thr: float) -> dict:
    tp = fp = fn = 0
    per = {n: {"tp": 0, "fp": 0, "fn": 0} for n in NAMES}
    images_with_gt = 0
    images_hit = 0
    for row in rows:
        gts = row["ground_truth"]
        preds = [p for p in row["predictions"] if float(p["score"]) >= thr]
        if gts:
            images_with_gt += 1
        # rematch at threshold
        gts2 = [{"label": g["label"], "box": g["box"]} for g in gts]
        preds2 = [{"label": p["label"], "box": p["box"], "score": p["score"]} for p in preds]
        match_preds(preds2, gts2, IOU_MATCH)
        hit = False
        for p in preds2:
            if p["match"]:
                tp += 1
                per[p["label"]]["tp"] += 1
                hit = True
            else:
                fp += 1
                per[p["label"]]["fp"] += 1
        for g in gts2:
            if not g.get("match"):
                fn += 1
                per[g["label"]]["fn"] += 1
        if gts and hit:
            images_hit += 1
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "threshold": round(thr, 2),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "images_with_gt": images_with_gt,
        "images_hit": images_hit,
        "per_class": per,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    OUT.mkdir(parents=True, exist_ok=True)
    assert MODEL.is_file(), MODEL
    assert DATA_YAML.is_file(), DATA_YAML

    model = YOLO(str(MODEL))
    logging.info("val test split model=%s", MODEL)
    metrics = model.val(
        data=str(DATA_YAML),
        split="test",
        imgsz=IMGSZ,
        conf=0.001,
        iou=0.7,
        device=0,
        plots=True,
        project=str(OUT),
        name="yolo_test",
        exist_ok=True,
    )
    results = getattr(metrics, "results_dict", {}) or {}
    box = getattr(metrics, "box", None)
    per_class = {}
    if box is not None and hasattr(box, "maps"):
        maps = list(box.maps)
        for i, name in enumerate(NAMES):
            if i < len(maps):
                per_class[name] = float(maps[i])
    test_metrics = {
        "model": str(MODEL),
        "data": str(DATA_YAML),
        "split": "test",
        "imgsz": IMGSZ,
        "results": {str(k): float(v) if hasattr(v, "item") else v for k, v in results.items()},
        "map50": float(results.get("metrics/mAP50(B)", results.get("mAP50", 0.0)) or 0.0),
        "map50_95": float(results.get("metrics/mAP50-95(B)", results.get("mAP50-95", 0.0)) or 0.0),
        "per_class_map50_95": per_class,
    }
    (OUT / "test_metrics.json").write_text(
        json.dumps(test_metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    logging.info("test_metrics %s", json.dumps(test_metrics, ensure_ascii=False))

    img_dir = ROOT / "images" / "test"
    lbl_dir = ROOT / "labels" / "test"
    paths = sorted(
        [
            p
            for p in img_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        ]
    )
    logging.info("predict %d images conf>=%.2f", len(paths), WRITE_CONF)
    rows: list[dict] = []
    rows_05: list[dict] = []
    for i, img_path in enumerate(paths, 1):
        pred = model.predict(
            source=str(img_path),
            imgsz=IMGSZ,
            conf=WRITE_CONF,
            iou=0.7,
            device=0,
            verbose=False,
        )[0]
        h, w = pred.orig_shape
        gts = load_yolo_labels(lbl_dir / f"{img_path.stem}.txt", (w, h))
        preds: list[dict] = []
        if pred.boxes is not None and len(pred.boxes):
            xyxy = pred.boxes.xyxy.cpu().tolist()
            confs = pred.boxes.conf.cpu().tolist()
            clss = pred.boxes.cls.cpu().tolist()
            for box, score, cid in zip(xyxy, confs, clss):
                cid_i = int(cid)
                preds.append(
                    {
                        "label": NAMES[cid_i] if 0 <= cid_i < len(NAMES) else str(cid_i),
                        "score": float(score),
                        "box": [float(x) for x in box],
                    }
                )
        gts_m = [{"label": g["label"], "box": g["box"]} for g in gts]
        preds_m = [dict(p) for p in preds]
        match_preds(preds_m, gts_m, IOU_MATCH)
        row = {
            "file_name": img_path.name,
            "width": int(w),
            "height": int(h),
            "predictions": preds_m,
            "ground_truth": gts_m,
        }
        rows.append(row)
        preds_05 = [p for p in preds if float(p["score"]) >= REF_CONF]
        gts_05 = [{"label": g["label"], "box": g["box"]} for g in gts]
        preds_05m = [dict(p) for p in preds_05]
        match_preds(preds_05m, gts_05, IOU_MATCH)
        rows_05.append(
            {
                "file_name": img_path.name,
                "width": int(w),
                "height": int(h),
                "predictions": preds_05m,
                "ground_truth": gts_05,
            }
        )
        if i % 20 == 0 or i == len(paths):
            logging.info("predict %d/%d", i, len(paths))

    pred_path = OUT / "predictions.jsonl"
    with pred_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (OUT / "predictions_conf0.5.jsonl").open("w", encoding="utf-8") as f:
        for row in rows_05:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary_05 = eval_at_threshold(rows, REF_CONF)
    (OUT / "vis_summary.json").write_text(
        json.dumps(summary_05, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    curve = []
    best = None
    for k in range(1, 100):
        thr = k / 100.0
        st = eval_at_threshold(rows, thr)
        curve.append(st)
        if best is None or st["f1"] > best["f1"] or (
            st["f1"] == best["f1"] and st["threshold"] < best["threshold"]
        ):
            best = st
    f1_scan = {"write_conf": WRITE_CONF, "best_f1": best, "curve_selected": curve}
    (OUT / "f1_scan.json").write_text(
        json.dumps(f1_scan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    logging.info("BEST %s", json.dumps(best, ensure_ascii=False))
    logging.info("DONE out=%s", OUT)


if __name__ == "__main__":
    main()
