#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""比对 10 张 metric 样本：库里已有 model 框 vs v3.3.21 重推 @0.5。"""
import json
from pathlib import Path

ROOT = Path("/Users/shunyaoyin/Documents/ai-company/scanly/script/runt_temp")
CN2EN = {
    "胶缝": "GlueSeam",
    "开胶": "Tackless",
    "崩缺": "GlueGap",
    "夹胶": "ClampGlue",
    "残胶": "GlueResidue",
    "过长": "Longer",
    "残带": "ResidualTape",
}


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    aa = (a[2] - a[0]) * (a[3] - a[1])
    bb = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (aa + bb - inter)


def main():
    samples = json.loads((ROOT / "metric_sample10.json").read_text())
    preds = {}
    for line in (ROOT / "metric_sample10_pred.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            stem = Path(r.get("file_name") or r.get("stem")).stem
            preds[stem] = r.get("predictions") or []

    n_obj = n_match = 0
    max_iou_gap = 0.0
    max_score_gap = 0.0
    print(f"{'image':<52} {'cls':<12} {'conf_db':>8} {'conf_pred':>9} {'iou':>6}")
    for s in samples:
        stem = Path(s["external_id"]).stem
        plist = preds.get(stem) or []
        for o in s["objects"]:
            if o.get("source") != "model" or not o.get("pred_name"):
                continue
            n_obj += 1
            want = CN2EN.get(o["pred_name"])
            box = [o["x1"], o["y1"], o["x2"], o["y2"]]
            best = None
            for p in plist:
                if p["label"] != want:
                    continue
                v = iou(box, [float(x) for x in p["box"]])
                if best is None or v > best[0]:
                    best = (v, float(p["score"]))
            if best is None:
                print(f"{s['external_id']:<52} {want:<12} {o['cls_conf']:>8} {'MISS':>9} {'-':>6}")
                continue
            v, sc = best
            flag = ""
            if v >= 0.9 and abs(sc - o["cls_conf"]) < 0.02:
                n_match += 1
                flag = "OK"
            else:
                flag = "DIFF"
            max_iou_gap = max(max_iou_gap, 1 - v)
            max_score_gap = max(max_score_gap, abs(sc - o["cls_conf"]))
            print(f"{s['external_id']:<52} {want:<12} {o['cls_conf']:>8} {sc:>9.4f} {v:>6.3f} {flag}")

    print(f"\nmodel objects={n_obj} exact_match(iou>=0.9 & dscore<0.02)={n_match}")
    print(f"max_score_gap={max_score_gap:.4f}  max(1-iou)={max_iou_gap:.3f}")

    glue = [
        (Path(r.get("file_name")).stem, p)
        for r in [
            json.loads(l)
            for l in (ROOT / "metric_sample10_pred.jsonl").read_text().splitlines()
            if l.strip()
        ]
        for p in (r.get("predictions") or [])
        if p["label"] == "GlueSeam"
    ]
    print(f"\nGlueSeam predictions @0.5 in sample: {len(glue)}")
    for stem, p in glue:
        print(f"  {stem:<52} conf={p['score']:.4f} box={[round(float(x)) for x in p['box']]}")


if __name__ == "__main__":
    main()
