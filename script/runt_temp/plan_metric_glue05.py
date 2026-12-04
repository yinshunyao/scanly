#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""预演：v3.3.21 @0.5 胶缝新增框 vs 生产库现有胶缝框去重。"""
import json
from pathlib import Path

ROOT = Path("/Users/shunyaoyin/Documents/ai-company/scanly/script/runt_temp")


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
    dump = json.loads((ROOT / "metric_prod_dump.json").read_text())
    samples = {s["id"]: s for s in dump["samples"]}
    stem2sid = {}
    for s in dump["samples"]:
        stem2sid[Path(s["external_id"]).stem] = s["id"]
    objs_by_sample = {}
    for o in dump["objects"]:
        objs_by_sample.setdefault(o["sample_id"], []).append(o)

    preds = {}
    for line in (ROOT / "metric789_pred_conf05.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        stem = Path(r.get("file_name") or r.get("stem")).stem
        seam = [
            p
            for p in (r.get("predictions") or [])
            if p["label"] == "GlueSeam" and float(p["score"]) >= 0.5
        ]
        if seam:
            preds[stem] = seam

    print("stems with GlueSeam@0.5:", len(preds), "boxes:", sum(len(v) for v in preds.values()))

    unmatched = [s for s in preds if s not in stem2sid]
    print("unmatched stems:", len(unmatched), unmatched[:3])

    payload = []
    n_add = n_dedupe = 0
    add_scores = []
    affected_status = {}
    for stem, seams in preds.items():
        sid = stem2sid.get(stem)
        if not sid:
            continue
        existing = objs_by_sample.get(sid, [])
        seam_objs = [o for o in existing if o["review_name"] == "胶缝"]
        add = []
        for p in seams:
            box = [float(x) for x in p["box"]]
            dup = any(
                iou(box, [o["x1"], o["y1"], o["x2"], o["y2"]]) >= 0.5 for o in seam_objs
            )
            if dup:
                n_dedupe += 1
            else:
                add.append(
                    {
                        "x1": round(box[0], 1),
                        "y1": round(box[1], 1),
                        "x2": round(box[2], 1),
                        "y2": round(box[3], 1),
                        "score": round(float(p["score"]), 4),
                    }
                )
        if add:
            n_add += len(add)
            add_scores.extend(b["score"] for b in add)
            st = samples[sid]["review_status"]
            affected_status[st] = affected_status.get(st, 0) + 1
            payload.append(
                {
                    "sample_id": sid,
                    "external_id": samples[sid]["external_id"],
                    "new_boxes": add,
                }
            )

    print("boxes added:", n_add, "deduped vs existing seam:", n_dedupe)
    print("samples to update:", len(payload), "status dist:", affected_status)
    if add_scores:
        add_scores.sort()
        n = len(add_scores)
        print(
            "score min/med/max:",
            add_scores[0],
            add_scores[n // 2],
            add_scores[-1],
        )
        bins = {"[0.5,0.6)": 0, "[0.6,0.7)": 0, "[0.7,0.76)": 0, "[0.76,+)": 0}
        for s in add_scores:
            if s < 0.6:
                bins["[0.5,0.6)"] += 1
            elif s < 0.7:
                bins["[0.6,0.7)"] += 1
            elif s < 0.76:
                bins["[0.7,0.76)"] += 1
            else:
                bins["[0.76,+)"] += 1
        print("new box score bins:", bins)

    (ROOT / "metric_glue05_update_payload.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1) + "\n"
    )
    print("payload ->", ROOT / "metric_glue05_update_payload.json")


if __name__ == "__main__":
    main()
