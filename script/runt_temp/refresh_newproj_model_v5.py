#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按 v2 阈值（开胶 0.73→0.50）刷新新项目的 model 框。

- 清空 sample_object（新项目的）后重建
- 同步更新 orig_object_count / base_objects_json
- pre_annos_json（GT 灰虚线）保留不动
"""
import json
import sqlite3
import uuid
from pathlib import Path

DB = "/data/hipp-metric/var/server/metric.sqlite3"
NEW_PROJECT = "2bd77c9b-e3ba-420d-8e90-6291099854df"
PAYLOAD = Path("/tmp/newproj_filtered_v5_gs040.json")
CN = {"GlueSeam":"胶缝","Tackless":"开胶","GlueGap":"崩缺","ClampGlue":"夹胶",
      "GlueResidue":"残胶","Longer":"过长","ResidualTape":"残带"}


def main():
    payload = json.loads(PAYLOAD.read_text(encoding="utf-8"))
    c = sqlite3.connect(DB)
    c.row_factory = sqlite3.Row

    samples = c.execute(
        "SELECT id, external_id FROM sample WHERE project_id=?", (NEW_PROJECT,)
    ).fetchall()
    print(f"samples={len(samples)}")

    # 1) 清空老的 model 对象
    c.execute("BEGIN IMMEDIATE")
    c.execute(
        "DELETE FROM sample_object WHERE sample_id IN (SELECT id FROM sample WHERE project_id=?)",
        (NEW_PROJECT,),
    )
    print(f"deleted old objects")

    n_ins = 0
    by_cls = {}
    for s in samples:
        stem = Path(s["external_id"]).stem
        preds = payload.get(stem, [])
        base = []
        for i, p in enumerate(preds):
            cn = CN[p["label"]]
            box = p["box"]; score = p["score"]
            c.execute(
                "INSERT INTO sample_object (id, sample_id, x1,y1,x2,y2, pred_name, det_conf, cls_conf, "
                "cls_topk_raw_json, review_name, review_x1,review_y1,review_x2,review_y2, verdict, sort_index, source) "
                "VALUES (?,?,?,?,?,?,?, NULL, ?, '[]', ?, ?,?,?,?, 'pending', ?, 'model')",
                (str(uuid.uuid4()), s["id"], box[0], box[1], box[2], box[3], cn, score, cn,
                 box[0], box[1], box[2], box[3], i),
            )
            base.append({"name": cn, "bbox": box, "det_conf": None, "cls_conf": score, "cls_topk_raw": []})
            by_cls[cn] = by_cls.get(cn, 0) + 1
            n_ins += 1
        c.execute(
            "UPDATE sample SET orig_object_count=?, base_objects_json=? WHERE id=?",
            (len(base), json.dumps(base, ensure_ascii=False), s["id"]),
        )
    c.commit()
    print(f"inserted objects={n_ins}")
    print("by class:", by_cls)

    # 校验
    n_total = c.execute(
        "SELECT COUNT(*) FROM sample_object WHERE sample_id IN (SELECT id FROM sample WHERE project_id=?)",
        (NEW_PROJECT,),
    ).fetchone()[0]
    empty = c.execute(
        "SELECT COUNT(*) FROM sample WHERE project_id=? AND orig_object_count=0", (NEW_PROJECT,)
    ).fetchone()[0]
    print(f"check: objects={n_total}  no-box samples={empty}")
    # 那张之前问的图
    r = c.execute(
        "SELECT orig_object_count, base_objects_json FROM sample WHERE project_id=? AND external_id=?",
        (NEW_PROJECT, "2025-11-21 18_58_36.445_WD000621764A1008_1_1_6.jpg"),
    ).fetchone()
    print("目标图 orig=", r[0], "base=", r[1][:300])
    c.close()


if __name__ == "__main__":
    main()
