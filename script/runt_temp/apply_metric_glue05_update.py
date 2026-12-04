#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生产 metric 库更新：追加 @0.5 新增胶缝框，相关样本置为待审核。

- 输入：/tmp/metric_glue05_update_payload.json（本地预演生成）
- 备份：var/server/metric.bak-before-glue05-<ts>.sqlite3
- 事务内二次去重（IoU>=0.5 vs 现库 review_name='胶缝'），重复执行不会重复插入
"""
import json
import shutil
import sqlite3
import time
import uuid
from pathlib import Path

DB = Path("/data/hipp-metric/var/server/metric.sqlite3")
PAYLOAD = Path("/tmp/metric_glue05_update_payload.json")
PROJECT_ID = "27b5e8b8-dff1-403f-b0a3-3807034113b8"
SEAM = "胶缝"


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
    payload = json.loads(PAYLOAD.read_text(encoding="utf-8"))
    ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    bak = DB.with_name(f"metric.bak-before-glue05-{ts}.sqlite3")
    shutil.copy2(DB, bak)
    print("backup:", bak, bak.stat().st_size)

    conn = sqlite3.connect(str(DB))
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("BEGIN IMMEDIATE")
        n_obj = 0
        n_samples = 0
        skipped_dup = 0
        for item in payload:
            sid = item["sample_id"]
            srow = conn.execute(
                "SELECT id, external_id, review_status, orig_object_count, base_objects_json "
                "FROM sample WHERE id=? AND project_id=?",
                (sid, PROJECT_ID),
            ).fetchone()
            if srow is None:
                raise RuntimeError(f"sample 不存在: {sid}")
            if srow["external_id"] != item["external_id"]:
                raise RuntimeError(f"external_id 不一致: {sid}")
            seam_objs = conn.execute(
                "SELECT x1,y1,x2,y2 FROM sample_object WHERE sample_id=? AND review_name=?",
                (sid, SEAM),
            ).fetchall()
            seam_boxes = [[r["x1"], r["y1"], r["x2"], r["y2"]] for r in seam_objs]
            max_sort = conn.execute(
                "SELECT COALESCE(MAX(sort_index), -1) FROM sample_object WHERE sample_id=?",
                (sid,),
            ).fetchone()[0]
            try:
                base = json.loads(srow["base_objects_json"] or "[]")
                if not isinstance(base, list):
                    base = []
            except json.JSONDecodeError:
                base = []
            added = 0
            for b in item["new_boxes"]:
                box = [b["x1"], b["y1"], b["x2"], b["y2"]]
                if any(iou(box, sb) >= 0.5 for sb in seam_boxes):
                    skipped_dup += 1
                    continue
                conn.execute(
                    """
                    INSERT INTO sample_object
                    (id, sample_id, x1, y1, x2, y2, pred_name, det_conf, cls_conf,
                     cls_topk_raw_json, review_name, review_x1, review_y1, review_x2, review_y2,
                     verdict, sort_index, source)
                    VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?, '[]', ?, ?, ?, ?, ?, 'pending', ?, 'model')
                    """,
                    (
                        str(uuid.uuid4()),
                        sid,
                        box[0],
                        box[1],
                        box[2],
                        box[3],
                        SEAM,
                        b["score"],
                        SEAM,
                        box[0],
                        box[1],
                        box[2],
                        box[3],
                        max_sort + 1 + added,
                    ),
                )
                seam_boxes.append(box)
                base.append(
                    {
                        "name": SEAM,
                        "bbox": box,
                        "det_conf": None,
                        "cls_conf": b["score"],
                        "cls_topk_raw": [],
                    }
                )
                added += 1
            if added:
                conn.execute(
                    "UPDATE sample SET review_status='pending', orig_object_count=?, "
                    "base_objects_json=? WHERE id=?",
                    (
                        int(srow["orig_object_count"] or 0) + added,
                        json.dumps(base, ensure_ascii=False),
                        sid,
                    ),
                )
                n_samples += 1
                n_obj += added
        conn.commit()
        print(f"updated samples={n_samples} inserted objects={n_obj} skipped_dup={skipped_dup}")
        stats = conn.execute(
            "SELECT review_status, COUNT(*) FROM sample WHERE project_id=? GROUP BY review_status",
            (PROJECT_ID,),
        ).fetchall()
        print("status dist:", {r[0]: r[1] for r in stats})
        seam_cnt = conn.execute(
            "SELECT COUNT(*) FROM sample_object o JOIN sample s ON s.id=o.sample_id "
            "WHERE s.project_id=? AND o.review_name=?",
            (PROJECT_ID, SEAM),
        ).fetchone()[0]
        print("seam objects total:", seam_cnt)
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


if __name__ == "__main__":
    main()
