#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""恢复 40 张待审核样本中被前一轮人工复核删掉的预标注框（source='pre_anno'）。

- 对比首份备份（metric.bak-before-glue05-20261130T110115Z）与重建前备份的 pre_anno 行
- 缺失行按首份备份原样插回（含 review 字段/sort_index），并重建 base 快照与 orig_object_count
"""
import json
import sqlite3
from pathlib import Path

VAR = Path("/data/hipp-metric/var/server")
DB = VAR / "metric.sqlite3"
FIRST_BAK = VAR / "metric.bak-before-glue05-20261130T110115Z.sqlite3"
PAYLOAD = Path("/tmp/metric_glue05_update_payload.json")
PROJECT_ID = "27b5e8b8-dff1-403f-b0a3-3807034113b8"


def main():
    payload = json.loads(PAYLOAD.read_text(encoding="utf-8"))
    ids = [p["sample_id"] for p in payload]
    q = ",".join("?" * len(ids))
    first = sqlite3.connect(str(FIRST_BAK))
    first.row_factory = sqlite3.Row
    rows = first.execute(
        f"SELECT * FROM sample_object WHERE source='pre_anno' AND sample_id IN ({q})",
        ids,
    ).fetchall()
    first.close()
    first_by_id = {r["id"]: r for r in rows}
    print("pre_anno in first backup:", len(first_by_id))

    conn = sqlite3.connect(str(DB))
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("BEGIN IMMEDIATE")
        cur_ids = {
            r[0]
            for r in conn.execute(
                f"SELECT id FROM sample_object WHERE source='pre_anno' AND sample_id IN ({q})",
                ids,
            )
        }
        missing = [rid for rid in first_by_id if rid not in cur_ids]
        print("missing pre_anno rows:", len(missing))
        affected = set()
        for rid in missing:
            r = first_by_id[rid]
            print(
                "  restore",
                r["sample_id"],
                [r["x1"], r["y1"], r["x2"], r["y2"]],
                r["review_name"],
                r["verdict"],
            )
            conn.execute(
                """
                INSERT INTO sample_object
                (id, sample_id, x1, y1, x2, y2, pred_name, det_conf, cls_conf,
                 cls_topk_raw_json, review_name, review_x1, review_y1, review_x2, review_y2,
                 verdict, sort_index, source)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pre_anno')
                """,
                (
                    r["id"],
                    r["sample_id"],
                    r["x1"],
                    r["y1"],
                    r["x2"],
                    r["y2"],
                    r["pred_name"],
                    r["det_conf"],
                    r["cls_conf"],
                    r["cls_topk_raw_json"],
                    r["review_name"],
                    r["review_x1"],
                    r["review_y1"],
                    r["review_x2"],
                    r["review_y2"],
                    r["verdict"],
                    r["sort_index"],
                ),
            )
            affected.add(r["sample_id"])

        for sid in affected:
            objs = conn.execute(
                "SELECT * FROM sample_object WHERE sample_id=? "
                "ORDER BY CASE source WHEN 'pre_anno' THEN 0 ELSE 1 END, sort_index, id",
                (sid,),
            ).fetchall()
            base = []
            for o in objs:
                try:
                    topk = json.loads(o["cls_topk_raw_json"] or "[]")
                except json.JSONDecodeError:
                    topk = []
                base.append(
                    {
                        "name": o["pred_name"] or "",
                        "bbox": [o["x1"], o["y1"], o["x2"], o["y2"]],
                        "det_conf": o["det_conf"],
                        "cls_conf": o["cls_conf"],
                        "cls_topk_raw": topk,
                    }
                )
            conn.execute(
                "UPDATE sample SET orig_object_count=?, base_objects_json=? WHERE id=?",
                (len(base), json.dumps(base, ensure_ascii=False), sid),
            )
        conn.commit()
        print("restored:", len(missing), "samples touched:", len(affected))

        n = conn.execute(
            f"SELECT COUNT(*) FROM sample_object WHERE source='pre_anno' AND sample_id IN ({q})",
            ids,
        ).fetchone()[0]
        m = conn.execute(
            f"SELECT COUNT(*) FROM sample_object WHERE source='model' AND sample_id IN ({q})",
            ids,
        ).fetchone()[0]
        print("now pre_anno:", n, "model:", m)
        st = conn.execute(
            "SELECT review_status, COUNT(*) FROM sample WHERE project_id=? GROUP BY review_status",
            (PROJECT_ID,),
        ).fetchall()
        print("status dist:", {r[0]: r[1] for r in st})
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


if __name__ == "__main__":
    main()
