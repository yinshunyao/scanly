#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""40 张待审核样本重建：清旧模型/审核结果，按全类别 0.5 重推结果重建模型框。

- 保留 source='pre_anno' 对象原样（含现有 review_name/verdict）
- 删除 source!='pre_anno' 的全部对象（旧模型框、人工加框、上次新增胶缝框）
- 按 /tmp/metric789_pred_conf05.jsonl（v3.3.21 @0.5，全类别）重建模型框，verdict=pending
- base_objects_json = 现存预标注框 + 新模型框；orig_object_count 同步；deleted_objects_json 清空
"""
import json
import shutil
import sqlite3
import time
import uuid
from pathlib import Path

DB = Path("/data/hipp-metric/var/server/metric.sqlite3")
PAYLOAD = Path("/tmp/metric_glue05_update_payload.json")
PRED = Path("/tmp/metric789_pred_conf05.jsonl")
PROJECT_ID = "27b5e8b8-dff1-403f-b0a3-3807034113b8"
CN = {
    "GlueSeam": "胶缝",
    "Tackless": "开胶",
    "GlueGap": "崩缺",
    "ClampGlue": "夹胶",
    "GlueResidue": "残胶",
    "Longer": "过长",
    "ResidualTape": "残带",
}


def main():
    payload = json.loads(PAYLOAD.read_text(encoding="utf-8"))
    ids40 = {p["sample_id"] for p in payload}
    assert len(ids40) == 40, len(ids40)

    preds_by_stem = {}
    for line in PRED.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        stem = Path(r.get("file_name") or r.get("stem")).stem
        preds_by_stem[stem] = r.get("predictions") or []

    ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    bak = DB.with_name(f"metric.bak-before-glue05-rebuild-{ts}.sqlite3")
    shutil.copy2(DB, bak)
    print("backup:", bak, bak.stat().st_size)

    conn = sqlite3.connect(str(DB))
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("BEGIN IMMEDIATE")
        n_model = 0
        n_pre = 0
        del_cnt = 0
        by_cls = {}
        unmatched = []
        for item in payload:
            sid = item["sample_id"]
            srow = conn.execute(
                "SELECT id, external_id, review_status FROM sample WHERE id=? AND project_id=?",
                (sid, PROJECT_ID),
            ).fetchone()
            if srow is None:
                raise RuntimeError(f"sample 不存在: {sid}")
            stem = Path(srow["external_id"]).stem
            preds = preds_by_stem.get(stem)
            if preds is None:
                unmatched.append(srow["external_id"])
                preds = []

            pre_rows = conn.execute(
                "SELECT x1,y1,x2,y2,pred_name,det_conf,cls_conf,cls_topk_raw_json "
                "FROM sample_object WHERE sample_id=? AND source='pre_anno' "
                "ORDER BY sort_index, id",
                (sid,),
            ).fetchall()
            max_sort = conn.execute(
                "SELECT COALESCE(MAX(sort_index), -1) FROM sample_object "
                "WHERE sample_id=? AND source='pre_anno'",
                (sid,),
            ).fetchone()[0]

            cur = conn.execute(
                "DELETE FROM sample_object WHERE sample_id=? AND source!='pre_anno'",
                (sid,),
            )
            del_cnt += cur.rowcount

            base = []
            for r in pre_rows:
                try:
                    topk = json.loads(r["cls_topk_raw_json"] or "[]")
                except json.JSONDecodeError:
                    topk = []
                base.append(
                    {
                        "name": r["pred_name"] or "",
                        "bbox": [r["x1"], r["y1"], r["x2"], r["y2"]],
                        "det_conf": r["det_conf"],
                        "cls_conf": r["cls_conf"],
                        "cls_topk_raw": topk,
                    }
                )
                n_pre += 1

            for i, p in enumerate(preds):
                cn = CN.get(p["label"])
                if cn is None:
                    raise RuntimeError(f"未知类别: {p['label']}")
                box = [round(float(x), 1) for x in p["box"]]
                score = round(float(p["score"]), 4)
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
                        cn,
                        score,
                        cn,
                        box[0],
                        box[1],
                        box[2],
                        box[3],
                        max_sort + 1 + i,
                    ),
                )
                base.append(
                    {
                        "name": cn,
                        "bbox": box,
                        "det_conf": None,
                        "cls_conf": score,
                        "cls_topk_raw": [],
                    }
                )
                by_cls[cn] = by_cls.get(cn, 0) + 1
                n_model += 1

            conn.execute(
                "UPDATE sample SET review_status='pending', orig_object_count=?, "
                "base_objects_json=?, deleted_objects_json='[]' WHERE id=?",
                (len(base), json.dumps(base, ensure_ascii=False), sid),
            )
        conn.commit()
        print(f"samples={len(payload)} deleted_old_objects={del_cnt} "
              f"kept_pre_anno={n_pre} inserted_model={n_model}")
        print("inserted by class:", by_cls)
        if unmatched:
            print("WARN 无预测样本:", unmatched)

        rows = conn.execute(
            """
            SELECT o.source, COUNT(*) FROM sample_object o JOIN sample s ON s.id=o.sample_id
            WHERE s.project_id=? AND s.review_status='pending'
            GROUP BY o.source
            """,
            (PROJECT_ID,),
        ).fetchall()
        print("pending samples objects by source:", {r[0]: r[1] for r in rows})
        stats = conn.execute(
            "SELECT review_status, COUNT(*) FROM sample WHERE project_id=? GROUP BY review_status",
            (PROJECT_ID,),
        ).fetchall()
        print("status dist:", {r[0]: r[1] for r in stats})
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


if __name__ == "__main__":
    main()
