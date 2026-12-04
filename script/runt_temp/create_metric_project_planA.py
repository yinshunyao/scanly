#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""新建 metric 评估项目：复用旧项目 789 张图地址，按方案A逐类最优阈值写入推理框。

- 旧项目 27b5e8b8...「封边缺陷检测（scanly / 4090）」789 张，读 image_url 复用（OSS 预签名未过期）
- 新项目独立 id，sample 整批复制（external_id/image_url 原样），不复制任何对象/审核状态
- sample_object 只写 /tmp/newproj_filtered_A.json 里按方案A阈值筛出的框，verdict=pending, source=model
- pre_annos_json 不动（新项目给 '[]'，避免旧预标注浮层干扰纯模型审核）

用法：python3 create_metric_project_planA.py [--apply]   （默认干跑只打印）
"""
import json
import shutil
import sqlite3
import sys
import time
import uuid
from pathlib import Path

DB = Path("/data/hipp-metric/var/server/metric.sqlite3")
OLD_PROJECT = "27b5e8b8-dff1-403f-b0a3-3807034113b8"
PAYLOAD = Path("/tmp/newproj_filtered_A.json")
NEW_NAME = "封边缺陷检测 v3.3.21 全池逐类最优阈值（0.47胶缝）"
NEW_OWNER = "ops:admin"
APPLY = "--apply" in sys.argv

CN = {
    "GlueSeam": "胶缝", "Tackless": "开胶", "GlueGap": "崩缺", "ClampGlue": "夹胶",
    "GlueResidue": "残胶", "Longer": "过长", "ResidualTape": "残带",
}


def main():
    payload = json.loads(PAYLOAD.read_text(encoding="utf-8"))
    conn = sqlite3.connect(str(DB))
    conn.row_factory = sqlite3.Row
    try:
        old_samples = conn.execute(
            "SELECT id, external_id, image_url, image_relpath FROM sample WHERE project_id=?",
            (OLD_PROJECT,),
        ).fetchall()
        print(f"旧项目样本={len(old_samples)}")

        # 校验 payload 覆盖
        missing = [r["external_id"] for r in old_samples
                   if Path(r["external_id"]).stem not in payload]
        print(f"payload 缺图={len(missing)}  无图URL数={sum(1 for r in old_samples if not r['image_url'])}")
        if missing:
            print("缺失示例:", missing[:5]); raise SystemExit("payload 与样本不匹配，终止")

        # 预估写入
        n_obj = sum(len(v) for v in payload.values())
        print(f"待写入样本={len(old_samples)}  待写入对象={n_obj}")
        by_cls = {}
        for v in payload.values():
            for p in v:
                by_cls[CN[p["label"]]] = by_cls.get(CN[p["label"]], 0) + 1
        print("by class:", by_cls)

        if not APPLY:
            print("DRY-RUN 完成（未建项目/未写库）。加 --apply 执行。")
            return

        ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        bak = DB.with_name(f"metric.bak-before-newproj-{ts}.sqlite3")
        shutil.copy2(DB, bak)
        print("backup:", bak, bak.stat().st_size)

        new_id = str(uuid.uuid4())
        token = uuid.uuid4().hex
        now = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        conn.execute("BEGIN IMMEDIATE")
        # 列: id, owner_phone, name, task_type, labels_json, ingest_token, status, created_at, share_token
        conn.execute(
            "INSERT INTO eval_project "
            "(id, owner_phone, name, task_type, labels_json, ingest_token, status, created_at, share_token) "
            "VALUES (?, ?, ?, ?, '[]', ?, 'active', ?, '')",
            (new_id, NEW_OWNER, NEW_NAME, "detect_cls", token, now),
        )
        n_ins_obj = 0
        ins_cls = {}
        for r in old_samples:
            sid = str(uuid.uuid4())
            preds = payload[Path(r["external_id"]).stem]
            base = []
            for i, p in enumerate(preds):
                cn = CN[p["label"]]
                box = p["box"]; score = p["score"]
                # 列18: id,sample_id,x1,y1,x2,y2,pred_name, det_conf=NULL, cls_conf,
                #       cls_topk='[]', review_name, review_x1,y1,x2,y2, verdict='pending', sort_index, source='model'
                conn.execute(
                    "INSERT INTO sample_object (id, sample_id, x1, y1, x2, y2, pred_name, det_conf, cls_conf, "
                    "cls_topk_raw_json, review_name, review_x1, review_y1, review_x2, review_y2, verdict, sort_index, source) "
                    "VALUES (?,?,?,?,?,?,?, NULL, ?, '[]', ?, ?,?,?,?, 'pending', ?, 'model')",
                    (str(uuid.uuid4()), sid, box[0], box[1], box[2], box[3], cn, score, cn,
                     box[0], box[1], box[2], box[3], i),
                )
                base.append({"name": cn, "bbox": box, "det_conf": None, "cls_conf": score, "cls_topk_raw": []})
                ins_cls[cn] = ins_cls.get(cn, 0) + 1
                n_ins_obj += 1
            conn.execute(
                "INSERT INTO sample (id, project_id, external_id, image_url, image_relpath, review_status, created_at, "
                "orig_object_count, pre_annos_json, base_objects_json, deleted_objects_json) "
                "VALUES (?,?,?,?,?, 'pending', ?, ?, '[]', ?, '[]')",
                (sid, new_id, r["external_id"], r["image_url"], r["image_relpath"], now, len(base),
                 json.dumps(base, ensure_ascii=False)),
            )
        conn.commit()
        print(f"APPLIED 新项目={new_id}  样本={len(old_samples)}  对象={n_ins_obj}")
        print("inserted by class:", ins_cls)

        # 校验
        st = conn.execute("SELECT review_status, COUNT(*) FROM sample WHERE project_id=? GROUP BY review_status", (new_id,)).fetchall()
        print("status dist:", {r[0]: r[1] for r in st})
        bad = 0
        for s in conn.execute("SELECT id, orig_object_count, base_objects_json FROM sample WHERE project_id=?", (new_id,)):
            n = conn.execute("SELECT COUNT(*) FROM sample_object WHERE sample_id=?", (s["id"],)).fetchone()[0]
            if not (n == len(json.loads(s["base_objects_json"] or "[]")) == s["orig_object_count"]):
                bad += 1
        print("一致性 mismatches:", bad)
        print(f"新项目名: {NEW_NAME}")
    except Exception:
        conn.rollback(); raise
    finally:
        conn.close()


if __name__ == "__main__":
    main()
