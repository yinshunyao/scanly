#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""预标注含胶缝的 162 张样本整图重建：清空全部推理/审核对象，写入 v3.3.21 @0.5 全类别推理结果。

- 目标：pre_annos_json 中 name == '胶缝' 的样本（预标注浮层原样保留，不动）
- 清除每张样本全部 sample_object（含旧模型框、人工框、预标注复制副本）
- 按 /tmp/metric789_pred_conf05.jsonl 写入全类别模型框，verdict=pending
- base_objects_json = 新模型框快照；orig_object_count 同步；deleted_objects_json 清空
- review_status 置回 pending

用法：python3 /tmp/rebuild_metric_preanno162.py [--apply]   （默认干跑只打印）
"""
import json
import shutil
import sqlite3
import sys
import time
import uuid
from pathlib import Path

DB = Path("/data/hipp-metric/var/server/metric.sqlite3")
PAYLOAD40 = Path("/tmp/metric_glue05_update_payload.json")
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
APPLY = "--apply" in sys.argv


def load_preds():
    by_stem = {}
    for line in PRED.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        stem = Path(r.get("file_name") or r.get("stem")).stem
        by_stem[stem] = r.get("predictions") or []
    return by_stem


def target_ids(conn):
    rows = conn.execute(
        "SELECT id, external_id, pre_annos_json FROM sample WHERE project_id=?",
        (PROJECT_ID,),
    ).fetchall()
    ids = []
    for r in rows:
        try:
            pre = json.loads(r["pre_annos_json"] or "[]")
        except json.JSONDecodeError:
            continue
        if not isinstance(pre, list):
            continue
        if any(isinstance(it, dict) and str(it.get("name") or "").strip() == "胶缝" for it in pre):
            ids.append((r["id"], r["external_id"]))
    return ids


def main():
    preds_by_stem = load_preds()
    conn = sqlite3.connect(str(DB))
    conn.row_factory = sqlite3.Row
    try:
        targets = target_ids(conn)
        n_total = conn.execute(
            "SELECT COUNT(*) FROM sample WHERE project_id=?", (PROJECT_ID,)
        ).fetchone()[0]

        missing = [ext for _, ext in targets if Path(ext).stem not in preds_by_stem]
        old_objs = 0
        n_pred = 0
        by_cls = {}
        zero_pred = 0
        for sid, ext in targets:
            old_objs += conn.execute(
                "SELECT COUNT(*) FROM sample_object WHERE sample_id=?", (sid,)
            ).fetchone()[0]
            preds = preds_by_stem.get(Path(ext).stem, [])
            if not preds:
                zero_pred += 1
            for p in preds:
                cn = CN.get(p["label"])
                if cn is None:
                    raise RuntimeError(f"未知类别: {p['label']}")
                by_cls[cn] = by_cls.get(cn, 0) + 1
                n_pred += 1

        ids40 = set()
        if PAYLOAD40.exists():
            ids40 = {p["sample_id"] for p in json.loads(PAYLOAD40.read_text(encoding="utf-8"))}
        overlap40 = sum(1 for sid, _ in targets if sid in ids40)

        print(f"project samples={n_total}  targets(预标注含胶缝)={len(targets)}")
        print(f"target 内现有对象={old_objs}  待写入模型框={n_pred}  无预测样本={zero_pred}")
        print("待写入 by class:", by_cls)
        print(f"与上次 40 张重叠={overlap40}  预测文件缺失样本={len(missing)}")
        if missing:
            print("缺失示例:", missing[:5])
            raise SystemExit("预测文件与目标样本不匹配，终止")

        if not APPLY:
            print("DRY-RUN 完成（未写库）。加 --apply 执行。")
            return

        ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        bak = DB.with_name(f"metric.bak-before-preanno162-{ts}.sqlite3")
        shutil.copy2(DB, bak)
        print("backup:", bak, bak.stat().st_size)

        conn.execute("BEGIN IMMEDIATE")
        pre_before = {
            sid: conn.execute(
                "SELECT pre_annos_json FROM sample WHERE id=?", (sid,)
            ).fetchone()[0]
            for sid, _ in targets
        }
        del_cnt = 0
        n_model = 0
        ins_by_cls = {}
        for sid, ext in targets:
            preds = preds_by_stem[Path(ext).stem]
            cur = conn.execute("DELETE FROM sample_object WHERE sample_id=?", (sid,))
            del_cnt += cur.rowcount
            base = []
            for i, p in enumerate(preds):
                cn = CN[p["label"]]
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
                        i,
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
                ins_by_cls[cn] = ins_by_cls.get(cn, 0) + 1
                n_model += 1
            conn.execute(
                "UPDATE sample SET review_status='pending', orig_object_count=?, "
                "base_objects_json=?, deleted_objects_json='[]' WHERE id=?",
                (len(base), json.dumps(base, ensure_ascii=False), sid),
            )
        conn.commit()
        print(f"APPLIED samples={len(targets)} deleted_objects={del_cnt} inserted_model={n_model}")
        print("inserted by class:", ins_by_cls)

        changed = 0
        for sid, _ in targets:
            now = conn.execute(
                "SELECT pre_annos_json FROM sample WHERE id=?", (sid,)
            ).fetchone()[0]
            if now != pre_before[sid]:
                changed += 1
        print("pre_annos_json changed samples:", changed)

        bad = 0
        for s in conn.execute(
            "SELECT id, orig_object_count, base_objects_json FROM sample WHERE project_id=?",
            (PROJECT_ID,),
        ):
            n = conn.execute(
                "SELECT COUNT(*) FROM sample_object WHERE sample_id=?", (s["id"],)
            ).fetchone()[0]
            if not (n == len(json.loads(s["base_objects_json"] or "[]")) == s["orig_object_count"]):
                bad += 1
        print("consistency mismatches:", bad)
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
