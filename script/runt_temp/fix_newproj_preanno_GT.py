#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把新项目 pre_annos_json 改回正确含义：GT 测试集人工标注（灰虚线）。

之前错误地把模型框（实线）镜像进了 pre_annos_json。现在：
- pre_annos_json = GT 人工标注（审核浮层灰虚线展示）
- sample_object  = 模型推理框（审核浮层实线展示），保持不变
"""
import json
import sqlite3
from pathlib import Path

DB = "/data/hipp-metric/var/server/metric.sqlite3"
NEW_PROJECT = "2bd77c9b-e3ba-420d-8e90-6291099854df"
PAYLOAD = Path("/tmp/newproj_preanno_GT.json")


def main():
    gt_map = json.loads(PAYLOAD.read_text(encoding="utf-8"))
    c = sqlite3.connect(DB)
    c.row_factory = sqlite3.Row
    samples = c.execute(
        "SELECT id, external_id FROM sample WHERE project_id=?", (NEW_PROJECT,)
    ).fetchall()

    upd = 0
    n_box = 0
    miss = []
    for s in samples:
        stem = Path(s["external_id"]).stem
        gts = gt_map.get(stem)
        if gts is None:
            miss.append(s["external_id"])
            continue
        c.execute(
            "UPDATE sample SET pre_annos_json=? WHERE id=?",
            (json.dumps(gts, ensure_ascii=False), s["id"]),
        )
        upd += 1
        n_box += len(gts)
    c.commit()
    print(f"updated={upd}  pre_anno_boxes={n_box}  missing={len(miss)}")
    if miss:
        print("missing sample:", miss[:5])

    # 校验
    st = c.execute(
        "SELECT COUNT(*) n, SUM(CASE WHEN json_array_length(pre_annos_json)>0 THEN 1 ELSE 0 END) has_pa "
        "FROM sample WHERE project_id=?", (NEW_PROJECT,)).fetchone()
    print(f"check: samples={st[0]}  with_preanno={st[1]}")
    # 那张之前用户问的图
    r = c.execute(
        "SELECT pre_annos_json FROM sample WHERE project_id=? AND external_id=?",
        (NEW_PROJECT, "2025-11-21 18_58_36.445_WD000621764A1008_1_1_6.jpg"),
    ).fetchone()
    print("目标图 pre_annos:", r[0] if r else "NOT FOUND")
    c.close()


if __name__ == "__main__":
    main()
