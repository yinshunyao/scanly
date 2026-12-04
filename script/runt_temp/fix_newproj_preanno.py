#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把新项目 sample_object 里的模型框同步镜像到 pre_annos_json（格式 [{name, bbox}]）。

原因：列表页「预标注 N」按 pre_annos_json 长度统计；审核浮层读 sample_object。
建项目时只写了 sample_object + base_objects_json，pre_annos_json 留空导致计数为 0。
"""
import json
import sqlite3
import time

DB = "/data/hipp-metric/var/server/metric.sqlite3"
NEW_PROJECT = "2bd77c9b-e3ba-420d-8e90-6291099854df"


def main():
    c = sqlite3.connect(DB)
    c.row_factory = sqlite3.Row
    rows = c.execute(
        "SELECT id, orig_object_count, base_objects_json FROM sample WHERE project_id=?",
        (NEW_PROJECT,),
    ).fetchall()
    n_upd = 0
    n_box = 0
    for r in rows:
        base = json.loads(r["base_objects_json"] or "[]")
        pa = [{"name": b["name"], "bbox": b["bbox"]} for b in base]
        c.execute("UPDATE sample SET pre_annos_json=? WHERE id=?",
                  (json.dumps(pa, ensure_ascii=False), r["id"]))
        n_upd += 1
        n_box += len(pa)
    c.commit()
    print(f"updated samples={n_upd}  mirrored boxes={n_box}")
    # 校验
    st = c.execute(
        "SELECT COUNT(*) n, SUM(CASE WHEN json_array_length(pre_annos_json)>0 THEN 1 ELSE 0 END) has_pa "
        "FROM sample WHERE project_id=?", (NEW_PROJECT,)).fetchone()
    print(f"check: samples={st[0]}  with_preanno={st[1]}")
    s = c.execute("SELECT orig_object_count, pre_annos_json FROM sample WHERE project_id=? AND orig_object_count>0 LIMIT 1",
                  (NEW_PROJECT,)).fetchone()
    print("sample orig=", s[0], "pre_annos=", s[1][:200])
    c.close()


if __name__ == "__main__":
    main()
