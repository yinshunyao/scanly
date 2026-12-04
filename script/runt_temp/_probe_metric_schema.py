import sqlite3, json
DB = "/data/hipp-metric/var/server/metric.sqlite3"
c = sqlite3.connect(DB)
c.row_factory = sqlite3.Row
print("=== eval_project schema ===")
print(c.execute("SELECT sql FROM sqlite_master WHERE name='eval_project'").fetchone()[0])
print("=== sample_object schema ===")
print(c.execute("SELECT sql FROM sqlite_master WHERE name='sample_object'").fetchone()[0])
print("=== eval_project rows ===")
for r in c.execute("SELECT * FROM eval_project"):
    print(dict(r))
print("=== sample count per project ===")
for r in c.execute("SELECT project_id, COUNT(*) n FROM sample GROUP BY project_id"):
    print(dict(r))
print("=== sample image field samples (old project) ===")
pid = "27b5e8b8-dff1-403f-b0a3-3807034113b8"
for r in c.execute("SELECT id, external_id, image_url, image_relpath, review_status, orig_object_count FROM sample WHERE project_id=? LIMIT 3", (pid,)):
    print(dict(r))
c.close()
