# -*- coding: utf-8 -*-
"""额度原始 JSON 快照（只读 GET，不打印 key）。用法: python -I e_quota_peek.py [--save 路径]"""
import json, sqlite3, sys, time, urllib.request

sys.stdout.reconfigure(encoding="utf-8")
DB = r"<HOME>/.cc-switch\cc-switch.db"
db = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
row = db.execute("SELECT settings_config FROM providers WHERE is_current=1 AND app_type='claude'").fetchone()
key = json.loads(row[0]).get("env", {})["ANTHROPIC_AUTH_TOKEN"]

url = "https://open.bigmodel.cn/api/monitor/usage/quota/limit"
req = urllib.request.Request(url, headers={"Authorization": key, "Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=20) as r:
    data = json.loads(r.read().decode("utf-8"))
now = time.strftime("%Y-%m-%d %H:%M:%S")
print("time:", now)
print(json.dumps(data, ensure_ascii=False, indent=1))
if "--save" in sys.argv:
    p = sys.argv[sys.argv.index("--save") + 1]
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps({"t": now, "data": data}, ensure_ascii=False) + "\n")
