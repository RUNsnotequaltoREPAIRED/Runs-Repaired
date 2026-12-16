# -*- coding: utf-8 -*-
"""通道探针 B（1213）：绕过 cc-switch，直连当前供应商上游（key 运行时只读读取，不打印）。
用法: python -I e_probe_channel_1213b.py <model> [anthropic|openai]
只发一条轻请求（max_tokens=16）。"""
import json, sqlite3, sys, time, urllib.error, urllib.request

sys.stdout.reconfigure(encoding="utf-8")
DB = r"<HOME>/.cc-switch\cc-switch.db"
model = sys.argv[1] if len(sys.argv) > 1 else "glm-5.3"
mode = sys.argv[2] if len(sys.argv) > 2 else "anthropic"

db = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
row = db.execute("SELECT settings_config FROM providers WHERE is_current=1 AND app_type='claude'").fetchone()
env = json.loads(row[0]).get("env", {})
base, key = env["ANTHROPIC_BASE_URL"].rstrip("/"), env["ANTHROPIC_AUTH_TOKEN"]
print("provider base:", base, "| key:", key[:6] + "..." + key[-4:])

if mode == "anthropic":
    url = base + "/v1/messages"
    body = {"model": model, "max_tokens": 16,
            "messages": [{"role": "user", "content": "Reply with exactly: PROBE_OK"}]}
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}",
               "x-api-key": key, "anthropic-version": "2023-06-01"}
else:
    url = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
    body = {"model": model, "max_tokens": 16,
            "messages": [{"role": "user", "content": "Reply with exactly: PROBE_OK"}]}
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}

req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
t0 = time.perf_counter()
try:
    with urllib.request.urlopen(req, timeout=120) as r:
        resp = json.loads(r.read().decode("utf-8"))
    print("mode:", mode, "| requested:", model)
    print("model echoed:", resp.get("model"))
    if mode == "anthropic":
        print("stop_reason:", resp.get("stop_reason"))
        print("content:", json.dumps(resp.get("content"), ensure_ascii=False)[:300])
    else:
        ch = (resp.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        print("finish_reason:", ch.get("finish_reason"))
        print("content:", json.dumps(msg.get("content"), ensure_ascii=False)[:200])
        print("reasoning present:", bool(msg.get("reasoning_content")))
    print("usage:", resp.get("usage"))
except urllib.error.HTTPError as e:
    print("HTTP", e.code, e.read().decode("utf-8", "replace")[:600])
except Exception as e:
    print("FAIL:", type(e).__name__, e)
print(f"elapsed {time.perf_counter() - t0:.1f}s")
