# -*- coding: utf-8 -*-
"""通道探针（1213）：显式 model=glm-5.3 经 cc-switch 本机口，是否透传到 glm-5.3。
只发一条轻请求（max_tokens=16），不打印任何 key。"""
import json, sys, time, urllib.request, urllib.error

sys.stdout.reconfigure(encoding="utf-8")
BASE = "http://127.0.0.1:15721/v1/messages"
MODEL = sys.argv[1] if len(sys.argv) > 1 else "glm-5.3"
body = {"model": MODEL, "max_tokens": 16,
        "messages": [{"role": "user", "content": "Reply with exactly: PROBE_OK"}]}
req = urllib.request.Request(BASE, data=json.dumps(body).encode(),
                             headers={"Authorization": "Bearer PROXY_MANAGED",
                                      "anthropic-version": "2023-06-01",
                                      "content-type": "application/json"}, method="POST")
t0 = time.perf_counter()
try:
    with urllib.request.urlopen(req, timeout=120) as r:
        resp = json.loads(r.read().decode())
    print("requested:", MODEL)
    print("model echoed:", resp.get("model"))
    print("stop_reason:", resp.get("stop_reason"))
    print("content:", json.dumps(resp.get("content"), ensure_ascii=False)[:300])
    print("usage:", resp.get("usage"))
except urllib.error.HTTPError as e:
    print("HTTP", e.code, e.read().decode("utf-8", "replace")[:500])
except Exception as e:
    print("FAIL:", type(e).__name__, e)
print(f"elapsed {time.perf_counter() - t0:.1f}s")
