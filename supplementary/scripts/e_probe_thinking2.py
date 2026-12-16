# -*- coding: utf-8 -*-
"""探针 2（1213）：muffin 提示词上 thinking=disabled 被忽略的触发因素。逐条单发。
  b 去 temperature；c temperature=1.0；d 同一长 JSON 但只要求短回答；e 短 JSON(截断)+修复指令。"""
import json, sqlite3, sys, time, urllib.error, urllib.request

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, r".\threearm")
import e_llm
import harness as HK


def raw(body, tag):
    base, key = e_llm._load_current()
    req = urllib.request.Request(base + "/v1/messages", data=json.dumps(body).encode(), method="POST", headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {key}", "x-api-key": key,
        "anthropic-version": "2023-06-01"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        resp = json.loads(r.read().decode())
    blocks = resp.get("content") or []
    th = sum(len(b.get("thinking", "")) for b in blocks if b.get("type") == "thinking")
    tx = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
    print(f"{tag:28s} model={resp.get('model')} blocks={[b.get('type') for b in blocks]} think_chars={th} "
          f"text_chars={len(tx)} out={resp['usage'].get('output_tokens')} stop={resp.get('stop_reason')} "
          f"{time.time() - t0:.1f}s text[:60]={tx[:60]!r}")


it = {i["name"]: i for i in HK.load_items() if i["kind"] == "muffin"}["cifar10_45"]
orig = open(it["json_path"], encoding="utf-8").read()
fix_ask = (f"The following JSON model spec fails when built and executed in Keras 3. "
           f"Fix the JSON so the model builds and runs. Return ONLY the fixed JSON.\n\n"
           f"ERROR:\n{it['err']}\n\nJSON:\n")
base_body = {"model": "glm-5.3", "max_tokens": 1500, "temperature": 0.2, "system": HK.SYS_DELTA,
             "messages": [{"role": "user", "content": fix_ask + orig}], "thinking": {"type": "disabled"}}

b = dict(base_body); b.pop("temperature")
raw(b, "b no-temperature")
time.sleep(2)
c = dict(base_body); c["temperature"] = 1.0
raw(c, "c temperature=1.0")
time.sleep(2)
short_json = orig[:1200]
d = dict(base_body); d["messages"] = [{"role": "user", "content": fix_ask + short_json}]
raw(d, "e short JSON (1200 chars)")
time.sleep(2)
e = dict(base_body); e["messages"] = [{"role": "user", "content":
                                       "Here is a JSON config:\n" + orig + "\nHow many keys does "
                                       "model_structure have? Reply with only the number."}]
raw(e, "d long JSON, short answer")
