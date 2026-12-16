# -*- coding: utf-8 -*-
r"""关思考探针：Anthropic 格式 thinking 参数能否让 GLM-5.3 走 cc-switch 时禁用推理。
若能：同 12K 预算下正文应非空 → 归因链完全闭合（预算 artifact vs 模型能力）。"""
import os, sys, json, time, urllib.request

TA = r"threearm"
sys.path.insert(0, TA)
import harness as H
from llm import BASE, MODEL, TOKEN

name = "cifar10_45"
items = {i["name"]: i for i in H.load_items() if i["kind"] == "muffin"}
item = items[name]
orig = open(item["json_path"], encoding="utf-8").read()
user = (f"The following JSON model spec fails when built and executed in Keras 3. "
        f"Fix the JSON so the model builds and runs. Return ONLY the fixed JSON.\n\n"
        f"ERROR:\n{item['err']}\n\nJSON:\n{orig}")
body = {
    "model": MODEL, "max_tokens": 12000, "temperature": 0.2,
    "system": H.SYS_DELTA,
    "messages": [{"role": "user", "content": user}],
    "thinking": {"type": "disabled"},
}
req = urllib.request.Request(BASE, data=json.dumps(body).encode(),
                             headers={"Authorization": f"Bearer {TOKEN}",
                                      "anthropic-version": "2023-06-01",
                                      "content-type": "application/json"}, method="POST")
t0 = time.time()
try:
    with urllib.request.urlopen(req, timeout=600) as r:
        resp = json.loads(r.read().decode())
except Exception as e:
    print("ERROR:", str(e)[:300])
    sys.exit(0)
llm_s = round(time.time() - t0, 1)
txt = "".join(b.get("text", "") for b in resp.get("content", [])
              if isinstance(b, dict) and b.get("type") == "text")
info = {"llm_s": llm_s, "usage": resp.get("usage"), "model": resp.get("model"),
        "raw_len": len(txt)}
open(os.path.join(TA, "out_a_diag", f"muffin_{name}_raw_nothink.txt"), "w",
     encoding="utf-8").write(txt)
try:
    json.loads(txt)
    info["parse"] = "ok"
except Exception as e:
    info["parse"] = f"{type(e).__name__}: {str(e)[:100]}"
    info["tail60"] = txt[-60:]
print(json.dumps(info, ensure_ascii=False, indent=1))
