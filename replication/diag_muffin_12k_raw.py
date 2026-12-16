# -*- coding: utf-8 -*-
r"""12K 原始输出取证：cifar10_45（判定 json_parse_fail = 截断还是畸形）。"""
import os, sys, json, time

TA = r".\threearm"
sys.path.insert(0, TA)
from llm import call_llm, strip_code_fence
import harness as H

name = "cifar10_45"
items = {i["name"]: i for i in H.load_items() if i["kind"] == "muffin"}
item = items[name]
orig = open(item["json_path"], encoding="utf-8").read()
user = (f"The following JSON model spec fails when built and executed in Keras 3. "
        f"Fix the JSON so the model builds and runs. Return ONLY the fixed JSON.\n\n"
        f"ERROR:\n{item['err']}\n\nJSON:\n{orig}")
t0 = time.time()
txt, usage, model = call_llm(H.SYS_DELTA, user, max_tokens=12000, timeout=600)
llm_s = round(time.time() - t0, 1)
d = os.path.join(TA, "out_a_diag")
open(os.path.join(d, f"muffin_{name}_raw12k.txt"), "w", encoding="utf-8").write(txt)
cand = strip_code_fence(txt)
info = {"llm_s": llm_s, "usage": usage, "raw_len": len(txt), "cand_len": len(cand),
        "orig_len": len(orig)}
try:
    json.loads(cand)
    info["parse"] = "ok"
except Exception as e:
    info["parse"] = f"{type(e).__name__}: {str(e)[:120]}"
    info["tail80"] = cand[-80:]
print(json.dumps(info, ensure_ascii=False, indent=1))
