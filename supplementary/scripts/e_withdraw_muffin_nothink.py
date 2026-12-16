# -*- coding: utf-8 -*-
"""从 E1/E8 结果档剔除 muffin 的 c_nothink12k / a_nothink12k 记录（1213：上游对这类提示词不认
thinking=disabled，条件不成立；调用证据保留在 e_calls_1213.jsonl，不删）。只删这两个条件的键。"""
import json, os, sys

sys.stdout.reconfigure(encoding="utf-8")
TA = r".\threearm"
for exp, conds in (("E1", ("c_nothink12k",)), ("E8", ("a_nothink12k",))):
    p = os.path.join(TA, f"e_results_{exp}.json")
    d = json.load(open(p, encoding="utf-8"))
    kill = [k for k, v in d["records"].items() if v.get("cond") in conds]
    for k in kill:
        del d["records"][k]
    for j in [j for j in d["meta"]["jobs"] if j.endswith("_nothink12k")]:
        d["meta"]["jobs"][j]["note"] = "withdrawn 1213: thinking=disabled not honored by endpoint on muffin prompts"
    tmp = p + ".tmp"
    json.dump(d, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    os.replace(tmp, p)
    print(exp, "removed:", kill, "| remaining records:", len(d["records"]))
