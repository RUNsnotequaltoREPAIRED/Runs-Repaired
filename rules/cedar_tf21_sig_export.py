# -*- coding: utf-8 -*-
"""TF2.1 端全 API 签名导出器（py37 跑）：911 yaml title → inspect.signature → JSON。
与 K3 端差集 = R-arg 修复规则的机器生成源（1010 Phase 0 教训：手抄会漏 time_major）。"""
import os, re, glob, json, inspect, warnings
warnings.filterwarnings("ignore")

SRC = r".\tools\CEDAR\src"
OUT = r".\tools\cedar_corpus\tf21_signatures.json"
CONSTR_DIRS = [os.path.join(SRC, "all_constr", "tf2.1"),
               os.path.join(SRC, "EAGLE", "api_constraints", "tf_constr", "23")]

import tensorflow as tf

def resolve(title):
    obj = tf
    for part in title.split(".")[1:]:
        obj = getattr(obj, part, None)
        if obj is None:
            return None
    return obj

seen, report = set(), {}
for d in CONSTR_DIRS:
    for y in sorted(glob.glob(os.path.join(d, "*.yaml"))):
        m = re.search(r"^title:\s*(\S+)", open(y, encoding="utf-8").read(), re.M)
        if not m:
            continue
        title = m.group(1)
        if title in seen:
            continue
        seen.add(title)
        obj = resolve(title)
        if obj is None:
            report[title] = {"status": "unresolvable_tf21"}
            continue
        try:
            sig = inspect.signature(obj)
            params = [p for p in sig.parameters if p not in ("self", "args", "kwargs")]
            report[title] = {"status": "ok", "params": params}
        except (ValueError, TypeError):
            report[title] = {"status": "no_signature"}

n_ok = sum(1 for v in report.values() if v["status"] == "ok")
json.dump(report, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"{n_ok}/{len(report)} signatures exported -> {OUT}")
