# -*- coding: utf-8 -*-
"""K3 端签名差集：同 913 个 title 在 TF2.19(tf.keras) 解析 → 与 TF2.1 签名差集
= R-arg 修复规则候选表（TF2.1 有 / K3 无 的参数，逐 API）。"""
import os, re, json, inspect, warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

TF21 = json.load(open(r".\tools\cedar_corpus\tf21_signatures.json", encoding="utf-8"))
OUT = r".\tools\cedar_corpus\rarg_rule_candidates.json"

import tensorflow as tf

def resolve(title):
    obj = tf
    for part in title.split(".")[1:]:
        obj = getattr(obj, part, None)
        if obj is None:
            return None
    return obj

rules, stats = {}, {"tf21_unresolvable": 0, "k3_unresolvable": 0, "no_sig": 0,
                    "identical": 0, "removed_params": 0, "added_params": 0}
for title, e21 in sorted(TF21.items()):
    if e21["status"] != "ok":
        stats["tf21_unresolvable"] += 1
        continue
    obj = resolve(title)
    if obj is None:
        rules[title] = {"k3_status": "unresolvable"}   # R-API 死面（改名或删除）
        stats["k3_unresolvable"] += 1
        continue
    try:
        sig = inspect.signature(obj)
        p3 = [p for p in sig.parameters if p not in ("self", "args", "kwargs")]
    except (ValueError, TypeError):
        stats["no_sig"] += 1
        continue
    p1 = e21["params"]
    removed = [p for p in p1 if p not in p3]
    added = [p for p in p3 if p not in p1]
    if removed or added:
        rules[title] = {"k3_status": "ok", "removed": removed, "added": added}
        stats["removed_params"] += len(removed)
        stats["added_params"] += len(added)
    else:
        stats["identical"] += 1

json.dump(rules, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(stats)
print(f"\nR-arg 候选（有 removed 的 API）: {sum(1 for v in rules.values() if v.get('removed'))}")
print(f"R-API 死面（K3 解析不到）: {stats['k3_unresolvable']}")
for t, v in list((k for k in rules.items() if k[1].get('removed'))):  # noqa
    pass
for t, v in [kv for kv in rules.items() if kv[1].get("removed")][:15]:
    print(f"   {t}: -{v['removed']} +{v['added']}")
