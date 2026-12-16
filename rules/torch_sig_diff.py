# -*- coding: utf-8 -*-
r"""torch 轴签名差集对比器（cedar_sig_diff_v2 的 torch 移植）。
torch1_sig_v2 vs torch2_sig_v2 → R-arg/R-default/R-API 规则面。
R-arg     = 源端有参数、目标端签名无（删参，修复=删 kwarg）
R-default = 源端有默认、目标端必填（修复=补旧默认值）
R-API     = 源端可解析、目标端 unresolvable（删 API/挪路径——重放过滤前的候选面）
added     = 目标端新增（记录，不影响旧脚本）"""
import json
from collections import Counter

SRC = json.load(open(r"torch_axis\torch1_sig_v2.json", encoding="utf-8"))
TGT = json.load(open(r"torch_axis\torch2_sig_v2.json", encoding="utf-8"))

rules = {}
rapi_candidates = []
n_rarg = n_rdef = 0
for api, s in SRC.items():
    if s["status"] != "ok":
        continue
    t = TGT.get(api)
    if not t or t["status"] != "ok":
        # 源 ok、目标不可达/无签名 → R-API 候选（后续重放过滤：**kwargs 吸收假阳性教训）
        rapi_candidates.append({"api": api, "tgt_status": (t or {}).get("status", "absent")})
        continue
    sp, tp = s["params"], t["params"]
    removed = [k for k in sp if k not in tp]
    added = [k for k in tp if k not in sp]
    default_lost = []
    for k in sp:
        if k in tp and sp[k].get("has_default") and not tp[k].get("has_default"):
            default_lost.append({"param": k, "src_default": sp[k].get("json", sp[k].get("repr"))})
    if removed or added or default_lost:
        rules[api] = {"removed_args": removed, "default_lost": default_lost, "added": added}
        n_rarg += len(removed)
        n_rdef += len(default_lost)

json.dump({"sig_rules": rules, "rapi_candidates": rapi_candidates},
          open(r"torch_axis\torch_sig_rules.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print(f"apis with sig diffs: {len(rules)}  R-arg params: {n_rarg}  R-default: {n_rdef}  "
      f"R-API candidates: {len(rapi_candidates)}")
print("\n-- R-API 候选面状态分布:", dict(Counter(x["tgt_status"] for x in rapi_candidates)))
print("\n-- R-default face (源有默认→目标必填):")
for api, r in sorted(rules.items()):
    for d in r["default_lost"]:
        print(f"  {api} :: {d['param']} = {d['src_default']!r}")
print("\n-- R-arg face:")
for api, r in sorted(rules.items()):
    if r["removed_args"]:
        print(f"  {api}: removed={r['removed_args']}")
