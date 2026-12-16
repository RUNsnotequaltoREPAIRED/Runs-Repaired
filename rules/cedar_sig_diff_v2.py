# -*- coding: utf-8 -*-
r"""v2 签名差集对比器：tf21_sig_v2 vs k3_sig_v2 → R-arg/R-default 规则面机器生成。
R-arg    = 源端有参数、目标端签名无（删参，修复=删 kwarg）
R-default = 源端有默认、目标端必填（修复=补旧默认值——default 值即规则参数）
added    = 目标端新增（K3 加法，不影响旧脚本，仅记录）"""
import json

SRC = json.load(open(r".\tools\cedar_corpus\tf21_sig_v2.json", encoding="utf-8"))
TGT = json.load(open(r".\tools\cedar_corpus\k3_sig_v2.json", encoding="utf-8"))

rules = {}
n_rarg = n_rdef = 0
for api, s in SRC.items():
    if s["status"] != "ok":
        continue
    t = TGT.get(api)
    if not t or t["status"] != "ok":
        continue  # 死面 API 归 R-API 类（rarg_rule_candidates.json 管辖），此处只看两端都活的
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

json.dump(rules, open(r".\tools\cedar_corpus\sig_v2_rules.json", "w",
                      encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"apis with diffs: {len(rules)}  R-arg params: {n_rarg}  R-default params: {n_rdef}")
print("\n-- R-default face (源有默认→目标必填):")
for api, r in sorted(rules.items()):
    for d in r["default_lost"]:
        print(f"  {api} :: {d['param']} = {d['src_default']!r}")
print("\n-- R-arg face top:")
for api, r in sorted(rules.items()):
    if r["removed_args"]:
        print(f"  {api}: removed={r['removed_args']}")
