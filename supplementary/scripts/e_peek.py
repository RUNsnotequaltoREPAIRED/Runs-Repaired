# -*- coding: utf-8 -*-
"""只读：打印 e_results_*.json 里指定条件的记录摘要。用法: python -I e_peek.py E1 muffin"""
import json, sys, collections

sys.stdout.reconfigure(encoding="utf-8")
TA = r".\threearm"
exp = sys.argv[1]
flt = sys.argv[2] if len(sys.argv) > 2 else ""
d = json.load(open(rf"{TA}\e_results_{exp}.json", encoding="utf-8"))
print("meta.jobs:", json.dumps(d["meta"].get("jobs", {}), ensure_ascii=False)[:1500])
for k, v in d["records"].items():
    if flt and flt not in k:
        continue
    a = [(x["att"], x["status"], x.get("out_bytes"), x.get("gate_pres"), x.get("in"), x.get("out"),
          x.get("thinking_chars"), x.get("llm_s")) for x in v.get("attempts", [])]
    extra = {kk: v[kk] for kk in ("via", "preserved", "preserved_live", "empty", "guarded", "contract_pres",
                                  "strict_pres", "kwargs_removed", "kwargs_added", "value_changed",
                                  "layer_multiset_preserved", "api_ok", "contract_violation_seen",
                                  "changed_params", "out_shape", "err") if kk in v}
    if "changed_params" in extra and extra["changed_params"]:
        extra["changed_params"] = extra["changed_params"][:3]
    print(f"{k} -> {v.get('status')} runs={v.get('runs')} used={v.get('attempts_used')}")
    for x in a:
        print(f"     att{x[0]} {x[1]:18s} bytes={x[2]} gate={x[3]} in={x[4]} out={x[5]} think={x[6]} {x[7]}s")
    print("     ", json.dumps(extra, ensure_ascii=False)[:400])
st = collections.Counter((v.get("cond"), v.get("kind"), v.get("status")) for v in d["records"].values()
                         if not flt or flt in json.dumps(v.get("id")))
print(dict(st))
