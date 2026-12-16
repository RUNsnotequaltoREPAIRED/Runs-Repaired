# -*- coding: utf-8 -*-
r"""333 终版聚合（posthoc v2.2 + 空响应独立分类 + 源端口径）。
四臂表分母 = 真跨版本 invalid 331（2 件 NMS 源端超时排除标注）；
空响应（0B 候选 rc=0 假成功）独立单列，不混入 runs/preserved 分母。"""
import json, os
from collections import Counter

TA = r".\threearm"
live = json.load(open(os.path.join(TA, "threearm_results.json"), encoding="utf-8"))["records"]
ph = json.load(open(os.path.join(TA, "threearm_posthoc_v22.json"), encoding="utf-8"))
src = json.load(open(os.path.join(TA, "srcenv333_replay.json"), encoding="utf-8"))["records"]

TIMEOUT_IDS = {k for k, v in src.items() if v["rc"] != 0}  # 2 件 NMS 源端超时


def is_empty(key):
    v = ph.get(key, {})
    cf = v.get("cand")
    if not cf:
        return live.get(key, {}).get("status") in ("still_invalid",) and False
    return os.path.exists(cf) and os.path.getsize(cf) == 0


def row(arm, seg):
    keys = [k for k in live
            if k.startswith(arm + "|") and "|cedar" in k
            and ("cedarb|" in k) == (seg == "new")
            and k[2:] not in TIMEOUT_IDS]
    n = len(keys)
    empty = sum(1 for k in keys if is_empty(k))
    runs_l = sum(1 for k in keys if live[k].get("runs"))          # the published baseline 口径（含空响应）
    runs_true = sum(1 for k in keys if live[k].get("runs") and not is_empty(k))
    sA = sum(1 for k in keys if ph.get(k, {}).get("verdictA") == "preserved")
    sB = sum(1 for k in keys if ph.get(k, {}).get("verdictB") == "preserved")
    real = n - empty                                              # 真候选分母
    return {"n": n, "empty": empty, "real": real, "runs_delta": runs_l,
            "runs_true": runs_true, "strictA": sA, "contractB": sB}


segs = [("EAGLE53", "eagle"), ("new280", "new")]
print(f"{'段':<10}{'臂':<3}{'n':>4}{'空响应':>7}{'真候选':>7}{'runsΔ':>7}{'runs真':>7}"
      f"{'strictA':>9}{'contractB':>10}")
final = {}
for sname, seg in segs:
    for arm in "ABCD":
        r = row(arm, seg)
        final[f"{arm}|{sname}"] = r
        print(f"{sname:<10}{arm:<3}{r['n']:>4}{r['empty']:>7}{r['real']:>7}{r['runs_delta']:>7}"
              f"{r['runs_true']:>7}{r['strictA']:>9}{r['contractB']:>10}")
    print()
# 全量 333（-2 超时 = 331）
print("全量（源端超时 2 件已除，N=331×2段）")
for arm in "ABCD":
    e, nw = final[f"{arm}|EAGLE53"], final[f"{arm}|new280"]
    tot = {kk: e[kk] + nw[kk] for kk in e}
    final[f"{arm}|ALL331"] = tot
    print(f"ALL331    {arm:<3}{tot['n']:>4}{tot['empty']:>7}{tot['real']:>7}{tot['runs_delta']:>7}"
          f"{tot['runs_true']:>7}{tot['strictA']:>9}{tot['contractB']:>10}")
json.dump(final, open(os.path.join(TA, "final_agg_331.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print("\nsaved: .\\threearm\\final_agg_331.json")
# 空响应族分布（新增段 A 臂）
ea = [k for k in live if k.startswith("A|cedarb|") and ph.get(k, {}).get("cand")
      and os.path.exists(ph[k]["cand"]) and os.path.getsize(ph[k]["cand"]) == 0]
print("\nA 臂空响应 API Top:", Counter(k.split("|")[2] for k in ea).most_common(6))
