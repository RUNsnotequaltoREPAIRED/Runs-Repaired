# -*- coding: utf-8 -*-
"""strict331_recompute.py — 把 A 臂（自由修复）各条件的统计从 333 口径换算到 331 严格口径
（剔除 srcenv333_replay 里 rc!=0 的两个源端超时项），的修复。
对每个条件输出：population / runs / empty / guard / net / strictA / contractB（333 口径 vs 331 口径）。"""
import json
import os
from collections import Counter

TA = r".\threearm"
J = lambda p: json.load(open(p, encoding="utf-8"))

srcenv = J(os.path.join(TA, "srcenv333_replay.json"))["records"]
TIMEOUT = {k for k, v in srcenv.items() if v["rc"] != 0}
print("TIMEOUT items:", sorted(TIMEOUT))

live = J(os.path.join(TA, "threearm_results.json"))["records"]
ph = J(os.path.join(TA, "posthoc_am2ads.json"))

conds = {
    "GLM-5.3x1500(main)": None,
    "GLM-4.6x1500": "am2_rerun.json",
    "flashx1500": "ads_rerun.json",
    "GLM-5.3x8000(98)": "a8k_rerun.json",
}

out = {}
for nm, fn in conds.items():
    data = ({k[2:]: v for k, v in live.items() if k.startswith("A|cedar")}
            if fn is None else J(os.path.join(TA, fn)))
    recs = ph[nm]["records"]
    pop = set(data.keys())
    spop = pop - TIMEOUT
    r_all, r_to = set(recs.keys()), set(recs.keys()) & TIMEOUT
    def cnt(pred):
        return (sum(1 for r in recs.values() if pred(r)),
                sum(1 for k, r in recs.items() if k not in TIMEOUT and pred(r)))
    runs = (len(r_all), len(r_all) - len(r_to))
    empty = cnt(lambda r: r["empty"])
    guard = cnt(lambda r: bool(r["guard"]))
    strictA = cnt(lambda r: r["verdictA"] == "preserved")
    contractB = cnt(lambda r: r["verdictB"] == "preserved")
    row = {"pop": (len(pop), len(spop)), "runs": runs, "empty": empty, "guard": guard,
           "net": (runs[0] - empty[0] - guard[0], runs[1] - empty[1] - guard[1]),
           "strictA": strictA, "contractB": contractB}
    out[nm] = row
    print("\n=====", nm)
    for k, (a, b) in row.items():
        print("  %-10s 333口径=%-4d 331口径=%-4d" % (k, a, b))
    print("  pct: runs %.1f->%.1f | empty %.1f->%.1f | net %.1f->%.1f" % (
        100 * runs[0] / len(pop), 100 * runs[1] / len(spop),
        100 * empty[0] / len(pop), 100 * empty[1] / len(spop),
        100 * row["net"][0] / len(pop), 100 * row["net"][1] / len(spop)))

# §7 的派生量（main 条件）
m = ph["GLM-5.3x1500(main)"]["records"]
m331 = {k: v for k, v in m.items() if k not in TIMEOUT}
np_all = sum(1 for v in m.values() if v["verdictB"] == "not_preserved")
np_331 = sum(1 for v in m331.values() if v["verdictB"] == "not_preserved")
type3_total = (len(m) - out["GLM-5.3x1500(main)"]["contractB"][0],
               len(m331) - out["GLM-5.3x1500(main)"]["contractB"][1])
print("\n§7 派生（main）：not_preserved %d->%d | 153式(run-contractB) %d->%d" % (
    np_all, np_331, type3_total[0], type3_total[1]))
# empty+guard 占 accepted 的比例（四条件）
print("\nempty+guard / runs：")
for nm, row in out.items():
    a = 100 * (row["empty"][0] + row["guard"][0]) / row["runs"][0]
    b = 100 * (row["empty"][1] + row["guard"][1]) / row["runs"][1]
    print("  %-20s %.1f%% -> %.1f%%" % (nm, a, b))
# flash 的 §1 句
fl = out["flashx1500"]
print("\nFlash §1：accepted %.1f%% -> %.1f%% | net %.1f%% -> %.1f%%" % (
    100 * fl["runs"][0] / fl["pop"][0], 100 * fl["runs"][1] / fl["pop"][1],
    100 * fl["net"][0] / fl["pop"][0], 100 * fl["net"][1] / fl["pop"][1]))
json.dump({nm: {k: list(v) for k, v in row.items()} for nm, row in out.items()},
          open(os.path.join(TA, "strict331_recompute.json"), "w", encoding="utf-8"), indent=1)
print("\n产物：.\\threearm\\strict331_recompute.json")
