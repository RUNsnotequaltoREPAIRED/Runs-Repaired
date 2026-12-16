# -*- coding: utf-8 -*-
r"""A-E6e: 直建报告（build_v2_report）与 a6c 真跨版本集合的对齐 —— 144/151 的可复现来源。

对齐规则（与 muffin_std_flatten.py 的编号规则一致）：每个数据集按目录号排序，
model.json + 非空 initial_weights 双全的目录依次编号 nn → "ds_NN"。
产物：.\audit\out\a6e_directbuild_xref.json
"""
import glob
import json
import os
from collections import Counter

OUT_DIR = r".\audit\out"
ROOT = r".\tools\Muffin\data"
DS = ["cifar10", "mnist", "fashion_mnist", "imagenet", "sinewave", "price"]

dir2key = {}
for ds in DS:
    nn = 0
    for d in sorted(glob.glob(os.path.join(ROOT, "%s_output" % ds, "*")),
                    key=lambda p: int(os.path.basename(p))):
        wd = os.path.join(d, "models", "initial_weights")
        if os.path.exists(os.path.join(d, "models", "model.json")) and os.path.isdir(wd) and os.listdir(wd):
            nn += 1
            dir2key[d] = "%s_%02d" % (ds, nn)

bv = json.load(open(r".\mf_replay\repro_std\build_v2_report.json", encoding="utf-8"))
census = json.load(open(os.path.join(OUT_DIR, "a6c_muffin_census.json"), encoding="utf-8"))
xver_dirs = {("%s_output" % d["ds"]) for d in ()}  # placeholder, 用 detail 里的 ds+id 重建
xver = {os.path.join(ROOT, d["ds"] + "_output", d["id"]) for d in census["detail"] if d["big"] not in ("ok", "(a) missing inputs", "(b) resource")}

c = Counter()
missing = []
for d in xver:
    k = dir2key.get(d)
    b = bv.get(k, {}).get("build", "absent")
    c[b] += 1
    if b != "ok":
        missing.append({"dir": d, "key": k, "build": b, "err": (bv.get(k, {}).get("err") or "")[:120]})

doc = {
    "n_dir2key": len(dir2key), "n_build_report": len(bv),
    "n_xver": len(xver),
    "build_outcome_of_151": dict(c),
    "direct_build_ok": c.get("ok", 0),
    "seven_failures": [m for m in missing if m["build"] == "fail"],
}
json.dump(doc, open(os.path.join(OUT_DIR, "a6e_directbuild_xref.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print(json.dumps({k: v for k, v in doc.items() if k != "seven_failures"}, ensure_ascii=False, indent=1))
