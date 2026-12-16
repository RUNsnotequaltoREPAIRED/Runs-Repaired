# -*- coding: utf-8 -*-
r"""no-think 候选 vs 原 JSON diff + build/forward stage。"""
import os, sys, json
TA = r"threearm"
sys.path.insert(0, TA)
import harness as H

name = "cifar10_45"
orig = open(os.path.join(H.MUFFIN_ROOT, name, "model.json"), encoding="utf-8").read()
cand = open(os.path.join(TA, "out_a_diag", f"muffin_{name}_raw_nothink.txt"), encoding="utf-8").read()
print("identical:", orig.strip() == cand.strip())
o, c = json.loads(orig), json.loads(cand)
lm, changed = H.muffin_preserved(orig, cand)
print("layer_multiset_preserved:", lm, "| changed_params:", len(changed))
for ch in changed[:10]:
    print("  ", ch.get("node"), ch.get("param"), ch.get("before"), "->", ch.get("after"))
status, tail, wall, shp, wi = H.muffin_stage(name, cand, "DIAG", 3)
print("stage:", status, "| wall:", wall, "| shape:", shp, "|", wi)
