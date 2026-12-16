# -*- coding: utf-8 -*-
"""tf 侧 B 臂三规则 smoke：每族代表件生成候选→垫片 replay 219（原始件同时验证 invalid 复现）。"""
import os, sys, json

TA = r"threearm_tf"
sys.path.insert(0, TA)
import harness_tf as H

items = H.load_items()
seen_fam = set()
picked = []
for it in items:
    err = it["err"]
    if "Did you mean" in err:
        fam = "rename"
    elif "reduction" in err and "Invalid value" in err:
        fam = "reduction"
    elif it["api"] in H.MODULE_MIG:
        fam = "mig:" + it["api"].split(".")[-2]
    else:
        continue
    if fam in seen_fam:
        continue
    seen_fam.add(fam)
    picked.append((fam, it))

os.makedirs(os.path.join(TA, "out_b"), exist_ok=True)
for fam, it in picked:
    src = open(it["src"], encoding="utf-8").read()
    dst = os.path.join(TA, "out_b", it["id"].replace("|", "_") + "_smoke.py")
    rules, fixed, why = H.classify_and_fix(src, it["api"], it["short"], it["err"])
    print("=" * 20, fam, it["id"])
    st0, t0_, w0 = H.replay_219(it["src"])  # 原始件（临时 shim 副本方式跑）
    if not fixed:
        print(f"  no rule ({why})  orig@219={st0}")
        continue
    open(dst, "w", encoding="utf-8").write(fixed)
    st1, t1_, w1 = H.replay_219(dst)
    print(f"  rules={rules} orig@219={st0} fixed@219={st1}")
    if st1 != "ok":
        print("  fixed tail:", t1_[-200:])
