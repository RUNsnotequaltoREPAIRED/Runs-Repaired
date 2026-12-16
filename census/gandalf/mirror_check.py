# -*- coding: utf-8 -*-
"""验证镜像对是否结构同源：137（torch 拒/tf 吞）与 91。"""
import json, os

ROOT = r".\tools\gandalf_repo\trials\results"
for hist, sid in [("history_medium_cifar10", "137"), ("history_new_cifar10", "91")]:
    a = json.load(open(os.path.join(ROOT, hist, "meta", "tf", sid + ".json"), encoding="utf-8"))["json"]
    b = json.load(open(os.path.join(ROOT, hist, "meta", "torch", sid + ".json"), encoding="utf-8"))["json"]
    ops_a = [l["name"] for l in a["network"]]
    ops_b = [l["name"] for l in b["network"]]
    same_ops = ops_a == ops_b
    print(f"{hist}/{sid}: tf_in={a['input_shape']} torch_in={b['input_shape']} "
          f"n_layers={len(ops_a)}/{len(ops_b)} ops_same={same_ops}")
    if not same_ops:
        print("  tf:   ", ops_a)
        print("  torch:", ops_b)
    else:
        for la, lb in zip(a["network"], b["network"]):
            if la.get("params") != lb.get("params"):
                print("  param diff:", la["name"], la.get("params"), "|", lb.get("params"))
