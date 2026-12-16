# -*- coding: utf-8 -*-
"""探针：逐层打印 tracked shape vs 实际张量 shape，定位脱节算子。"""
import json
import sys

sys.path.insert(0, r".\torch_axis")
import torch
import gandalf_torch_census as G

path = sys.argv[1]
d = json.load(open(path, encoding="utf-8"))
spec = d.get("json", d)
shape = (1,) + tuple(spec["input_shape"])
first = spec["network"][0]["name"] if spec["network"] else None
if first == "Embedding":
    x = torch.randint(0, spec["network"][0]["params"]["input_dim"], shape)
else:
    x = torch.randn(shape)
cur = list(spec["input_shape"])
print("input", list(x.shape), "tracked", cur)
for i, layer in enumerate(spec["network"]):
    try:
        x, cur = G.apply_op(layer["name"], layer.get("params", {}), cur, x)
        mark = "" if list(x.shape[1:]) == cur else f"  << MISMATCH tracked={cur}"
        print(f"[{i}] {layer['name']} -> actual {list(x.shape[1:])}{mark}")
    except Exception as e:
        print(f"[{i}] {layer['name']} -> EXC {type(e).__name__}: {e}")
        break
