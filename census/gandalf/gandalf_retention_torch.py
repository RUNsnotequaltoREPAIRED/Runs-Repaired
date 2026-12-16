# -*- coding: utf-8 -*-
"""GANDALF Phase 2 — torch 侧（venv_torch2 跑，在 retention_k3 之后）。
① std-CNN torch 镜像 + K3 权重同步（conv 转置/Dense HWC 列置换）→ 前向；
② 活检出对的迁移改写 spec（gandalf_migrate 共享）→ apply_op_w 链+注入 → 迁移后 torch 输出。
产物：retention_torch_out.npz"""
import os, json, sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, r".\gandalf")
from gandalf_diff_torch import run_pair, load_pkl_queue, apply_op_w, WEIGHTED
from gandalf_migrate import migrate_spec

OUT = r".\gandalf"
BASE = r".\tools\gandalf_repo\trials\results"


class StdCNN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = torch.nn.Conv2d(3, 32, 3, padding=1)
        self.c2 = torch.nn.Conv2d(32, 64, 3, padding=1)
        self.f1 = torch.nn.Linear(8 * 8 * 64, 128)
        self.f2 = torch.nn.Linear(128, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.c1(x)), 2)
        x = F.max_pool2d(F.relu(self.c2(x)), 2)
        x = torch.flatten(x, 1)
        x = F.relu(self.f1(x))
        return F.softmax(self.f2(x), dim=-1)


def hwc_perm(H, W, C):
    return np.array([c * (H * W) + h * W + w
                     for h in range(H) for w in range(W) for c in range(C)], dtype=np.int64)


def sync_std_cnn(net, wnpz):
    w = np.load(wnpz)
    # q0/q1 = conv（K3 (kh,kw,in,out) → torch (out,in,kh,kw) = transpose(3,2,0,1)）
    net.c1.weight.data = torch.tensor(np.transpose(w["q0__weight"], (3, 2, 0, 1)).astype("float32"))
    net.c1.bias.data = torch.tensor(w["q0__bias"].astype("float32"))
    net.c2.weight.data = torch.tensor(np.transpose(w["q1__weight"], (3, 2, 0, 1)).astype("float32"))
    net.c2.bias.data = torch.tensor(w["q1__bias"].astype("float32"))
    # q2 = Dense 4096→128（flatten 前形状 8,8,64：K3 HWC 列 ↔ torch C-major 行）
    K = w["q2__weight"].astype("float32")           # (4096,128) HWC 行序
    Wt = np.zeros((128, 4096), dtype="float32")
    Wt[:, hwc_perm(8, 8, 64)] = K.T
    net.f1.weight.data = torch.tensor(Wt)
    net.f1.bias.data = torch.tensor(w["q2__bias"].astype("float32"))
    # q3 = Dense 128→10（1D 特征，canonical 序直转）
    net.f2.weight.data = torch.tensor(w["q3__weight"].T.astype("float32"))
    net.f2.bias.data = torch.tensor(w["q3__bias"].astype("float32"))


def run_migrated(spec, pkl_path):
    rng = np.random.RandomState(0)
    x = torch.tensor(rng.standard_normal((1,) + tuple(spec["input_shape"])).astype("float32"))
    mig = migrate_spec(spec)
    queue = load_pkl_queue(pkl_path)
    qi = 0
    cur = list(mig["input_shape"])
    flat3 = list(cur) if len(cur) == 3 else None
    for layer in mig["network"]:
        name, p = layer["name"], layer.get("params", {})
        wt = None
        if name in WEIGHTED:
            _, wt = queue[qi]
            qi += 1
        x, cur = apply_op_w(name, p, cur, x, wt, flat3)
        if len(cur) == 3:
            flat3 = list(cur)
    return x.detach().cpu().numpy().astype("float32")


def main():
    # ---- ① std-CNN ----
    net = StdCNN().eval()
    sync_std_cnn(net, os.path.join(OUT, "retention_stdcnn_w.npz"))
    rng = np.random.RandomState(0)
    x_std = torch.tensor(rng.standard_normal((1, 32, 32, 3)).astype("float32")).permute(0, 3, 1, 2)
    with torch.no_grad():
        y_std = net(x_std).numpy()
    print("stdcnn torch y[:5]", y_std[0, :5])

    # ---- ② 迁移改写 ----
    cen = json.load(open(os.path.join(OUT, "diff_census.json"), encoding="utf-8"))
    det = sorted(k for k, v in cen["results"].items()
                 if v["one_nonfinite"] or (not v["both_nonfinite"] and v["maxdiff"] >= 1e-5))
    out, errs = {}, {}
    for key in det:
        fam, n = key.split("/")
        spec = json.load(open(os.path.join(BASE, fam, "meta", "tf", n + ".json"), encoding="utf-8"))
        pkl = os.path.join(BASE, fam, "weights", "torch", n, n + ".pkl")
        try:
            out[key] = run_migrated(spec["json"], pkl)
        except Exception as e:
            errs[key] = f"{type(e).__name__}: {str(e)[:120]}"
    np.savez(os.path.join(OUT, "retention_torch_out.npz"), stdcnn=y_std,
             **{f"mig__{k}": v for k, v in out.items()})
    print(f"migrated ok={len(out)} err={len(errs)}")
    for k, e in list(errs.items())[:5]:
        print(" ", k, e)


if __name__ == "__main__":
    main()
