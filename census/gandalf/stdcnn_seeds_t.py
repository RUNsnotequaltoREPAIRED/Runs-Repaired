# -*- coding: utf-8 -*-
"""std-CNN 种子敏感性 torch 侧：载 K3 各种子权重同步 → 前向 → 比对。"""
import os
import json
import numpy as np
import torch
import torch.nn.functional as F
from gandalf_retention_torch import StdCNN, hwc_perm

OUT = r".\gandalf"


def sync(net, w):
    net.c1.weight.data = torch.tensor(np.transpose(w["q0__weight"], (3, 2, 0, 1)).astype("float32"))
    net.c1.bias.data = torch.tensor(w["q0__bias"].astype("float32"))
    net.c2.weight.data = torch.tensor(np.transpose(w["q1__weight"], (3, 2, 0, 1)).astype("float32"))
    net.c2.bias.data = torch.tensor(w["q1__bias"].astype("float32"))
    K = w["q2__weight"].astype("float32")
    Wt = np.zeros((128, 4096), dtype="float32")
    Wt[:, hwc_perm(8, 8, 64)] = K.T
    net.f1.weight.data = torch.tensor(Wt)
    net.f1.bias.data = torch.tensor(w["q2__bias"].astype("float32"))
    net.f2.weight.data = torch.tensor(w["q3__weight"].T.astype("float32"))
    net.f2.bias.data = torch.tensor(w["q3__bias"].astype("float32"))


if __name__ == "__main__":
    rng = np.random.RandomState(0)
    x = torch.tensor(rng.standard_normal((1, 32, 32, 3)).astype("float32")).permute(0, 3, 1, 2)
    report = {}
    for seed in (1, 2, 3):
        net = StdCNN().eval()
        sync(net, np.load(os.path.join(OUT, f"_stdcnn_seed{seed}_w.npz")))
        with torch.no_grad():
            y_t = net(x).numpy()
        y_k = np.load(os.path.join(OUT, f"_stdcnn_seed{seed}_k3.npy"))
        d = float(np.abs(y_t - y_k).max())
        report[f"seed{seed}"] = d
        print("seed", seed, "max abs diff:", d)
    json.dump(report, open(os.path.join(OUT, "stdcnn_seeds.json"), "w"))
