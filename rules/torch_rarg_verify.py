# -*- coding: utf-8 -*-
"""torch R-arg 候选定向重放过滤（CEDAR rarg_verify 的 torch 版）。
对签名差集的热门规则面构造最小合法调用（带旧 kwarg），双端跑：
  真删   = torch2 TypeError unexpected keyword（且 torch1 ok）
  吸收   = torch2 也 ok（**kwargs 吸收/未生效——假阳性剔除）
  改名   = torch2 报 *got an unexpected* 且新名可用的证据
  两端同败 = 构造问题或语料级病（标 probe_bad）"""
import json
import subprocess
import sys

PROBES = {
    # lr_scheduler verbose 全家（14 类，抽 5 代表）
    "StepLR.verbose": "import torch;p=torch.nn.Parameter(torch.randn(1));o=torch.optim.SGD([p],lr=.1);torch.optim.lr_scheduler.StepLR(o,2,gamma=.5,verbose=True)",
    "LambdaLR.verbose": "import torch;p=torch.nn.Parameter(torch.randn(1));o=torch.optim.SGD([p],lr=.1);torch.optim.lr_scheduler.LambdaLR(o,lambda e:.5,verbose=True)",
    "ExponentialLR.verbose": "import torch;p=torch.nn.Parameter(torch.randn(1));o=torch.optim.SGD([p],lr=.1);torch.optim.lr_scheduler.ExponentialLR(o,.9,verbose=True)",
    "ReduceLROnPlateau.verbose": "import torch;p=torch.nn.Parameter(torch.randn(1));o=torch.optim.SGD([p],lr=.1);torch.optim.lr_scheduler.ReduceLROnPlateau(o,verbose=True)",
    "OneCycleLR.verbose": "import torch;p=torch.nn.Parameter(torch.randn(1));o=torch.optim.SGD([p],lr=.1);torch.optim.lr_scheduler.OneCycleLR(o,max_lr=.1,total_steps=10,verbose=True)",
    "CosineAnnealingLR.verbose": "import torch;p=torch.nn.Parameter(torch.randn(1));o=torch.optim.SGD([p],lr=.1);torch.optim.lr_scheduler.CosineAnnealingLR(o,T_max=10,verbose=True)",
    # std/var unbiased（→correction 改名族）
    "Tensor.std.unbiased": "import torch;t=torch.randn(4,4);t.std(unbiased=False)",
    "Tensor.var.unbiased": "import torch;t=torch.randn(4,4);t.var(unbiased=False)",
    "torch.std.unbiased": "import torch;t=torch.randn(4,4);torch.std(t,unbiased=False)",
    # dot other→tensor 改名
    "torch.dot.kwarg_other": "import torch;a=torch.randn(3);b=torch.randn(3);torch.dot(input=a,other=b)",
    "torch.dot.kwarg_tensor": "import torch;a=torch.randn(3);b=torch.randn(3);torch.dot(input=a,tensor=b)",
    # doc 级 *args 名（expand sizes / repeat sizes / tile reps）——kwarg 本就不该过
    "Tensor.expand.sizes": "import torch;t=torch.randn(2,1);t.expand(sizes=(2,3))",
    "Tensor.repeat.sizes": "import torch;t=torch.randn(2,1);t.repeat(sizes=(2,3))",
    "Tensor.tile.reps": "import torch;t=torch.randn(2,2);t.tile(reps=(2,))",
    # hamming_window periodic/alpha/beta
    "hamming_window.kw": "import torch;torch.hamming_window(11,periodic=True,alpha=.54,beta=.46)",
    # eig/symeig/lstsq 族存在性（R-API 面）
    "torch.eig.exists": "import torch;t=torch.randn(3,3);torch.eig(t)",
    "torch.symeig.exists": "import torch;t=torch.randn(3,3);t.symeig()",
    "torch.lstsq.exists": "import torch;a=torch.randn(3,2);b=torch.randn(3,3);torch.lstsq(a,b)",
    "Tensor.qr.exists": "import torch;t=torch.randn(3,3);t.qr()",
    # R-API 真删六件套存在性
    "dist.all_gather_multigpu.exists": "import torch;torch.distributed.all_gather_multigpu",
    "dist.reduce_multigpu.exists": "import torch;torch.distributed.reduce_multigpu",
    "onnx.export_to_pretty.exists": "import torch;torch.onnx.export_to_pretty_string",
    # allclose rtol/atol/equal_nan（R-default 候选，docstring 面）inspect 实测
    "allclose.kw": "import torch;a=torch.randn(3);b=torch.randn(3);torch.allclose(a,b,rtol=1e-5,atol=1e-8,equal_nan=True)",
    # chunk dim / combinations r / with_replacement（R-default docstring 候选）
    "chunk.kw": "import torch;t=torch.randn(6,4);torch.chunk(t,2,dim=1)",
    "combinations.kw": "import torch;t=torch.randn(3,2);torch.combinations(t.flatten(),r=2,with_replacement=True)",
}

PYS = {"torch1": r".venv_torch1\Scripts\python.exe",
       "torch2": r".venv_torch2\Scripts\python.exe"}


def run(py, code):
    p = subprocess.run([py, "-I", "-c", code], capture_output=True, text=True,
                       timeout=120, creationflags=0x08000000)
    out = (p.stdout + p.stderr).strip()
    return p.returncode, out[-400:]


def main():
    res = {}
    for name, code in PROBES.items():
        res[name] = {}
        for side, py in PYS.items():
            try:
                rc, out = run(py, code)
                res[name][side] = {"rc": rc, "out": out}
            except subprocess.TimeoutExpired:
                res[name][side] = {"rc": None, "out": "TIMEOUT"}
        r1, r2 = res[name]["torch1"], res[name]["torch2"]
        if r1["rc"] == 0 and r2["rc"] != 0:
            verdict = "真删/真改" if "unexpected keyword" in r2["out"] or "required" in r2["out"] else "行为变更"
        elif r1["rc"] == 0 and r2["rc"] == 0:
            verdict = "吸收/无害"
        elif r1["rc"] != 0 and r2["rc"] != 0:
            verdict = "两端同败(probe_bad或固有)"
        else:
            verdict = "源端败(语料病)"
        print(f"{verdict:18s} {name}")
        res[name]["verdict"] = verdict
    json.dump(res, open(r"torch_axis\rarg_verified.json", "w",
                        encoding="utf-8"), ensure_ascii=False, indent=1)
    print("-> torch_axis\\rarg_verified.json")


if __name__ == "__main__":
    main()
