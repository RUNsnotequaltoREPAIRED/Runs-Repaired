# -*- coding: utf-8 -*-
"""GANDALF Phase 2 共享：保图迁移改写 spec 变换（纯 python，双 venv 可 import）。"""
import copy


def _pair(v):
    return tuple(v) if isinstance(v, (list, tuple)) else (v, v)


def _pad_amount(n, k, s, p, d=1):
    if p == "same":
        out = -(-n // s)
        total = max((out - 1) * s + d * (k - 1) - n + 1, 0)
        return total // 2, total - total // 2
    if p == "valid":
        return 0, 0
    return p, p


def _conv_out(n, k, s):
    return -(-n // s)


def migrate_spec(spec):
    """保图迁移改写（逐条函数恒等、版本迁移语义）：
    Conv 族 padding='same' → ZeroPadding2d(显式)+padding='valid'（显式垫零=迁移改写）；
    Softmax dim 显式化（source-default 显式化，v2.3 白名单型）。
    不改任何带权参数、不改算子集合（只加恒等垫零层）。"""
    sp = copy.deepcopy(spec)
    cur = list(sp["input_shape"])
    new_net = []
    for layer in sp["network"]:
        name, p = layer["name"], dict(layer.get("params", {}))
        if name in ("Conv2d", "DepthwiseConv2d", "SeparableConv2d") and p.get("padding") == "same":
            k = _pair(p["kernel_size"]); st = _pair(p.get("stride", 1)); d = _pair(p.get("dilation", 1))
            pt, pb = _pad_amount(cur[0], k[0], st[0], "same", d[0])
            pl, pr = _pad_amount(cur[1], k[1], st[1], "same", d[1])
            if (pt, pb, pl, pr) != (0, 0, 0, 0):
                new_net.append({"name": "ZeroPadding2d", "params": {"pad": [pt, pb, pl, pr]}})
                cur = [cur[0] + pt + pb, cur[1] + pl + pr, cur[2]]
            p["padding"] = "valid"
        if name == "Softmax" and "dim" not in p:
            p["dim"] = -1
        new_net.append({"name": name, "params": p} if p else {"name": name})
        if name in ("Conv2d", "DepthwiseConv2d", "SeparableConv2d"):
            k = _pair(p["kernel_size"]); st = _pair(p.get("stride", 1))
            oc = p.get("out_channels") or (cur[2] * p.get("depth_multiplier", 1))
            cur = [_conv_out(cur[0], k[0], st[0]), _conv_out(cur[1], k[1], st[1]), oc]
        elif name == "Conv2dTranspose":
            k = _pair(p["kernel_size"]); st = _pair(p.get("stride", 1))
            cur = [cur[0] * st[0], cur[1] * st[1], p["out_channels"]]
        elif name == "ZeroPadding2d":
            pad = p.get("pad")
            if isinstance(pad, (list, tuple)) and len(pad) == 4:
                pt, pb, pl, pr = pad
            else:
                ph, pw = (pad, pad) if not isinstance(pad, (list, tuple)) else pad
                pt, pb, pl, pr = ph, ph, pw, pw
            cur = [cur[0] + pt + pb, cur[1] + pl + pr, cur[2]]
    sp["network"] = new_net
    return sp
