# -*- coding: utf-8 -*-
"""GANDALF torch 半边 census：879 mirror spec × torch 直建重放。

语义口径（与 gandalf_k3_builder.py 孪生对齐，k3 版为语义考据权威）：
- input_shape = HWC（BatchNorm num_features=末位实证）→ 张量全程 HWC 流；
  conv/pool/batchnorm 族算子内部 permute NCHW 适配（torch 原生布局）
- dim/perm/Reshape/Slice 等 = 含 batch 0-based tensor-space（K3 版 MAPPING_NOTES 实证），
  HWC 流上与 tf 语义逐位一致 → spec dim 直用
- conv/pool same=ceil、tconv same=n*s：复刻 K3 _conv_out/_pool_out/_tconv_out 公式
- GaussianNoise/Dropout：census 在 eval 口径 → 恒等（训练期行为另测）
- mapping_gap（GandalfUnsupported）与语料 invalid 分开计

用法：
  & .\.venv_torch2\Scripts\python.exe -I gandalf_torch_census.py torch2
  & .\.venv_torch1\Scripts\python.exe -I gandalf_torch_census.py torch1
"""
import glob
import json
import math
import os
import re
import sys

import torch
import torch.nn.functional as F

SIDE = sys.argv[1] if len(sys.argv) > 1 else "torch2"
OUT = rf".\torch_axis\gandalf_torch_census_{SIDE}.json"
SPEC_GLOB = r".\tools\gandalf_repo\trials\results\*\meta\torch\*.json"

_LAMBDA_RE = re.compile(r"^lambda\s+x\s*:\s*[\w\s+\-*/().,]*$")


class GandalfUnsupported(Exception):
    pass


def _pair(v):
    return tuple(v) if isinstance(v, (list, tuple)) else (v, v)


def _conv_out(n, k, s, p, d=1):
    if p == "same":
        return -(-n // s)
    if p == "valid":
        p = 0
    return (n + 2 * p - d * (k - 1) - 1) // s + 1


def _tconv_out(n, k, s, p):
    return n * s if p == "same" else (n - 1) * s - 2 * (p or 0) + k


def _pool_out(n, k, s, p):
    if p == "same":
        return -(-n // s)
    if p == "valid":
        p = 0
    return (n + 2 * p - k) // s + 1


def _hwc2chw(x):
    if x.dim() == 4:
        return x.permute(0, 3, 1, 2)
    raise GandalfUnsupported(f"hwc2chw on rank {x.dim() - 1}")


def _chw2hwc(x):
    if x.dim() == 4:
        return x.permute(0, 2, 3, 1)
    raise GandalfUnsupported(f"chw2hwc on rank {x.dim() - 1}")


def _pad_amount(n, k, s, p, d=1):
    """'same' 的不对称 pad（右/下多补）——复刻 TF SAME。返回 (before, after)。"""
    if p != "same":
        return 0, 0
    eff = d * (k - 1) + 1
    total = max((math.ceil(n / s) - 1) * s + eff - n, 0)
    return total // 2, total - total // 2


# ---------------- op 构造：name -> fn(params, cur_shape, x) -> (x', next_shape) ----------------

def apply_op(name, p, cur, x):
    bias = p.get("bias", True)

    if name == "Softmax":
        d = p.get("dim", -1)
        if d is None:
            d = -1
        return torch.softmax(x.float(), dim=d), list(cur)

    if name == "Dense":
        in_f = p.get("in_features") or cur[-1]
        lin = torch.nn.Linear(in_f, p["out_features"], bias=bias)
        with torch.no_grad():
            pass
        return lin(x.float()), cur[:-1] + [p["out_features"]]

    if name == "Flatten":
        return torch.flatten(x, 1), [int(torch.tensor(cur).prod().item())]

    _ELEM = {"Ceil": torch.ceil, "Floor": torch.floor, "Exp": torch.exp,
             "Sqrt": torch.sqrt, "Square": torch.square, "Rsqrt": torch.rsqrt}
    if name in _ELEM:
        return _ELEM[name](x.float()), list(cur)

    if name == "Cast":
        dt = {"float32": torch.float32, "float64": torch.float64, "float": torch.float32,
              "int8": torch.int8, "int16": torch.int16, "int32": torch.int32,
              "int64": torch.int64, "int": torch.int32}[p.get("target_dtype", "float32")]
        return x.to(dt), list(cur)

    if name == "GaussianNoise":
        return x, list(cur)  # eval 口径恒等（训练期噪声另测）

    if name in ("ReLU", "Sigmoid", "Tanh"):
        fn = {"ReLU": F.relu, "Sigmoid": torch.sigmoid, "Tanh": torch.tanh}[name]
        return fn(x.float()), list(cur)
    if name == "ReLU6":
        return F.relu6(x.float()), list(cur)
    if name == "SeLU":
        return F.selu(x.float()), list(cur)
    if name == "ELU":
        return F.elu(x.float(), alpha=p.get("alpha", 1.0)), list(cur)
    if name == "LeakyReLU":
        return F.leaky_relu(x.float(), p.get("alpha", 0.3)), list(cur)
    if name == "Threshold":
        # TF ThresholdedReLU：x>θ ? x : 0（≠torch.nn.Threshold 的 value 替换语义）
        t = p.get("threshold", 1.0)
        return x.float() * (x.float() > t), list(cur)
    if name == "PReLU":
        share = p.get("share", False)
        c = cur[-1] if len(cur) == 3 else 1
        w = torch.nn.Parameter(torch.full((1,) if share else (c,), float(p.get("init", 0.25))))
        return F.prelu(x.float(), w), list(cur)

    if name in ("MaxPool2d", "AvgPool2d"):
        k = _pair(p["pool_size"])
        s = _pair(p.get("stride", p["pool_size"]))
        pad = p.get("padding", "valid")
        pt, pb = _pad_amount(cur[0], k[0], s[0], pad)
        pl, pr = _pad_amount(cur[1], k[1], s[1], pad)
        pad4 = (pl, pr, pt, pb)
        xc = _hwc2chw(x.float())
        if pad4 != (0, 0, 0, 0):
            xc = F.pad(xc, pad4)
        if name == "MaxPool2d":
            out = F.max_pool2d(xc, k, s)
        else:
            out = F.avg_pool2d(xc, k, s, count_include_pad=False)
        out = _chw2hwc(out)
        ns = [_pool_out(cur[0], k[0], s[0], pad), _pool_out(cur[1], k[1], s[1], pad), cur[2]]
        return out, ns

    if name in ("GlobalAvgPool2d", "GlobalMaxPool2d"):
        xc = _hwc2chw(x.float())
        out = xc.mean(dim=(2, 3)) if name == "GlobalAvgPool2d" else xc.amax(dim=(2, 3))
        return out, [cur[2]]

    if name == "Conv2d":
        cin = cur[-1]
        k = _pair(p["kernel_size"])
        st = _pair(p.get("stride", 1))
        d = _pair(p.get("dilation", 1))
        pad = p.get("padding", "valid")
        pt, pb = _pad_amount(cur[0], k[0], st[0], pad, d[0])
        pl, pr = _pad_amount(cur[1], k[1], st[1], pad, d[1])
        conv = torch.nn.Conv2d(cin, p["out_channels"], k, st, 0, d, 1, bias=bias)
        xc = _hwc2chw(x.float())
        xc = F.pad(xc, (pl, pr, pt, pb))
        out = _chw2hwc(conv(xc))
        ns = [_conv_out(cur[0], k[0], st[0], pad, d[0]),
              _conv_out(cur[1], k[1], st[1], pad, d[1]), p["out_channels"]]
        return out, ns

    if name == "DepthwiseConv2d":
        cin = cur[-1]
        dm = p.get("depth_multiplier", 1)
        k = _pair(p["kernel_size"])
        st = _pair(p.get("stride", 1))
        d = _pair(p.get("dilation", 1))
        pad = p.get("padding", "valid")
        pt, pb = _pad_amount(cur[0], k[0], st[0], pad, d[0])
        pl, pr = _pad_amount(cur[1], k[1], st[1], pad, d[1])
        conv = torch.nn.Conv2d(cin, cin * dm, k, st, 0, d, cin, bias=bias)
        xc = _hwc2chw(x.float())
        xc = F.pad(xc, (pl, pr, pt, pb))
        out = _chw2hwc(conv(xc))
        ns = [_conv_out(cur[0], k[0], st[0], pad, d[0]),
              _conv_out(cur[1], k[1], st[1], pad, d[1]), cin * dm]
        return out, ns

    if name == "SeparableConv2d":
        cin = cur[-1]
        dm = p.get("depth_multiplier", 1)
        k = _pair(p["kernel_size"])
        st = _pair(p.get("stride", 1))
        d = _pair(p.get("dilation", 1))
        pad = p.get("padding", "valid")
        pt, pb = _pad_amount(cur[0], k[0], st[0], pad, d[0])
        pl, pr = _pad_amount(cur[1], k[1], st[1], pad, d[1])
        dw = torch.nn.Conv2d(cin, cin * dm, k, st, 0, d, cin, bias=bias)
        pw = torch.nn.Conv2d(cin * dm, p["out_channels"], 1, 1, 0, 1, 1, bias=bias)
        xc = _hwc2chw(x.float())
        xc = F.pad(xc, (pl, pr, pt, pb))
        out = _chw2hwc(pw(dw(xc)))
        ns = [_conv_out(cur[0], k[0], st[0], pad, d[0]),
              _conv_out(cur[1], k[1], st[1], pad, d[1]), p["out_channels"]]
        return out, ns

    if name == "Conv2dTranspose":
        cin = cur[-1]
        k = _pair(p["kernel_size"])
        st = _pair(p.get("stride", 1))
        d = _pair(p.get("dilation", 1))
        pad = p.get("padding", "valid")
        op_pad = p.get("out_padding", 0)
        conv = torch.nn.ConvTranspose2d(cin, p["out_channels"], kernel_size=k, stride=st,
                                        padding=0 if pad == "same" else (pad if isinstance(pad, int) else 0),
                                        output_padding=op_pad if isinstance(op_pad, int) else 0,
                                        dilation=d, groups=1, bias=bias)
        xc = _hwc2chw(x.float())
        out = _chw2hwc(conv(xc))
        tgt = [_tconv_out(cur[0], k[0], st[0], pad), _tconv_out(cur[1], k[1], st[1], pad)]
        # 对齐 same 语义目标形状（多裁少补；HWC 上 H/W 在第 1/2 维）
        if list(out.shape[1:3]) != tgt:
            out = out[:, :tgt[0], :tgt[1]]
            ns = tgt + [p["out_channels"]]
            if out.shape[1] < tgt[0] or out.shape[2] < tgt[1]:
                dh = tgt[0] - out.shape[1]
                dw_ = tgt[1] - out.shape[2]
                out = F.pad(out, (0, 0, 0, dw_, 0, dh))
            return out, ns
        return out, tgt + [p["out_channels"]]

    if name == "BatchNorm2d":
        bn = torch.nn.BatchNorm2d(cur[-1], eps=p.get("eps", 1e-3),
                                  momentum=p.get("momentum", 0.99),
                                  affine=p.get("affine", True),
                                  track_running_stats=p.get("track_running_stats", True))
        bn.eval()  # census=eval 口径（running stats 未累积，用初始 mean0/var1）
        return _chw2hwc(bn(_hwc2chw(x.float()))), list(cur)

    if name == "LayerNorm2d":
        ln = torch.nn.LayerNorm(cur[-1], eps=p.get("eps", 1e-3),
                                elementwise_affine=p.get("affine", True))
        return ln(x.float()), list(cur)

    if name == "Dropout":
        return F.dropout(x.float(), p.get("p", 0.5), training=False), list(cur)

    if name == "Resize":
        oh, ow = _pair(p["output_shape"])
        mode = p.get("mode", "bilinear")
        xc = _hwc2chw(x.float())
        out = F.interpolate(xc, size=(oh, ow), mode=mode if mode != "bicubic" else "bicubic",
                            align_corners=False if mode != "nearest" else None)
        return _chw2hwc(out), [oh, ow, cur[2]]

    if name == "Upsample2d":
        sf = _pair(p["scale_factor"])
        mode = p.get("mode", "nearest")
        xc = _hwc2chw(x.float())
        out = F.interpolate(xc, scale_factor=list(sf), mode=mode,
                            align_corners=False if mode != "nearest" else None)
        return _chw2hwc(out), [cur[0] * sf[0], cur[1] * sf[1], cur[2]]

    if name == "ZeroPadding2d":
        pad = p["pad"]
        if isinstance(pad, (list, tuple)) and len(pad) == 4:
            pt, pb, pl, pr = pad
        else:
            ph, pw = _pair(pad)
            pt, pb, pl, pr = ph, ph, pw, pw
        # HWC 张量：F.pad 从最后一维（C）向前——C 不动，W/H 依次
        out = F.pad(x.float(), (0, 0, pl, pr, pt, pb))
        return out, [cur[0] + pt + pb, cur[1] + pl + pr, cur[2]]

    if name == "CropAndResize":
        oh, ow = _pair(p["output_shape"])
        top, left, hgt, wid = p["top"], p["left"], p["height"], p["width"]
        mode = "nearest" if p.get("mode", "bilinear") == "nearest" else "bilinear"
        H, W, C = cur
        crop = torch.zeros(1, hgt, wid, C)
        t0, l0 = max(top, 0), max(left, 0)
        t1, l1 = min(top + hgt, H), min(left + wid, W)
        if t1 > t0 and l1 > l0:
            crop[:, t0 - top:t1 - top, l0 - left:l1 - left] = x.float()[:, t0:t1, l0:l1]
        xc = _hwc2chw(crop)
        out = F.interpolate(xc, size=(oh, ow), mode=mode,
                            align_corners=False if mode != "nearest" else None)
        return _chw2hwc(out), [oh, ow, C]

    if name in ("ReduceSum", "ReduceMean", "ReduceMax", "ReduceProd"):
        d = p.get("dim")
        keep = p.get("keep_dims", False)
        fn = {"ReduceSum": torch.sum, "ReduceMean": torch.mean,
              "ReduceMax": torch.amax, "ReduceProd": torch.prod}[name]
        xf = x.float()
        if d is None:
            return fn(xf, keepdim=keep), ([1] if keep else [])
        if d == -1:
            d = x.dim() - 1
        ns = list(cur)
        if keep:
            ns[d - 1 if d > 0 else 0] = 1
        else:
            del ns[d - 1]
        return fn(xf, dim=d, keepdim=keep), ns

    if name == "BiasAdd":
        return x.float() + p["bias"], list(cur)

    if name == "Gather":
        idx = p["index"]
        d = p.get("dim", -1)
        if d == -1:
            d = x.dim() - 1
        t = torch.as_tensor(idx, dtype=torch.long)
        out = torch.index_select(x.float(), d, t)
        ns = list(cur)
        ns[d - 1 if d > 0 else 0] = len(idx) if isinstance(idx, (list, tuple)) else 1
        return out, ns

    if name == "Tile":
        mult = list(p["multiples"])
        if len(mult) == len(cur):
            mult = [1] + mult
        out = x.float().repeat(mult)
        return out, [c * m for c, m in zip(cur, mult[1:])]

    if name == "Slice":
        begin, size = list(p["begin"]), list(p["size"])
        if len(begin) == len(cur) + 1:
            s2 = [-1] + [min(max(sz, 0), max(c - b, 0)) for b, sz, c in zip(begin[1:], size[1:], cur)]
            ns = s2[1:]
            b, s = begin, s2
        elif len(begin) == len(cur):
            s2 = [min(max(sz, 0), max(c - b, 0)) for b, sz, c in zip(begin, size, cur)]
            ns = s2
            b, s = [-1] + begin, [-1] + s2
        else:
            raise ValueError(f"Slice begin len {len(begin)} vs rank {len(cur)}")
        sl = []
        for bb, ss in zip(b, s):
            if ss < 0:
                sl.append(slice(bb, None))
            else:
                sl.append(slice(bb, bb + ss))
        return x.float()[tuple(sl)], ns

    if name == "StridedSlice":
        begin, end = list(p["begin"]), list(p["end"])
        st = list(p.get("stride", [1] * len(begin)))
        if len(begin) == len(cur) + 1:
            tri = list(zip(begin[1:], end[1:], st[1:], cur))
            pre = slice(begin[0], end[0], st[0])
        elif len(begin) == len(cur):
            tri = list(zip(begin, end, st, cur))
            pre = None
        else:
            raise ValueError(f"StridedSlice begin len {len(begin)} vs rank {len(cur)}")
        sl = [] if pre is None else [pre]
        for b_, e_, s_, c_ in tri:
            e2 = min(e_, c_) if e_ >= 0 else c_
            sl.append(slice(b_, e2, s_))
        ns = [-(-max(min(e_, c_) - b_, 0) // s_) for b_, e_, s_, c_ in tri]
        return x.float()[tuple(sl)], ns

    if name == "Squeeze":
        d = p["dim"]
        if d == -1:
            d = x.dim() - 1
        if x.shape[d] != 1:
            raise ValueError(f"Squeeze dim={d} on {list(x.shape)} 非 1 维")
        ns = [c for i, c in enumerate(list(x.shape)) if i != d][1:]
        return x.float().squeeze(d), ns

    if name == "Unsqueeze":
        d = p["dim"]
        if d == -1:
            d = x.dim()
        return x.float().unsqueeze(d), list(x.shape[1:])

    if name == "Reshape":
        tgt = list(p["output_shape"])
        out = x.reshape(list(x.shape[:1]) + tgt)
        return out, tgt

    if name == "Transpose":
        perm = list(p["output_shape"])
        rank_t = len(cur) + 1
        if len(perm) == rank_t and sorted(perm) == list(range(rank_t)):
            return x.float().permute(perm), [cur[perm[i] - 1] for i in range(1, rank_t)]
        if len(perm) == len(cur) and sorted(perm) == list(range(1, rank_t)):
            pre = [0] + perm
            return x.float().permute(pre), [cur[perm[i] - 1] for i in range(len(perm))]
        raise ValueError(f"Transpose 非法 perm {perm} vs {cur}")

    if name == "Lambda":
        body = p.get("function", "")
        if not isinstance(body, str) or not _LAMBDA_RE.match(body.strip()):
            raise GandalfUnsupported(f"Lambda 非纯算术: {str(body)[:60]}")
        fn = eval(body.strip(), {"__builtins__": {}}, {})
        return fn(x.float()), list(p.get("output_shape", cur)) if isinstance(p.get("output_shape"), list) else list(cur)

    if name == "Repeat":
        n = p["n"]
        out = x.float().unsqueeze(1).repeat(1, n, 1)
        return out, [n] + cur

    if name == "Embedding":
        emb = torch.nn.Embedding(p["input_dim"], p["output_dim"])
        return emb(x.long()), list(cur[:-1]) + [p["output_dim"]]

    raise GandalfUnsupported(f"未知算子 {name}")


def run_spec(spec):
    """急切直建+前向。返回 (ok, out_shape, err)。"""
    shape = (1,) + tuple(spec["input_shape"])
    first = spec["network"][0]["name"] if spec["network"] else None
    if first == "Embedding":
        idim = spec["network"][0]["params"]["input_dim"]
        x = torch.randint(0, idim, shape)
    else:
        x = torch.randn(shape)
    cur = list(spec["input_shape"])
    branch = {}
    for i, layer in enumerate(spec["network"]):
        if "index" in layer:
            if layer["index"] not in branch:
                raise ValueError(f"index={layer['index']} 无 branch_to")
            saved_x, saved_s = branch[layer["index"]]
            if list(x.shape[1:]) == saved_s:
                x = x.float() + saved_x
            else:
                raise GandalfUnsupported("残差形状不齐（Bottleneck 未实现于 torch 版；语料 0 次跳连）")
        x, cur = apply_op(layer["name"], layer.get("params", {}), cur, x)
        if "branch_to" in layer:
            branch[layer["branch_to"]] = (x.float(), list(x.shape[1:]))
    return True, list(x.shape), None


def main():
    torch.manual_seed(0)
    specs = sorted(glob.glob(SPEC_GLOB))
    print(f"[{SIDE}] {len(specs)} torch specs, torch={torch.__version__}")
    entries = []
    if os.path.exists(OUT):
        prev = json.load(open(OUT, encoding="utf-8"))
        done = {e["spec"] for e in prev["entries"]}
        entries = prev["entries"]
        print(f"resume: {len(done)} done")
    else:
        done = set()
    for i, path in enumerate(specs):
        rel = path.split("results" + os.sep)[1]
        if rel in done:
            continue
        rec = {"spec": rel}
        try:
            d = json.load(open(path, encoding="utf-8"))
            spec = d.get("json", d)
            ok, oshape, _ = run_spec(spec)
            rec.update(state="ok", out_shape=oshape, rec_type=d.get("type"))
        except GandalfUnsupported as e:
            rec.update(state="mapping_gap", err=str(e)[:200], rec_type=d.get("type") if isinstance(d, dict) else None)
        except Exception as e:
            import traceback
            rec.update(state="invalid", err=f"{type(e).__name__}: {e}"[:250],
                       tb=traceback.format_exc().splitlines()[-1][:200])
        entries.append(rec)
        if (i + 1) % 100 == 0:
            json.dump({"side": SIDE, "torch": torch.__version__, "entries": entries},
                      open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
            from collections import Counter
            print(f"  [{i+1}/{len(specs)}] {dict(Counter(e['state'] for e in entries))}", flush=True)
    json.dump({"side": SIDE, "torch": torch.__version__, "entries": entries},
              open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
    from collections import Counter
    print(f"[{SIDE}] DONE {dict(Counter(e['state'] for e in entries))} -> {OUT}")


if __name__ == "__main__":
    main()
