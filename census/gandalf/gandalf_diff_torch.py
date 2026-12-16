# -*- coding: utf-8 -*-
"""GANDALF 差分实验 Phase 1 — torch 端生产脚本（venv_torch2 跑）。
census apply_op 的 HWC 链拷贝 + 九族权重注入（Dense 按 HWC↔native 列置换）+
ConvT 的 TF-same 对称裁剪修正（census 原版 head-crop 只保形状不保值）。
输出 diff_torch_outputs.npz（每对 y）+ diff_torch_errors.json。
设计依据：internal notes（F1-F5a 全部 pilot 实证）。"""
import os, json, glob, re, collections
import numpy as np
import torch
import torch.nn.functional as F

BASE = r".\tools\gandalf_repo\trials\results"
OUT = r".\gandalf"


class GandalfUnsupported(Exception):
    pass


def _pair(v):
    return tuple(v) if isinstance(v, (list, tuple)) else (v, v)


def _conv_out(n, k, s, p, d=1):
    if p == "same":
        return -(-n // s)
    return (n - d * (k - 1) - 1) // s + 1


def _tconv_out(n, k, s, p, d=1):
    if p == "same":
        return n * s
    return (n - 1) * s + d * (k - 1) + 1


def _pool_out(n, k, s, p):
    return -(-n // s) if p == "same" else (n - k) // s + 1


def _hwc2chw(x):
    return x.permute(0, 3, 1, 2)


def _chw2hwc(x):
    return x.permute(0, 2, 3, 1)


def _pad_amount(n, k, s, p, d=1):
    if p == "same":
        out = -(-n // s)
        total = max((out - 1) * s + d * (k - 1) - n + 1, 0)
        return total // 2, total - total // 2
    if p == "valid":
        return 0, 0
    return p, p  # int 对称


_LAMBDA_RE = re.compile(r"^lambda x:[\s\S]+$")
_ELEM = {"Ceil": torch.ceil, "Floor": torch.floor, "Exp": torch.exp,
         "Sqrt": torch.sqrt, "Square": torch.square, "Rsqrt": torch.rsqrt}


def hwc_perm(H, W, C):
    """HWC-flat 序 j → native(CHW)-flat 序 t 的置换数组。"""
    return np.array([c * (H * W) + h * W + w
                     for h in range(H) for w in range(W) for c in range(C)], dtype=np.int64)


def apply_op_w(name, p, cur, x, wt, flat3):
    """census apply_op 拷贝 + wt（该层 pkl 张量字典，ndarray）注入。flat3=紧邻 Flatten 前的 3D 形状（或 None）。"""
    bias = p.get("bias", True)
    Tt = lambda k: torch.tensor(wt[k].astype("float32")) if wt and k in wt else None

    if name == "Softmax":
        d = p.get("dim", -1)
        if d is None:
            d = -1
        return torch.softmax(x.float(), dim=d), list(cur)

    if name == "Dense":
        in_f = p.get("in_features") or cur[-1]
        lin = torch.nn.Linear(in_f, p["out_features"], bias=bias)
        if wt:
            W = wt["weight"].astype("float32")
            if flat3 is not None and int(np.prod(flat3)) == in_f:
                W = W[:, hwc_perm(*flat3)]          # HWC 链 → native 列置换
                flat3 = None                         # 一次性消费：下一个 Dense 不再置换
            lin.weight.data = torch.tensor(W)
            if "bias" in wt and lin.bias is not None:
                lin.bias.data = torch.tensor(wt["bias"].astype("float32"))
        return lin(x.float()), cur[:-1] + [p["out_features"]]

    if name == "Flatten":
        return torch.flatten(x, 1), [int(np.prod(cur))]

    if name in _ELEM:
        return _ELEM[name](x.float()), list(cur)

    if name == "Cast":
        dt = {"float32": torch.float32, "float64": torch.float64, "float": torch.float32,
              "int8": torch.int8, "int16": torch.int16, "int32": torch.int32,
              "int64": torch.int64, "int": torch.int32}[p.get("target_dtype", "float32")]
        return x.to(dt), list(cur)

    if name == "GaussianNoise":
        return x, list(cur)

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
        t = p.get("threshold", 1.0)
        return x.float() * (x.float() > t), list(cur)
    if name == "PReLU":
        if wt and "weight" in wt:
            w = torch.tensor(wt["weight"].astype("float32"))
        else:
            share = p.get("share", False)
            c = cur[-1] if len(cur) == 3 else 1
            w = torch.nn.Parameter(torch.full((1,) if share else (c,), float(p.get("init", 0.25))))
        return F.prelu(x.float(), w.float()), list(cur)

    if name in ("MaxPool2d", "AvgPool2d"):
        k = _pair(p["pool_size"])
        s = _pair(p.get("stride", p["pool_size"]))
        pad = p.get("padding", "valid")
        pt, pb = _pad_amount(cur[0], k[0], s[0], pad)
        pl, pr = _pad_amount(cur[1], k[1], s[1], pad)
        xc = _hwc2chw(x.float())
        if name == "MaxPool2d":
            # TF same 的 max 池化忽略垫值：垫 -inf 等价（手工垫 0 会抬高全负窗）
            if (pt, pb, pl, pr) != (0, 0, 0, 0):
                xc = F.pad(xc, (pl, pr, pt, pb), value=float("-inf"))
            out = F.max_pool2d(xc, k, s)
        else:
            # count_include_pad 只对 avg_pool2d 自身 padding 生效——手工预垫须按真有效数除：
            # sum=avg(垫后)×k²；count=ones 掩码按 0 垫后同池化（掩码垫 0 不是 ones_like！）
            xp = xc
            mask = torch.ones_like(xc)
            if (pt, pb, pl, pr) != (0, 0, 0, 0):
                xp = F.pad(xc, (pl, pr, pt, pb))
                mask = F.pad(mask, (pl, pr, pt, pb), value=0.0)
            kk = k[0] * k[1]
            sum_pool = F.avg_pool2d(xp, k, s) * kk
            cnt_pool = F.avg_pool2d(mask, k, s) * kk
            out = sum_pool / cnt_pool
        out = _chw2hwc(out)
        ns = [_pool_out(cur[0], k[0], s[0], pad), _pool_out(cur[1], k[1], s[1], pad), cur[2]]
        return out, ns

    if name in ("GlobalAvgPool2d", "GlobalMaxPool2d"):
        xc = _hwc2chw(x.float())
        out = xc.mean(dim=(2, 3)) if name == "GlobalAvgPool2d" else xc.amax(dim=(2, 3))
        return out, [cur[2]]

    if name in ("Conv2d", "DepthwiseConv2d", "SeparableConv2d"):
        cin = cur[-1]
        k = _pair(p["kernel_size"])
        st = _pair(p.get("stride", 1))
        d = _pair(p.get("dilation", 1))
        pad = p.get("padding", "valid")
        pt, pb = _pad_amount(cur[0], k[0], st[0], pad, d[0])
        pl, pr = _pad_amount(cur[1], k[1], st[1], pad, d[1])
        xc = _hwc2chw(x.float())
        if (pt, pb, pl, pr) != (0, 0, 0, 0):
            xc = F.pad(xc, (pl, pr, pt, pb))
        if name == "Conv2d":
            groups = 1
            oc = p["out_channels"]
        else:
            dm = p.get("depth_multiplier", 1)
            groups = cin
            oc = cin * dm
        if name == "Conv2d":
            wkey, bkey = "weight", "bias"
        else:
            wkey, bkey = "depthwise_conv.weight", "depthwise_conv.bias"
        conv_w = Tt(wkey)
        out = F.conv2d(xc, conv_w, Tt(bkey), st, 0, d, groups)
        if name == "SeparableConv2d":
            pw_w = wt.get("conv1x1_weight") if wt else None
            if pw_w is None and wt and "conv1x1.weight" in wt:
                pw_w = wt["conv1x1.weight"]
            pw_b = None
            if wt:
                pw_b = wt.get("conv1x1_bias")
                if pw_b is None:
                    pw_b = wt.get("conv1x1.bias")
            out = F.conv2d(out, torch.tensor(np.asarray(pw_w, dtype="float32")),
                           torch.tensor(np.asarray(pw_b, dtype="float32")) if pw_b is not None else None,
                           1, 0, 1, 1)
        out = _chw2hwc(out)
        ns = [_conv_out(cur[0], k[0], st[0], pad, d[0]),
              _conv_out(cur[1], k[1], st[1], pad, d[1]),
              p["out_channels"] if name != "DepthwiseConv2d" else cin * (p.get("depth_multiplier", 1))]
        return out, ns

    if name == "Conv2dTranspose":
        cin = cur[-1]
        k = _pair(p["kernel_size"])
        st = _pair(p.get("stride", 1))
        d = _pair(p.get("dilation", 1))
        pad = p.get("padding", "valid")
        op_pad = p.get("out_padding", 0) if isinstance(p.get("out_padding", 0), int) else 0
        xc = _hwc2chw(x.float())
        pad_int = pad if isinstance(pad, int) else 0
        out = F.conv_transpose2d(xc, Tt("weight"), Tt("bias"),
                                 stride=st, padding=pad_int, output_padding=op_pad, dilation=d, groups=1)
        if pad == "same":
            # TF same：目标 out=in*stride；pad_total=(out-1)s+eff_k-in；front=total//2 对称裁剪
            for ax in (2, 3):
                n_in, s_, d_, k_ = xc.shape[ax], st[ax - 2], d[ax - 2], k[ax - 2]
                eff = d_ * (k_ - 1) + 1
                out_t = n_in * s_
                total = max((out_t - 1) * s_ + eff - n_in, 0)
                front = total // 2
                out = out.narrow(ax, front, out_t)
        out = _chw2hwc(out)
        ns = [_tconv_out(cur[0], k[0], st[0], pad), _tconv_out(cur[1], k[1], st[1], pad),
              p["out_channels"]]
        return out, ns

    if name == "BatchNorm2d":
        bn = torch.nn.BatchNorm2d(cur[-1], eps=p.get("eps", 1e-3),
                                  momentum=p.get("momentum", 0.99),
                                  affine=p.get("affine", True),
                                  track_running_stats=p.get("track_running_stats", True))
        if wt:
            sd = {}
            if "weight" in wt:
                sd["weight"] = torch.tensor(wt["weight"].astype("float32"))
                sd["bias"] = torch.tensor(wt["bias"].astype("float32"))
            if "running_mean" in wt:
                sd["running_mean"] = torch.tensor(wt["running_mean"].astype("float32"))
                sd["running_var"] = torch.tensor(wt["running_var"].astype("float32"))
                sd["num_batches_tracked"] = torch.tensor(0)
            bn.load_state_dict(sd, strict=False)
        bn.eval()
        return _chw2hwc(bn(_hwc2chw(x.float()))), list(cur)

    if name == "LayerNorm2d":
        affine = p.get("affine", True)
        eps = p.get("eps", 1e-3)
        # pkl 权重 (C,H,W) ⇒ GANDALF 原生=全非批维归一化；权重转 (H,W,C) 对齐 HWC 链
        all_dims = wt is not None and "weight" in wt and np.ndim(wt["weight"]) == 3
        shape = tuple(cur) if all_dims else cur[-1]
        ln = torch.nn.LayerNorm(shape, eps=eps, elementwise_affine=affine)
        if wt and "weight" in wt:
            w = wt["weight"].astype("float32")
            b = wt["bias"].astype("float32")
            if all_dims:
                w = np.transpose(w, (1, 2, 0))
                b = np.transpose(b, (1, 2, 0))
            ln.weight.data = torch.tensor(w)
            ln.bias.data = torch.tensor(b)
        return ln(x.float()), list(cur)

    if name == "Dropout":
        return F.dropout(x.float(), p.get("p", 0.5), training=False), list(cur)

    if name == "Resize":
        oh, ow = _pair(p["output_shape"])
        mode = p.get("mode", "bilinear")
        xc = _hwc2chw(x.float())
        out = F.interpolate(xc, size=(oh, ow), mode=mode,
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
            sl.append(slice(bb, None) if ss < 0 else slice(bb, bb + ss))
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


WEIGHTED = {"Dense", "Conv2d", "DepthwiseConv2d", "SeparableConv2d", "Conv2dTranspose",
            "BatchNorm2d", "LayerNorm2d", "PReLU", "Embedding"}


def load_pkl_queue(pkl_path):
    """pkl → [(prefix, {name: np.ndarray})] 按数字序。SepConv 的 conv1x1 归并进同前缀。"""
    sd = torch.load(pkl_path, map_location="cpu", weights_only=False)
    groups = collections.OrderedDict()
    for k, v in sd.items():
        if not k.startswith("layers."):
            continue
        parts = k.split(".")
        prefix = parts[0] + "." + parts[1]
        sub = ".".join(parts[2:])          # weight / bias / depthwise_conv.weight / ...
        groups.setdefault(prefix, {})[sub] = np.asarray(v)
    return list(groups.items())


def run_pair(spec, pkl_path, seed=0):
    rng = np.random.RandomState(seed)
    x = torch.tensor(rng.standard_normal((1,) + tuple(spec["input_shape"])).astype("float32"))
    queue = load_pkl_queue(pkl_path)
    qi = 0
    cur = list(spec["input_shape"])
    flat3 = list(cur) if len(cur) == 3 else None   # 输入 3D 即可作首个 Dense 的置换基准（Flatten 开头型）
    ops = []
    for layer in spec["network"]:
        name = layer["name"]
        p = layer.get("params", {})
        wt = None
        if name in WEIGHTED:
            # 无参化的 LN/BN 不进 GANDALF 的 state_dict——跳过 pop 防队列错位
            skip = (name == "LayerNorm2d" and not p.get("affine", True)) or \
                   (name == "BatchNorm2d" and not p.get("affine", True)
                    and not p.get("track_running_stats", True))
            if not skip:
                if qi >= len(queue):
                    raise GandalfUnsupported(f"pkl 权重不足 @{name}")
                _, wt = queue[qi]
                qi += 1
                if name == "SeparableConv2d" and "conv1x1.weight" in wt:
                    wt = dict(wt)
                    wt["conv1x1_weight"] = wt.pop("conv1x1.weight")
                    if "conv1x1.bias" in wt:
                        wt["conv1x1_bias"] = wt.pop("conv1x1.bias")
        x, cur = apply_op_w(name, p, cur, x, wt, flat3)
        if len(cur) == 3:
            flat3 = list(cur)
        ops.append(name)
    if qi != len(queue):
        raise GandalfUnsupported(f"pkl 权重未用尽 {qi}/{len(queue)}")
    return x.detach().cpu().numpy().astype("float32"), ops, queue


def main():
    outputs, errors, meta = {}, {}, {}
    wdir = os.path.join(OUT, "diff_w")
    os.makedirs(wdir, exist_ok=True)
    for fam in sorted(os.listdir(BASE)):
        fd = os.path.join(BASE, fam)
        if not (os.path.isdir(fd) and "meta" in os.listdir(fd)):
            continue
        tfd = os.path.join(fd, "meta", "tf")
        for f in sorted(os.listdir(tfd)):
            if not f.endswith(".json"):
                continue
            n = f[:-5]
            pkl = os.path.join(fd, "weights", "torch", n, n + ".pkl")
            wtf = os.path.join(fd, "weights", "tf", n)
            if not (os.path.exists(pkl) and os.path.exists(wtf)):
                continue
            key = f"{fam}/{n}"
            rec = json.load(open(os.path.join(tfd, f), encoding="utf-8"))
            try:
                y, ops, qdump = run_pair(rec["json"], pkl)
                outputs[key] = y
                meta[key] = {"rec_type": rec.get("type"), "ops": ops,
                             "out_shape": list(y.shape)}
                flat = {}
                for i, (pfx, d) in enumerate(qdump):
                    for sub, arr in d.items():
                        flat[f"q{i}__{sub}"] = arr
                np.savez(os.path.join(wdir, key.replace("/", "__") + ".npz"), **flat)
            except Exception as e:
                errors[key] = f"{type(e).__name__}: {str(e)[:120]}"
            if (len(outputs) + len(errors)) % 100 == 0:
                print(f"{len(outputs)+len(errors)} done, {len(errors)} err", flush=True)
    np.savez(os.path.join(OUT, "diff_torch_outputs.npz"), **outputs)
    json.dump({"errors": errors, "meta": meta}, open(os.path.join(OUT, "diff_torch_errors.json"), "w", encoding="utf-8"))
    print(f"TOTAL ok={len(outputs)} err={len(errors)}")
    cnt = collections.Counter(e.split(":")[0] for e in errors.values())
    print("error types:", dict(cnt))


if __name__ == "__main__":
    main()
