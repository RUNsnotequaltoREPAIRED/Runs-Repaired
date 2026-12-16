# -*- coding: utf-8 -*-
"""GANDALF JSON spec -> Keras3 Functional 直建器。

背景：GANDALF repo 的 interpreter 核心（ops.* 包 / *_interpreter.py / bottleneck.py）
从未上传（只剩 __init__.py 空壳），故按 network_dictionary.py 声明的算子契约
自建映射。语义缺口全部记入 MAPPING_NOTES（census 报告引用，不当 invalid）。

branch/index 语义（考据自 src/model_json.py 的 TF 分支，权威残件）：
  - layer 带 branch_to=X：该层输出存入槽 X
  - layer 带 index=X（须晚于 branch_to=X）：执行本层算子前，当前输出与槽 X 相加；
    形状不一致时插入 Bottleneck（ResNet 式 1x1 conv + 池化对齐，自实现）
"""
import sys
import numpy as np

sys.path.insert(0, r".")
from custom_layers import ThresholdedReLU  # K3 删除层复刻

import keras
import tensorflow as tf
from keras import layers

# 算子/参数映射不进 K3 的语义缺口（报告引用；不算语料 invalid）
MAPPING_NOTES = {
    "dim/tensor_space": "语料实证：dim 及 Slice/Reshape/Transpose 的 list 均为含 batch 的 0-based tensor-space 语义（Reshape 目标含 batch 元素、Transpose.output_shape 实为 perm）。tensor_space 字段本身恒 4（秩声明），按 tensor-space 解释统一处理",
    "Conv2dTranspose.out_padding": "torch 概念，keras 转置卷积输出形状自动确定，忽略（out_padding≠0 时与 torch 输出形状可能不同=TF 侧语义）",
    "SeparableConv*.depth_multiplier!=1": "keras SeparableConv 固定 1；非 1 时组合映射 DepthwiseConv(dm)+Conv1x1(out)",
    "BatchNorm*.track_running_stats=False": "keras BatchNormalization 恒跟踪 running stats，无法表达（语料实证恒 True）",
    "channel_stay": "torch NCHW 布局概念；语料 0 次使用，忽略",
    "Lambda.function": "语料实证 5 种纯算术 lambda x: 表达式；regex 白名单+无 builtins eval 安全解析",
    "RNN 族 return_sequences": "按 keras 默认 False（语料 0 次使用 RNN 族）",
    "Bottleneck": "语料 0 次残差跳连；实现保留（4D 下采样 1x1Conv+Crop，其余投影）",
}

import re

_LAMBDA_RE = re.compile(r"^lambda\s+x\s*:\s*[\w\s+\-*/().,]*$")


def _taxis(dim, rank):
    """tensor-space dim（含 batch 0-based）-> feature-space 0-based 轴。返回 None=指向 batch。"""
    if dim == 0:
        return None
    if dim == -1 or dim == rank + 1:
        return rank - 1  # 最后一维（通道）
    return dim - 1


class GandalfUnsupported(Exception):
    """算子/参数组合无法忠实映射（mapping_gap，与语料 invalid 分开计）。"""


def _dil(p, i=0):
    """dilation 归一化：语料实证可为 int 或 list（[1,1]）；取第 i 维分量为标量。"""
    d = p.get("dilation", 1)
    if isinstance(d, (list, tuple)):
        return d[i] if i < len(d) else d[-1]
    return d


def _conv_out(n, k, s, p, d=1):
    """d=dilation：有效核 (k-1)*d+1（181.json 实证 dilation=15 时核>spatial）。"""
    k_eff = (k - 1) * d + 1 if k > 1 else k
    if p == "same":
        return -(-n // s)  # keras same 卷积：ceil(n/s)
    return (n - k_eff) // s + 1


def _tconv_out(n, k, s, p):
    return n * s if p == "same" else (n - 1) * s + k


def _pool_out(n, k, s, p):
    if p == "same":
        return -(-n // s)
    return (n - k) // s + 1


def _as_pair(v):
    return tuple(v) if isinstance(v, (list, tuple)) else (v, v)


class Bottleneck(layers.Layer):
    """残差分支形状对齐（repo 残缺，自实现）：支路投影到主路形状后相加（ResNet 惯例）。
    子层全部在 __init__ 预建（K3 禁止 call 内建层）。"""

    def __init__(self, main_shape, branch_shape):
        super().__init__()
        self.main_shape, self.branch_shape = list(main_shape), list(branch_shape)
        m, b = self.main_shape, self.branch_shape
        self._same = (m == b)
        self._conv = self._pool = self._crop = None
        self._flatten = self._dense = self._reshape = None
        if not self._same:
            m, b = self.main_shape, self.branch_shape
            if len(m) == len(b) == 3 and b[0] >= m[0] and b[1] >= m[1]:
                # 4D 下采样：1x1 Conv(stride) + Crop 余数（ResNet projection shortcut）
                sh = max(b[0] // m[0], 1)
                sw = max(b[1] // m[1], 1)
                self._conv = layers.Conv2D(m[2], 1, strides=(sh, sw), padding="same")
                h1, w1 = -(-b[0] // sh), -(-b[1] // sw)  # same padding 向上取整
                self._crop = layers.Cropping2D(((0, h1 - m[0]), (0, w1 - m[1])))
            else:
                self._flatten = layers.Flatten()
                fb, fm = int(np.prod(b)), int(np.prod(m))
                if fb != fm:
                    self._dense = layers.Dense(fm)
                self._reshape = layers.Reshape(m)

    def call(self, inputs):
        x, skip = inputs
        if self._same:
            return x + skip
        if self._conv is not None:
            skip = self._conv(skip)
            skip = self._crop(skip)
        else:
            skip = self._flatten(skip)
            if self._dense is not None:
                skip = self._dense(skip)
            skip = self._reshape(skip)
        return x + skip

    def get_config(self):
        return {**super().get_config(), "main_shape": self.main_shape, "branch_shape": self.branch_shape}


def _act(name):
    return layers.Activation(name)


# ---------------- 算子映射表：name -> fn(params, shape) -> (callable, next_shape) ----------------

def build_op(layer_name, params, cur):
    """cur=当前 shape（无 batch）。返回 (apply: tensor->tensor, next_shape)。"""
    p = params
    bias = p.get("bias", True)

    if layer_name == "Conv1d":
        k, s = p["kernel_size"], p.get("stride", 1)
        pad = p.get("padding", "valid")
        op = layers.Conv1D(p["out_channels"], k, strides=s, padding=pad,
                           dilation_rate=_dil(p), use_bias=bias)
        return op, [_conv_out(cur[0], k, s, pad, _dil(p)), p["out_channels"]]

    if layer_name in ("Conv2d", "Conv3d"):
        rank = 2 if layer_name == "Conv2d" else 3
        cls = {2: layers.Conv2D, 3: layers.Conv3D}[rank]
        k = p["kernel_size"]
        s = p.get("stride", 1)
        pad = p.get("padding", "valid")
        stuple = _as_pair(s) if rank == 2 else (tuple(s) if isinstance(s, list) else (s,) * 3)
        ktuple = tuple(k) if isinstance(k, list) else (k,) * rank
        op = cls(p["out_channels"], ktuple, strides=stuple, padding=pad,
                 dilation_rate=p.get("dilation", 1), use_bias=bias)
        if rank == 2:
            ns = [_conv_out(cur[0], ktuple[0], stuple[0], pad, _dil(p, 0)),
                  _conv_out(cur[1], ktuple[1], stuple[1], pad, _dil(p, 1)), p["out_channels"]]
        else:
            ns = [_conv_out(cur[i], ktuple[i], stuple[i], pad, _dil(p, i)) for i in range(3)] + [p["out_channels"]]
        return op, ns

    if layer_name in ("Conv2dTranspose", "Conv3dTranspose"):
        rank = 2 if layer_name == "Conv2dTranspose" else 3
        cls = {2: layers.Conv2DTranspose, 3: layers.Conv3DTranspose}[rank]
        k = p["kernel_size"]
        s = p.get("stride", 1)
        pad = p.get("padding", "valid")
        ktuple = tuple(k) if isinstance(k, list) else (k,) * rank
        stuple = tuple(s) if isinstance(s, list) else (s,) * rank
        op = cls(p["out_channels"], ktuple, strides=stuple, padding=pad,
                 dilation_rate=p.get("dilation", 1), use_bias=bias)
        ns = [_tconv_out(cur[i], ktuple[i], stuple[i], pad) for i in range(rank)] + [p["out_channels"]]
        return op, ns

    if layer_name in ("DepthwiseConv1d", "DepthwiseConv2d"):
        cls = layers.DepthwiseConv1D if layer_name.endswith("1d") else layers.DepthwiseConv2D
        rank = 1 if layer_name.endswith("1d") else 2
        k = p["kernel_size"]
        s = p.get("stride", 1)
        pad = p.get("padding", "valid")
        dm = p.get("depth_multiplier", 1)
        ktuple = tuple(k) if isinstance(k, list) else k
        op = cls(ktuple, strides=s, padding=pad, dilation_rate=p.get("dilation", 1),
                 depth_multiplier=dm, use_bias=bias)
        c_out = cur[-1] * dm
        if rank == 1:
            ns = [_conv_out(cur[0], ktuple if isinstance(ktuple, int) else ktuple[0], s, pad, _dil(p)), c_out]
        else:
            kh, kw = _as_pair(k)
            sh, sw = _as_pair(s)
            ns = [_conv_out(cur[0], kh, sh, pad, _dil(p, 0)), _conv_out(cur[1], kw, sw, pad, _dil(p, 1)), c_out]
        return op, ns

    if layer_name in ("SeparableConv1d", "SeparableConv2d"):
        dm = p.get("depth_multiplier", 1)
        rank = 1 if layer_name.endswith("1d") else 2
        k = p["kernel_size"]
        s = p.get("stride", 1)
        pad = p.get("padding", "valid")
        use_dm = dm if dm != 1 else 1
        if dm == 1:
            cls = layers.SeparableConv1D if rank == 1 else layers.SeparableConv2D
            op = cls(p["out_channels"], k, strides=s, padding=pad,
                     dilation_rate=p.get("dilation", 1), use_bias=bias)
        else:
            # 组合映射：Depthwise(dm) + 1x1 Conv（keras SeparableConv 固定 dm=1）
            dw_cls = layers.DepthwiseConv1D if rank == 1 else layers.DepthwiseConv2D
            dw = dw_cls(k, strides=s, padding=pad, dilation_rate=p.get("dilation", 1),
                        depth_multiplier=dm, use_bias=bias)
            pw_cls = layers.Conv1D if rank == 1 else layers.Conv2D
            pw = pw_cls(p["out_channels"], 1, use_bias=bias)

            def _sep(x, dw=dw, pw=pw):
                return pw(dw(x))
            op = layers.Lambda(_sep)
            use_dm = dm
        if rank == 1:
            ns = [_conv_out(cur[0], k if isinstance(k, int) else k[0], s, pad, _dil(p)), p["out_channels"]]
        else:
            kh, kw = _as_pair(k)
            sh, sw = _as_pair(s)
            ns = [_conv_out(cur[0], kh, sh, pad, _dil(p, 0)), _conv_out(cur[1], kw, sw, pad, _dil(p, 1)), p["out_channels"]]
        return op, ns

    if layer_name in ("BatchNorm1d", "BatchNorm2d", "BatchNorm3d"):
        affine = p.get("affine", True)
        op = layers.BatchNormalization(epsilon=p.get("eps", 1e-3), momentum=p.get("momentum", 0.99),
                                       center=affine, scale=affine)
        return op, list(cur)

    if layer_name in ("LayerNorm1d", "LayerNorm2d", "LayerNorm3d"):
        affine = p.get("affine", True)
        op = layers.LayerNormalization(epsilon=p.get("eps", 1e-3), center=affine, scale=affine)
        return op, list(cur)

    if layer_name == "Embedding":
        op = layers.Embedding(p["input_dim"], p["output_dim"], mask_zero=p.get("mask_zero", False))
        return op, list(cur[:-1]) + [p["output_dim"]]

    def _pool_op(cls, k, s, pad, rank, spatial_idx):
        op = cls(pool_size=k, strides=s, padding=pad)
        ns = list(cur)
        for i, ax in enumerate(spatial_idx):
            kk = k if isinstance(k, int) else k[i]
            ss = s if isinstance(s, int) else s[i]
            ns[ax] = _pool_out(cur[ax], kk, ss, pad)
        return op, ns

    if layer_name.startswith(("MaxPool", "AvgPool")):
        kind, rank = layer_name[0], layer_name[-2]  # M/A + 1/2/3（torch 后缀 1d/2d/3d）
        cls = {"1": (layers.MaxPooling1D, layers.AveragePooling1D),
               "2": (layers.MaxPooling2D, layers.AveragePooling2D),
               "3": (layers.MaxPooling3D, layers.AveragePooling3D)}[rank][0 if kind == "M" else 1]
        r = int(rank)
        spatial = list(range(r))
        return _pool_op(cls, p["pool_size"], p.get("stride", p["pool_size"]), p.get("padding", "valid"), r, spatial)

    if layer_name.startswith("Global"):
        # GlobalMaxPool2d -> GlobalMaxPooling2D
        kind = "Max" if "Max" in layer_name else "Average"
        r = layer_name[-2]
        cls = {"1": layers.GlobalMaxPooling1D if kind == "Max" else layers.GlobalAveragePooling1D,
               "2": layers.GlobalMaxPooling2D if kind == "Max" else layers.GlobalAveragePooling2D,
               "3": layers.GlobalMaxPooling3D if kind == "Max" else layers.GlobalAveragePooling3D}[r]
        return cls(), [cur[-1]]

    if layer_name == "ZeroPadding2d":
        pad = p["pad"]
        if isinstance(pad, (list, tuple)) and len(pad) == 4:
            # [h上,h下,w左,w右] 非对称（11.json 实证：28+4+3=35, 28+2+2=32, 35*32*1=1120=Dense ✓）
            return layers.ZeroPadding2D(((pad[0], pad[1]), (pad[2], pad[3]))), \
                [cur[0] + pad[0] + pad[1], cur[1] + pad[2] + pad[3], cur[2]]
        ph, pw = _as_pair(pad)
        return layers.ZeroPadding2D(pad), [cur[0] + 2 * ph, cur[1] + 2 * pw, cur[2]]

    if layer_name == "Flatten":
        return layers.Flatten(), [int(np.prod(cur))]

    if layer_name == "Reshape":
        # 实证（77/1.json）：output_shape 为纯 feature 空间目标（可升秩），[N,32,32,3]→[N,4,4,4,48]
        tgt = list(p["output_shape"])
        return layers.Reshape(tgt), tgt

    if layer_name in ("Squeeze", "Unsqueeze"):
        d = p["dim"]
        fa = _taxis(d, len(cur))
        if fa is None:
            raise ValueError(f"Squeeze/Unsqueeze dim={d} 指向 batch")
        if layer_name == "Squeeze":
            if fa >= len(cur) or cur[fa] != 1:
                raise ValueError(f"Squeeze dim={d} on {cur}（非 1 维不可 squeeze）")
            ns = cur[:fa] + cur[fa + 1:]
        else:
            # torch unsqueeze 语义：dim=-1 或 dim==rank+1 = 末尾追加（_taxis 会把 rank+1
            # 误映射到倒数第二轴=错误插入位；实锤案例 fashion/66：[28,28]→应得 [28,28,1]）
            if d == -1 or d == len(cur) + 1:
                fa = len(cur)
            fa = min(fa, len(cur))
            ns = cur[:fa] + [1] + cur[fa:]
        return layers.Reshape(ns), ns

    if layer_name == "Transpose":
        perm = list(p["output_shape"])
        rank_t = len(cur) + 1
        if len(perm) == rank_t and sorted(perm) == list(range(rank_t)):
            q = [x - 1 for x in perm[1:]]  # feature 0-based perm
            ns = [cur[q[i]] for i in range(len(cur))]
            return layers.Permute([x + 1 for x in q]), ns
        if len(perm) == len(cur) and sorted(perm) == list(range(1, len(cur) + 1)):
            return layers.Permute(perm), [cur[x - 1] for x in perm]
        raise ValueError(f"Transpose 非法 perm {perm} vs {cur}")

    if layer_name == "Resize":
        oh, ow = _as_pair(p["output_shape"])
        mode = p.get("mode", "bilinear")
        return layers.Resizing(oh, ow, interpolation=mode), [oh, ow, cur[2]]

    if layer_name.startswith("Upsample"):
        r = int(layer_name[-2])  # torch 后缀 1d/2d/3d
        sf = p["scale_factor"]
        mode = p.get("mode", "nearest")
        cls = {1: layers.UpSampling1D, 2: layers.UpSampling2D, 3: layers.UpSampling3D}[r]
        if r == 1:
            s = sf if isinstance(sf, int) else sf[0]
            return cls(size=s), [cur[0] * s, cur[1]]
        sf2 = _as_pair(sf)
        kw = {"interpolation": mode} if r == 2 and mode != "nearest" else {}
        op = cls(size=sf2, **kw) if r == 2 else cls(size=sf2)
        return op, [cur[0] * sf2[0], cur[1] * sf2[1], cur[2]]

    if layer_name == "CropAndResize":
        oh, ow = _as_pair(p["output_shape"])
        top, left, hgt, wid = p["top"], p["left"], p["height"], p["width"]

        def _crop_resize(x):
            boxes = tf.constant([[top / cur[0], left / cur[1],
                                  (top + hgt) / cur[0], (left + wid) / cur[1]]], dtype=tf.float32)
            return tf.image.crop_and_resize(x, boxes, [0], (oh, ow),
                                            method="nearest" if p.get("mode", "bilinear") == "nearest" else "bilinear")
        return layers.Lambda(_crop_resize), [oh, ow, cur[2]]

    if layer_name == "Dense":
        return layers.Dense(p["out_features"], use_bias=bias), list(cur[:-1]) + [p["out_features"]]

    if layer_name == "BiasAdd":
        b = p["bias"]

        def _bias(x):
            return x + b
        return layers.Lambda(_bias), list(cur)

    if layer_name == "Dropout":
        rate = p.get("p", 0.5)
        return layers.Dropout(rate), list(cur)

    if layer_name in ("ReduceMean", "ReduceMax", "ReduceSum", "ReduceProd"):
        # 实证语义：dim = 含 batch 的 0-based 轴 -> runtime 轴直接用 dim；tracked 用 feature 轴 dim-1
        fn = {"ReduceMean": tf.reduce_mean, "ReduceMax": tf.reduce_max,
              "ReduceSum": tf.reduce_sum, "ReduceProd": tf.reduce_prod}[layer_name]
        d = p.get("dim")
        keep = p.get("keep_dims", False)
        if d is None:
            return layers.Lambda(lambda x: fn(x, keepdims=keep)), [1] if keep else []
        fa = len(cur) - 1 if d == -1 else d - 1
        if fa < 0 or fa >= len(cur):
            raise ValueError(f"{layer_name} dim={d} on {cur}（轴越界）")
        ns = cur[:fa] + ([1] if keep else []) + cur[fa + 1:]
        return layers.Lambda(lambda x, a=d, k=keep: fn(x, axis=a, keepdims=k)), ns

    if layer_name in ("Argmax", "Argmin"):
        fn = tf.argmax if layer_name == "Argmax" else tf.argmin
        d = p.get("dim")
        if d is None:
            return layers.Lambda(lambda x: fn(tf.reshape(x, [-1]))), []
        fa = len(cur) - 1 if d == -1 else d - 1
        if fa < 0 or fa >= len(cur):
            raise ValueError(f"{layer_name} dim={d} on {cur}（轴越界）")
        return layers.Lambda(lambda x, a=d: fn(x, axis=a)), list(cur[:fa]) + list(cur[fa + 1:])

    if layer_name == "Cast":
        dt = {"float32": tf.float32, "float64": tf.float64, "float": tf.float32, "int8": tf.int8,
              "int16": tf.int16, "int32": tf.int32, "int64": tf.int64, "int": tf.int32}[p.get("target_dtype", "float32")]
        return layers.Lambda(lambda x: tf.cast(x, dt)), list(cur)

    if layer_name == "Shape":
        return layers.Lambda(lambda x: tf.cast(tf.shape(x), tf.float32)), [len(cur)]

    if layer_name == "Gather":
        idx = p["index"]
        d = p.get("dim", -1)
        fa = len(cur) - 1 if d == -1 else d - 1
        if fa < 0 or fa >= len(cur):
            raise ValueError(f"Gather dim={d} on {cur}（轴越界）")
        ns = cur[:fa] + [len(idx)] + cur[fa + 1:]
        return layers.Lambda(lambda x, i=idx, a=d: tf.gather(x, i, axis=a)), ns

    _ELEM = {"Ceil": tf.math.ceil, "Floor": tf.math.floor, "Exp": tf.exp, "Sqrt": tf.sqrt,
             "Square": tf.square, "Rsqrt": tf.math.rsqrt}
    if layer_name in _ELEM:
        return layers.Lambda(_ELEM[layer_name]), list(cur)

    if layer_name == "Compare":
        opmap = {"<": tf.less, "<=": tf.less_equal, "==": tf.equal, ">=": tf.greater_equal, ">": tf.greater}
        cmpop = opmap[p.get("op", ">")]
        return layers.Lambda(lambda x: tf.cast(cmpop(x, 0.0), tf.float32)), list(cur)

    if layer_name == "Tile":
        mult = list(p["multiples"])
        if len(mult) == len(cur):
            mult = [1] + mult  # feature-space multiples -> 补 batch
        if len(mult) != len(cur) + 1:
            raise GandalfUnsupported(f"Tile multiples {mult} vs rank {len(cur)}")
        return layers.Lambda(lambda x, m=mult: tf.tile(x, m)), [c * m for c, m in zip(cur, mult[1:])]

    if layer_name == "TopK":
        k = p["k"]
        which = p.get("output", "values")

        def _topk(x, k=k, which=which):
            v, i = tf.math.top_k(tf.reshape(x, [-1]), k)
            return {"values": v, "indices": tf.cast(i, tf.float32),
                    "all": tf.stack([tf.cast(v, tf.float32), tf.cast(i, tf.float32)])}[which]
        return layers.Lambda(_topk), [k] if which != "all" else [2, k]

    if layer_name == "Slice":
        begin, size = list(p["begin"]), list(p["size"])
        if len(begin) == len(cur) + 1:
            # batch 维 size 给 -1（"给足"语义）；feature 维按静态形状钳制（保住静态 shape 供 Dense build）
            s2 = [-1] + [min(max(sz, 0), max(c - b, 0)) for b, sz, c in zip(begin[1:], size[1:], cur)]
            ns = s2[1:]
            return layers.Lambda(lambda x, b=begin, s=s2: tf.slice(x, b, s)), ns
        if len(begin) == len(cur):
            s2 = [min(max(sz, 0), max(c - b, 0)) for b, sz, c in zip(begin, size, cur)]
            return layers.Lambda(lambda x, b=begin, s=s2: tf.slice(x, b, s)), s2
        raise ValueError(f"Slice begin len {len(begin)} vs rank {len(cur)}")

    if layer_name == "StridedSlice":
        begin, end = list(p["begin"]), list(p["end"])
        st = list(p.get("stride", [1] * len(begin)))
        if len(begin) == len(cur) + 1:
            tri = list(zip(begin[1:], end[1:], st[1:], cur))
        elif len(begin) == len(cur):
            tri = list(zip(begin, end, st, cur))
        else:
            raise ValueError(f"StridedSlice begin len {len(begin)} vs rank {len(cur)}")
        ns = [-(-max(min(e, c) - b, 0) // s) for b, e, s, c in tri]
        return layers.Lambda(lambda x, b=begin, e=end, s=st: tf.strided_slice(x, b, e, s)), ns

    if layer_name == "Repeat":
        n = p["n"]
        # RepeatVector 语义：feature 前插新轴 n（rank-1 实证：Flatten->Repeat(1)->Flatten 链）
        return layers.RepeatVector(n), [n] + cur

    if layer_name == "GaussianNoise":
        return layers.GaussianNoise(p["stddev"]), list(cur)

    if layer_name == "Lambda":
        body = p.get("function", "")
        if not isinstance(body, str) or not _LAMBDA_RE.match(body.strip()):
            raise GandalfUnsupported(f"Lambda 非纯算术表达式: {str(body)[:80]}")
        fn = eval(body.strip(), {"__builtins__": {}}, {})  # regex 白名单内的纯算术
        return layers.Lambda(fn), list(cur)

    if layer_name == "Threshold":
        return ThresholdedReLU(theta=p.get("threshold", 1.0)), list(cur)

    if layer_name == "ReLU":
        return layers.ReLU(), list(cur)
    if layer_name == "ReLU6":
        return layers.ReLU(max_value=6.0), list(cur)
    if layer_name == "PReLU":
        return layers.PReLU(shared_axes=None if p.get("share") else [1, 2, 3][:len(cur) - 1]), list(cur)
    if layer_name == "LeakyReLU":
        return layers.LeakyReLU(negative_slope=p.get("alpha", 0.3)), list(cur)
    if layer_name == "ELU":
        return layers.ELU(alpha=p.get("alpha", 1.0)), list(cur)
    if layer_name == "SeLU":
        return _act("selu"), list(cur)
    if layer_name == "Sigmoid":
        return _act("sigmoid"), list(cur)
    if layer_name == "Tanh":
        return _act("tanh"), list(cur)
    if layer_name == "Softmax":
        d = p.get("dim")
        if d is None or d == -1:
            return _act("softmax"), list(cur)
        fa = d - 1
        if fa < 0 or fa >= len(cur):
            raise ValueError(f"Softmax dim={d} on {cur}（轴越界）")
        return layers.Lambda(lambda x, a=d: tf.nn.softmax(x, axis=a)), list(cur)

    if layer_name in ("Add", "Subtract", "Multiply", "Divide", "Maximum", "Minimum", "Average", "Concatenate"):
        raise GandalfUnsupported(f"单输入 {layer_name} 语义不明（残缺 interpreter 无法考据）")

    if layer_name in ("RNN", "RNNCell", "BiRNN"):
        units = p["hidden_size"]
        core = layers.SimpleRNN(units, use_bias=bias)
        return (layers.Bidirectional(core) if layer_name == "BiRNN" else core), [2 * units if layer_name == "BiRNN" else units]
    if layer_name in ("GRU", "GRUCell", "BiGRU"):
        units = p["hidden_size"]
        core = layers.GRU(units, use_bias=bias)
        return (layers.Bidirectional(core) if layer_name == "BiGRU" else core), [2 * units if layer_name == "BiGRU" else units]
    if layer_name in ("LSTM", "LSTMCell", "BiLSTM"):
        units = p["hidden_size"]
        core = layers.LSTM(units, use_bias=bias)
        return (layers.Bidirectional(core) if layer_name == "BiLSTM" else core), [2 * units if layer_name == "BiLSTM" else units]

    raise GandalfUnsupported(f"未知算子 {layer_name}")


def build_model(spec):
    """spec dict -> keras Functional Model。成功返回 (model, layer_output_shapes)。
    Bottleneck（残差形状对齐，repo 残缺自实现）以纯 Functional 内联：
    4D 下采样用 1x1Conv(stride)+Crop 余数（ResNet projection shortcut），其余 Flatten+Dense+Reshape 投影。"""
    inp_shape = list(spec["input_shape"])
    first_op = spec["network"][0]["name"] if spec["network"] else None
    dtype = "int32" if first_op == "Embedding" else "float32"
    inp = layers.Input(shape=inp_shape, dtype=dtype)
    net = inp
    branch_to = {}
    cur = inp_shape
    shapes = [cur]
    for li, layer in enumerate(spec["network"]):
        if "index" in layer:
            saved_t, saved_s = branch_to[layer["index"]]
            if cur == saved_s:
                net = layers.Add()([net, saved_t])
            elif len(cur) == len(saved_s) == 3 and saved_s[0] >= cur[0] and saved_s[1] >= cur[1]:
                sh = max(saved_s[0] // cur[0], 1)
                sw = max(saved_s[1] // cur[1], 1)
                skip = layers.Conv2D(cur[2], 1, strides=(sh, sw), padding="same")(saved_t)
                h1, w1 = -(-saved_s[0] // sh), -(-saved_s[1] // sw)
                if (h1, w1) != (cur[0], cur[1]):
                    skip = layers.Cropping2D(((0, h1 - cur[0]), (0, w1 - cur[1])))(skip)
                net = layers.Add()([net, skip])
            else:
                skip = layers.Flatten()(saved_t)
                if int(np.prod(saved_s)) != int(np.prod(cur)):
                    skip = layers.Dense(int(np.prod(cur)))(skip)
                skip = layers.Reshape(cur)(skip)
                net = layers.Add()([net, skip])
        op, cur = build_op(layer["name"], layer.get("params", {}), cur)
        net = op(net)
        shapes.append(cur)
        if "branch_to" in layer:
            branch_to[layer["branch_to"]] = (net, cur)
    return keras.Model(inp, net), shapes


def make_input(spec, batch=1):
    """按首层算子生成合法输入：Embedding 用 int 索引，其余 float32。"""
    shape = (batch,) + tuple(spec["input_shape"])
    if spec["network"] and spec["network"][0]["name"] == "Embedding":
        idim = spec["network"][0]["params"]["input_dim"]
        return np.random.randint(0, idim, size=shape).astype("int32")
    return np.random.randn(*shape).astype("float32")
