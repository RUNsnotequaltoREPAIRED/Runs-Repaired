# -*- coding: utf-8 -*-
# LEMON 语料 × 我们管线（Keras3.9 口径）判定：
#   ① 直接 load（预期 dated-format 全炸）
#   ② spec 重建（Sequential + functional 图解释器；权重从 model_weights/<layer>/ 正确搬运——修复 1008 晚根层取空的 bug）
#   ③ 保图度量：层类序列（序）+ 多重集；权重搬运证据：expected vs loaded + 输出幅值
# 覆盖：origin_model（12 种子）+ mut_model2（新语料）+ mut_model（昨晚 45 语料，重验权重）
import gc
import glob
import json
import os
import re
import time
import traceback
from collections import Counter

import numpy as np
import h5py
import keras
import keras.layers as kl

OUTJSON = r".\tools\lemon_corpus\judge_keras3_all.json"
DIRS = [
    r".\tools\lemon_origin\origin_model",
    r".\tools\lemon_corpus\mut_model2",
    r".\tools\lemon_corpus\mut_model",
]
KNOWN_FAMILIES = [
    "lenet5-fashion-mnist_origin0",   # 旧 45 语料的种子（LEMON-master invalid 存活样例）
    "alexnet-cifar10_origin", "lenet5-mnist_origin", "lenet5-fashion-mnist_origin",
    "lstm0-sinewave_origin", "lstm2-price_origin",
    "densenet121-imagenet_origin", "mobilenet.1.00.224-imagenet_origin",
    "resnet50-imagenet_origin", "inception.v3-imagenet_origin", "xception-imagenet_origin",
    "vgg16-imagenet_origin", "vgg19-imagenet_origin",
]

ACT_MAP = {"no_activation": None}


def _leakyrelu(x):
    return keras.ops.leaky_relu(x, negative_slope=0.01)


ACT_MAP["leakyrelu"] = _leakyrelu
ARG_RENAME = {"LeakyReLU": {"alpha": "negative_slope"}}


def _d(v):
    return v.decode() if isinstance(v, bytes) else v


def family_of(name):
    for fam in sorted(KNOWN_FAMILIES, key=len, reverse=True):
        if name.startswith(fam):
            return fam
    return "other"


def load_cfg(fp):
    with h5py.File(fp, "r") as f:
        return json.loads(f.attrs["model_config"])


def input_shape_of(cfg):
    layers = cfg["config"]["layers"]
    if "batch_input_shape" in layers[0]["config"] and layers[0]["config"]["batch_input_shape"]:
        bis = layers[0]["config"]["batch_input_shape"]
    else:
        bis = None
        for L in layers:
            if L["class_name"] == "InputLayer" and L["config"].get("batch_input_shape"):
                bis = L["config"]["batch_input_shape"]
                break
    if not bis or len(bis) < 2:
        raise ValueError("no batch_input_shape")
    return tuple((8 if d is None else int(d)) for d in bis[1:])


def norm_activation(cls, c):
    a = c.get("activation")
    if isinstance(a, dict):
        a = a.get("class_name")
    if isinstance(a, str) and a in ACT_MAP:
        c["activation"] = ACT_MAP[a]
    return c


def make_layer(cls, c, name):
    c.pop("name", None)  # name 一律走参数，防与 config 内残留的 name 撞车
    if cls == "ThresholdedReLU":
        # Keras3 删了 ThresholdedReLU；ReLU(threshold=theta) 语义严格等价（x>theta 放行否则 0）
        cls = "ReLU"
        c["threshold"] = c.pop("theta", 1.0)
    for k, v in ARG_RENAME.get(cls, {}).items():
        if k in c and v not in c:
            c[v] = c.pop(k)
    c.pop("batch_input_shape", None)
    c.pop("input_shape", None)
    factory = getattr(kl, cls)
    for _ in range(10):
        try:
            return factory(name=name, **c)
        except TypeError as e:
            m = re.search(r"unexpected keyword argument '([^']+)'", str(e))
            if not m:
                raise
            c = dict(c)
            c.pop(m.group(1), None)
    raise TypeError("make_layer: drop-retry exhausted for %s" % cls)


def sanitize(n):
    """Keras3 层名禁 '/'；densenet 等原生应用层名带 '/'（h5 权重组仍用原名，分开记）"""
    return n.replace("/", "_") if isinstance(n, str) else n


def load_layer_weights(f, lyr, name, stats):
    """从 model_weights/<name>/ 取权重（weight_names 是组内相对路径）；统计证据"""
    mw = f.get("model_weights")
    if mw is None:
        return
    g = mw.get(name)
    if g is None:
        return
    wnames = [_d(w) for w in g.attrs.get("weight_names", [])]
    if not wnames:
        return
    stats["expected"] += 1
    try:
        ws = [np.array(g[wn]) for wn in wnames]
        lyr.set_weights(ws)
        stats["loaded"] += 1
    except Exception as e:
        stats["fail_names"].append("%s:%s" % (name, type(e).__name__))


def rebuild(fp, shape):
    """spec 重建：Sequential 与 functional 两路；文件句柄全程持有（load_cfg 返回关闭句柄的坑已修）"""
    stats = {"expected": 0, "loaded": 0, "fail_names": []}
    f = h5py.File(fp, "r")
    try:
        cfg = json.loads(f.attrs["model_config"])
        conf = cfg["config"]
        want_cls = [L["class_name"] for L in conf["layers"] if L["class_name"] != "InputLayer"]
        # 语义等价替换计为保图：ThresholdedReLU → ReLU(threshold)（Keras3 删类，映射是我们修复动作的一部分）
        want_cls = ["ReLU" if c == "ThresholdedReLU" else c for c in want_cls]
        if cfg["class_name"] == "Sequential":
            seq = []
            orig_names = []
            for L in conf["layers"]:
                cls, c = L["class_name"], dict(L["config"])
                name = c.pop("name", None)
                orig_names.append(name)
                c = norm_activation(cls, c)
                seq.append(make_layer(cls, c, sanitize(name)))
            model = keras.Sequential([keras.Input(shape=shape)] + seq, name="lemon_rebuilt")
            # Keras3 Sequential.layers 不含 Input（1008 实证）；h5 查找用原始名，不在 h5 的自动跳过
            for lyr, orig in zip(model.layers, orig_names):
                load_layer_weights(f, lyr, orig, stats)
        else:
            name2out = {}
            for L in conf["layers"]:
                cls, c = L["class_name"], dict(L["config"])
                name = c.get("name")
                if cls == "InputLayer":
                    bis = c.get("batch_input_shape")
                    name2out[name] = keras.Input(shape=tuple(bis[1:]), dtype=c.get("dtype", "float32"), name=sanitize(name))
                    continue
                c = norm_activation(cls, c)
                lyr = make_layer(cls, c, sanitize(name))
                last = None
                for node in L.get("inbound_nodes", []):
                    tensors = [name2out[r[0]] for r in node]
                    last = lyr(tensors) if len(tensors) > 1 else lyr(tensors[0])
                name2out[name] = last
                load_layer_weights(f, lyr, name, stats)
            ins = [name2out[il[0]] for il in conf["input_layers"]]
            outs = [name2out[ol[0]] for ol in conf["output_layers"]]
            model = keras.Model(ins, outs, name="lemon_rebuilt")
        return model, want_cls, stats
    finally:
        f.close()


results = []
files = []
ONE = os.environ.get("LEMON_JUDGE_ONE")
if ONE:
    files = [ONE]
else:
    for d in DIRS:
        files += sorted(glob.glob(os.path.join(d, "*.h5")))
print("judging %d files" % len(files), flush=True)

for fp in files:
    name = os.path.basename(fp)
    src = os.path.basename(os.path.dirname(fp))
    rec = {"file": name, "src": src, "family": family_of(name), "shape": "",
           "direct_ok": None, "direct_reason": "", "rebuild_ok": None, "rebuild_reason": "",
           "n_layers_cfg": 0, "preserved_order": None, "preserved_multiset": None,
           "weights_expected": 0, "weights_loaded": 0, "weight_fail": [], "out_shape": "", "out_absmean": None,
           "t_direct": 0, "t_rebuild": 0, "t_predict": 0}
    shape = None
    try:
        cfg = load_cfg(fp)
        shape = input_shape_of(cfg)
        rec["shape"] = list(shape)
        rec["n_layers_cfg"] = len([L for L in cfg["config"]["layers"] if L["class_name"] != "InputLayer"])
    except Exception as e:
        rec["direct_reason"] = rec["rebuild_reason"] = "cfg: %s: %s" % (type(e).__name__, str(e)[:100])
        results.append(rec)
        print("[CFG-FAIL] %s :: %s" % (name, rec["direct_reason"]), flush=True)
        continue
    x = np.random.rand(2, *shape).astype("float32")
    # ① 直接 load
    t = time.time()
    try:
        m = keras.saving.load_model(fp, compile=False)
        m.predict(x, verbose=0)
        rec["direct_ok"] = True
    except Exception as e:
        rec["direct_ok"] = False
        rec["direct_reason"] = "%s: %s" % (type(e).__name__, str(e)[:120])
    rec["t_direct"] = round(time.time() - t, 2)
    # ② spec 重建（论文口径：修复耗时 = 重建 + 权重搬运；t_predict 单列）
    t = time.time()
    try:
        m2, want_cls, stats = rebuild(fp, shape)
        rec["t_rebuild"] = round(time.time() - t, 2)
        t = time.time()
        y = m2.predict(x, verbose=0)
        rec["t_predict"] = round(time.time() - t, 2)
        got_cls = [l.__class__.__name__ for l in m2.layers if l.__class__.__name__ != "InputLayer"]
        rec["rebuild_ok"] = True
        rec["preserved_order"] = got_cls == want_cls
        rec["preserved_multiset"] = Counter(got_cls) == Counter(want_cls)
        rec["weights_expected"] = stats["expected"]
        rec["weights_loaded"] = stats["loaded"]
        rec["weight_fail"] = stats["fail_names"][:5]
        rec["out_shape"] = list(np.asarray(y).shape)
        rec["out_absmean"] = float(np.mean(np.abs(np.asarray(y))))
        del m2
    except Exception:
        rec["rebuild_ok"] = False
        if not rec["t_rebuild"]:
            rec["t_rebuild"] = round(time.time() - t, 2)  # 失败耗时也记（效率对比口径）
        tb = traceback.format_exc(limit=3).strip().splitlines()
        rec["rebuild_reason"] = tb[-1][:200] if tb else "?"
    print("%-52s direct=%-5s rebuild=%-5s order=%-5s w=%d/%d%s"
          % (name, rec["direct_ok"], rec["rebuild_ok"], rec["preserved_order"],
             rec["weights_loaded"], rec["weights_expected"],
             "" if not rec["weight_fail"] else " WFAIL"), flush=True)
    results.append(rec)
    json.dump(results, open(OUTJSON, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    keras.utils.clear_session()
    gc.collect()

print("=" * 66)
n = len(results)
do = sum(1 for r in results if r["direct_ok"])
ro = sum(1 for r in results if r["rebuild_ok"])
po = sum(1 for r in results if r["preserved_order"])
pm = sum(1 for r in results if r["preserved_multiset"])
we = sum(r["weights_expected"] for r in results)
wl = sum(r["weights_loaded"] for r in results)
print("KERAS3 JUDGE TOTAL %d: direct_ok=%d | rebuild_ok=%d | preserved_order=%d multiset=%d | weights %d/%d"
      % (n, do, ro, po, pm, wl, we))
