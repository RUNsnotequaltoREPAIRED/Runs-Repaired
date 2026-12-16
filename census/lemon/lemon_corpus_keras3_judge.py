# LEMON 重建语料 × 我们管线（Keras3 口径）：
# ① 直接 load（预期全炸：老格式 dated-format 类） ② spec 重建（预期全修好+保图）
import glob
import json
import os

import numpy as np
import h5py
import keras
import keras.layers as kl

INPUT_SHAPE = (28, 28, 1)
x = np.random.rand(2, *INPUT_SHAPE).astype("float32")


def _d(v):
    return v.decode() if isinstance(v, bytes) else v


ACT_MAP = {
    "no_activation": None,  # identity 语义：ARem 算子的产物，LEMON 自带 custom_objects 里是 lambda x: x
}


def rebuild(fp):
    """spec 重建：抠 config + 补 Input + 逐层重建 + 权重搬运（与 lemon_h5_rebuild.py 同法）"""
    with h5py.File(fp, "r") as f:
        cfg = json.loads(f.attrs["model_config"])
        seq = []
        for L in cfg["config"]["layers"]:
            cls, c = L["class_name"], dict(L["config"])
            c.pop("batch_input_shape", None)
            c.pop("input_shape", None)
            if isinstance(c.get("activation"), str) and c["activation"] in ACT_MAP:
                c["activation"] = ACT_MAP[c["activation"]]
            name = c.pop("name", None)
            factory = getattr(kl, cls)
            lyr = factory(name=name, **c)
            g = f.get(name)
            if g is not None:
                ws = [np.array(g[_d(w)]) for w in g.attrs.get("weight_names", [])]
                if ws:
                    lyr.set_weights(ws)
            seq.append(lyr)
        model = keras.Sequential([keras.Input(shape=INPUT_SHAPE)] + seq, name="lemon_rebuilt")
    return model


def orig_layers(fp):
    """py36/Keras2 视角的原始层序列（从 config 读）"""
    with h5py.File(fp, "r") as f:
        cfg = json.loads(f.attrs["model_config"])
        return [L["class_name"] for L in cfg["config"]["layers"]]


files = sorted(glob.glob(r".\tools\lemon_corpus\mut_model\*.h5"))

direct_ok = direct_fail = rebuilt_ok = rebuilt_fail = 0
preserve_ok = 0
for f in files:
    name = os.path.basename(f)
    # ① 直接 load
    try:
        m = keras.saving.load_model(f, compile=False)
        m.predict(x, verbose=0)
        direct_ok += 1
        d = "LOAD+PREDICT OK"
    except Exception as e:
        direct_fail += 1
        d = f"direct FAIL: {type(e).__name__}: {str(e)[:60]}"
    # ② spec 重建
    try:
        m2 = rebuild(f)
        y = m2.predict(x, verbose=0)
        rebuilt_ok += 1
        rebuilt_cls = [l.__class__.__name__ for l in m2.layers]  # Keras3 Sequential.layers 不含 Input
        want_cls = orig_layers(f)
        preserved = rebuilt_cls == want_cls
        preserve_ok += preserved
        r = f"REBUILD OK out={np.asarray(y).shape} layers={len(m2.layers)} preserved={preserved}"
    except Exception as e:
        rebuilt_fail += 1
        r = f"rebuild FAIL: {type(e).__name__}: {str(e)[:60]}"
    print(f"{name}\n  [direct]  {d}\n  [rebuild] {r}")

print("=" * 66)
print(f"direct: ok={direct_ok} fail={direct_fail} | rebuild: ok={rebuilt_ok} fail={rebuilt_fail} | "
      f"graph-preserved: {preserve_ok}/{rebuilt_ok}")
