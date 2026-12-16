# -*- coding: utf-8 -*-
# LEMON 语料 原版口径判定（py36 + TF1.14 + Keras2.2.4）：逐文件 load + predict
# 输入形状从 h5 的 model_config 推导（Sequential 首层 batch_input_shape / functional InputLayer）
# 覆盖：新语料 mut_model2 + 原版种子 origin_model + 旧 45 语料 mut_model
import glob
import json
import os
import traceback

import numpy as np
import h5py

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import keras
from keras import backend as K

K.set_image_data_format("channels_last")

DIRS = [
    r".\tools\lemon_origin\origin_model",
    r".\tools\lemon_corpus\mut_model2",
    r".\tools\lemon_corpus\mut_model",
]
OUTJSON = r".\tools\lemon_corpus\judge_py36_all.json"


def custom_objects():
    def no_activation(x):
        return x

    def leakyrelu(x):
        return K.relu(x, alpha=0.01)

    return {"no_activation": no_activation, "leakyrelu": leakyrelu}


def input_shape_of(fp):
    """从 model_config 拿输入形状（丢掉 batch 维；内部 None 用 8 替代）"""
    with h5py.File(fp, "r") as f:
        cfg = json.loads(f.attrs["model_config"])["config"]
        layers = cfg["layers"]
        cands = []
        if "batch_input_shape" in layers[0]["config"]:
            cands.append(layers[0]["config"]["batch_input_shape"])
        for L in layers:
            if L["class_name"] == "InputLayer" and L["config"].get("batch_input_shape"):
                cands.append(L["config"]["batch_input_shape"])
        if not cands:
            raise ValueError("no batch_input_shape found")
        bis = cands[0]
        shape = tuple((8 if d is None else int(d)) for d in bis[1:])
        if not shape:
            raise ValueError("empty input shape")
        return shape


results = []
files = []
ONE = os.environ.get("LEMON_JUDGE_ONE")
if ONE:
    files = [ONE]
else:
    for d in DIRS:
        files += sorted(glob.glob(os.path.join(d, "*.h5")))
print("judging %d files" % len(files), flush=True)

import time

for fp in files:
    name = os.path.basename(fp)
    src = os.path.basename(os.path.dirname(fp))
    rec = {"file": name, "src": src, "valid": None, "reason": "", "shape": "", "layers": 0, "out_shape": "",
           "t_load": 0, "t_predict": 0}
    try:
        shape = input_shape_of(fp)
        rec["shape"] = list(shape)
        t = time.time()
        m = keras.models.load_model(fp, custom_objects=custom_objects())
        rec["t_load"] = round(time.time() - t, 2)
        x = np.random.rand(2, *shape).astype("float32")
        t = time.time()
        y = m.predict(x, verbose=0)
        rec["t_predict"] = round(time.time() - t, 2)
        rec["valid"] = True
        rec["layers"] = len(m.layers)
        rec["out_shape"] = list(np.asarray(y).shape)
        print("[VALID]   %-50s %s out=%s layers=%d load=%.1fs pred=%.1fs"
              % (name, shape, rec["out_shape"], rec["layers"], rec["t_load"], rec["t_predict"]), flush=True)
    except Exception:
        tb = traceback.format_exc(limit=3).strip().splitlines()
        reason = tb[-1][:200] if tb else "?"
        rec["valid"] = False
        rec["reason"] = reason
        print("[INVALID] %-50s :: %s" % (name, reason), flush=True)
    finally:
        try:
            K.clear_session()
        except Exception:
            pass
    results.append(rec)
    json.dump(results, open(OUTJSON, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

valid = sum(1 for r in results if r["valid"])
print("=" * 66)
print("PY36 JUDGE TOTAL %d: valid=%d invalid=%d" % (len(results), valid, len(results) - valid))
for d in ("origin_model", "mut_model2", "mut_model"):
    sub = [r for r in results if r["src"] == d]
    v = sum(1 for r in sub if r["valid"])
    if sub:
        print("  %-12s: %d/%d valid" % (d, v, len(sub)))
