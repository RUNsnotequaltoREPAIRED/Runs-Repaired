# -*- coding: utf-8 -*-
"""a6d_worker.py — custom_objects 阶梯的单工作进程（由 a6d_muffin_customobj_ladder.py 调用）。
用法: python -I -u a6d_worker.py <json list of "ds|id"> <part.json>
对每个模型：把全部 keras.layers 标准层类当 custom_objects 重新加载官方 tensorflow.h5 + 前向。"""
import json
import os
import sys
import time
import traceback
import warnings

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import keras  # noqa: E402

names = json.loads(sys.argv[1])
part = sys.argv[2]
co = {n: o for n, o in vars(keras.layers).items() if isinstance(o, type)}

out = []
for nm in names:
    ds, mid = nm.split("|", 1)
    d = os.path.join(r"tools\Muffin\data", ds + "_output", mid)
    rec = {"ds": ds, "id": mid}
    t0 = time.time()
    stage = "load"
    try:
        m = keras.saving.load_model(os.path.join(d, "models", "tensorflow.h5"),
                                    compile=False, custom_objects=co)
        stage = "inputs"
        z = np.load(os.path.join(d, "dataset", "inputs.npz"))
        x = [z[k] for k in z.files]
        if len(x) == 1:
            x = x[0]
        stage = "fwd"
        y = m.predict(x, verbose=0)
        ys = y if isinstance(y, (list, tuple)) else [y]
        rec.update(state="ok", stage="fwd",
                   out_shapes=[list(getattr(o, "shape", [])) for o in ys])
    except Exception as exc:
        rec.update(state="target_fail", stage=stage, exc=type(exc).__name__,
                   msg=str(exc)[:300], tb_tail=traceback.format_exc()[-600:])
    rec["wall"] = round(time.time() - t0, 2)
    out.append(rec)
    tmp = part + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    os.replace(tmp, part)
