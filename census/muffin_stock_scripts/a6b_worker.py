# -*- coding: utf-8 -*-
"""a6b_worker.py - 单个回放工作进程：把 Muffin 官方管线落盘的 tensorflow.h5 批量回放到 Keras 3.9（加载 + 前向）。
用法（由 a6b_muffin_stock_replay.py 调用，每处理一项就重写 part.json 当心跳）:
    python -I -u a6b_worker.py <batch.json> <part.json>
"""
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

batch_path, part_path = sys.argv[1], sys.argv[2]
items = json.load(open(batch_path, encoding="utf-8"))


def chain(exc):
    """异常链（外层 → 根因）。Keras 3 的加载器会把真实原因包成 'Could not locate class' 之类的 TypeError，
    根因在 __cause__ / __context__ 里，分类必须看根因。"""
    out, seen = [], set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        out.append("%s: %s" % (type(exc).__name__, str(exc)[:300]))
        exc = exc.__cause__ or exc.__context__
    return out


def sig(exc, tb):
    lines = [ln.strip() for ln in tb.splitlines() if ln.strip()]
    ch = chain(exc)
    return {"exc": type(exc).__name__, "msg": str(exc)[:400],
            "exc_chain": ch, "root_exc": ch[-1].split(":", 1)[0] if ch else None,
            "root_msg": ch[-1].split(":", 1)[1].strip()[:300] if ch else None,
            "tb_tail": "\n".join(lines[-6:])[-1200:]}


out = []
for it in items:
    rec = dict(it)
    d = it["dir"]
    t0 = time.time()
    stage = "load"
    try:
        m = keras.saving.load_model(os.path.join(d, "models", "tensorflow.h5"), compile=False)
        rec["n_layers"] = len(m.layers)
        rec["layer_classes"] = sorted(type(l).__name__ for l in m.layers)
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
        rec.update(state="target_fail", stage=stage, **sig(exc, traceback.format_exc()))
    rec["wall"] = round(time.time() - t0, 2)
    out.append(rec)
    tmp = part_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    os.replace(tmp, part_path)
