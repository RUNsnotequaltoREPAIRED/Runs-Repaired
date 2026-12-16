# -*- coding: utf-8 -*-
"""GANDALF Phase 2 — K3 侧（.venv 跑，先跑）。
① std-CNN（Arm-D reconstruction 同款）K3 构建+种子化初始化 → 权重导出 npz（供 torch 侧同步）
   + K3 前向输出；② 对活检出对做「保图迁移改写」（gandalf_migrate.migrate_spec：same→显式
   ZeroPadding+valid、Softmax dim 显式化）→ builder 直建+权重注入 → 迁移后 K3 输出。
产物：retention_stdcnn_w.npz / retention_k3_out.npz / retention_k3_errors.json"""
import os, json, sys
import numpy as np

sys.path.insert(0, r".\gandalf")
import gandalf_k3_builder as G
from gandalf_diff_k3 import load_queue_npz, inject_k3
from gandalf_migrate import migrate_spec

OUT = r".\gandalf"
BASE = r".\tools\gandalf_repo\trials\results"


def build_std_cnn_k3():
    """Arm-D reconstruction 同款规范 CNN。种子化初始化。"""
    import keras
    keras.utils.set_random_seed(0)
    from keras.models import Sequential
    from keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense
    m = Sequential()
    m.add(Input(shape=(32, 32, 3)))
    m.add(Conv2D(32, (3, 3), activation="relu", padding="same"))
    m.add(MaxPooling2D((2, 2)))
    m.add(Conv2D(64, (3, 3), activation="relu", padding="same"))
    m.add(MaxPooling2D((2, 2)))
    m.add(Flatten())
    m.add(Dense(128, activation="relu"))
    m.add(Dense(10, activation="softmax"))
    return m


def main():
    # ---- ① std-CNN：K3 构建、导权重、前向 ----
    m = build_std_cnn_k3()
    rng = np.random.RandomState(0)
    x_std = rng.standard_normal((1, 32, 32, 3)).astype("float32")
    y_k3 = np.asarray(m(x_std, training=False), dtype="float32")
    from keras import layers as KL
    wdump = {}
    idx = 0
    for l in m.layers:
        if isinstance(l, (KL.Conv2D, KL.Dense)):
            ws = l.get_weights()
            wdump[f"q{idx}__weight"] = ws[0]
            if len(ws) > 1:
                wdump[f"q{idx}__bias"] = ws[1]
            idx += 1
    np.savez(os.path.join(OUT, "retention_stdcnn_w.npz"), **wdump)
    print("stdcnn k3 y[:5]", y_k3[0, :5])

    # ---- ② 迁移改写：活检出对 ----
    cen = json.load(open(os.path.join(OUT, "diff_census.json"), encoding="utf-8"))
    det = [k for k, v in cen["results"].items()
           if v["one_nonfinite"] or (not v["both_nonfinite"] and v["maxdiff"] >= 1e-5)]
    det.sort()
    print(f"detections={len(det)}")
    out, errs = {}, {}
    for key in det:
        fam, n = key.split("/")
        spec = json.load(open(os.path.join(BASE, fam, "meta", "tf", n + ".json"), encoding="utf-8"))
        wnpz = os.path.join(OUT, "diff_w", key.replace("/", "__") + ".npz")
        try:
            mig = migrate_spec(spec["json"])
            model, bshapes = G.build_model(mig)
            queue = load_queue_npz(wnpz)
            inject_k3(model, mig, bshapes, queue)
            xi = np.random.RandomState(0)
            x = xi.standard_normal((1,) + tuple(spec["json"]["input_shape"])).astype("float32")
            y = np.asarray(model(x, training=False), dtype="float32")
            out[key] = y
        except Exception as e:
            errs[key] = f"{type(e).__name__}: {str(e)[:120]}"
    np.savez(os.path.join(OUT, "retention_k3_out.npz"), stdcnn=y_k3,
             **{f"mig__{k}": v for k, v in out.items()})
    json.dump({"migrated_errors": errs},
              open(os.path.join(OUT, "retention_k3_errors.json"), "w", encoding="utf-8"))
    print(f"migrated ok={len(out)} err={len(errs)}")
    for k, e in list(errs.items())[:5]:
        print(" ", k, e)


if __name__ == "__main__":
    main()
