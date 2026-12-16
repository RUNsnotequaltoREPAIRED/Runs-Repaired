# -*- coding: utf-8 -*-
"""std-CNN 种子敏感性验证：T13 标题断言"engine agreement holds for any weights"——
3 个初始化种子 × 双栈一致性实测（K3 权重→torch 同步→比对）。产物 stdcnn_seeds.json。"""
import os, sys, json
import numpy as np

OUT = r".\gandalf"


def hwc_perm(H, W, C):
    return np.array([c * (H * W) + h * W + w
                     for h in range(H) for w in range(W) for c in range(C)], dtype=np.int64)


def k3_side(seed):
    import keras
    keras.utils.set_random_seed(seed)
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
    rng = np.random.RandomState(0)
    x = rng.standard_normal((1, 32, 32, 3)).astype("float32")
    y = np.asarray(m(x, training=False), dtype="float32")
    ws = {}
    i = 0
    for l in m.layers:
        if hasattr(l, "kernel"):
            ws[f"q{i}__weight"] = l.kernel.numpy()
            ws[f"q{i}__bias"] = l.bias.numpy()
            i += 1
    return y, ws


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "k3":
        for seed in (1, 2, 3):
            y, ws = k3_side(seed)
            np.savez(os.path.join(OUT, f"_stdcnn_seed{seed}_w.npz"), **ws)
            np.save(os.path.join(OUT, f"_stdcnn_seed{seed}_k3.npy"), y)
            print("k3 seed", seed, "y[:3]", y[0, :3])
