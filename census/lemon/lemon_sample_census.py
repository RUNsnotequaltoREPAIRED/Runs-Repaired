# LEMON 存留样例的 load+predict 裁判测试（我们管线的前半段对 LEMON 格式的适用性）
import numpy as np
import traceback

import keras

FILES = [
    r"<EXTERNAL>/LEMON-master\invalid\lenet5-fashion-mnist_origin0.h5",
    r"<EXTERNAL>/LEMON-master\invalid\lenet5-fashion-mnist_origin0-MLA1.h5",
]

for fp in FILES:
    print("=" * 70)
    print(fp)
    try:
        m = keras.saving.load_model(fp, compile=False)
        print("[LOAD OK] layers:", len(m.layers),
              [l.__class__.__name__ for l in m.layers][:12])
        inp = m.inputs[0]
        print("input shape:", inp.shape)
        x = np.random.rand(2, *tuple(int(d) for d in inp.shape[1:])).astype("float32")
        y = m.predict(x, verbose=0)
        print("[PREDICT OK] out shape:", np.asarray(y).shape)
    except Exception:
        print("[FAIL]")
        traceback.print_exc(limit=4)
