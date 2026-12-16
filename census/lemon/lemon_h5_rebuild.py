# LEMON h5 迷你重建器：老式无 InputLayer 的 Sequential 在 Keras3 的 spec-rebuild 路径
# 修复类型 = dated-format 迁移（internal notes 改进路线④），图结构 100% 保持（含突变插入层）
import json
import numpy as np
import h5py
import keras
import keras.layers as kl

INPUT_SHAPE = (28, 28, 1)  # fashion-mnist lenet


def _d(x):
    return x.decode() if isinstance(x, bytes) else x


def rebuild(fp):
    with h5py.File(fp, "r") as f:
        cfg = json.loads(f.attrs["model_config"])
        seq = []
        for L in cfg["config"]["layers"]:
            cls, c = L["class_name"], dict(L["config"])
            c.pop("batch_input_shape", None)
            c.pop("input_shape", None)
            name = c.pop("name", None)
            factory = getattr(kl, cls)
            lyr = factory(name=name, **c)
            g = f.get(name)
            if g is not None:
                ws = [np.array(g[_d(x)]) for x in g.attrs.get("weight_names", [])]
                if ws:
                    lyr.set_weights(ws)
            seq.append(lyr)
        model = keras.Sequential([keras.Input(shape=INPUT_SHAPE)] + seq, name="lemon_rebuilt")
    return model


for fp in [
    r"<EXTERNAL>/LEMON-master\invalid\lenet5-fashion-mnist_origin0.h5",
    r"<EXTERNAL>/LEMON-master\invalid\lenet5-fashion-mnist_origin0-MLA1.h5",
]:
    print("=" * 70)
    print(fp.split("\\")[-1])
    try:
        m = rebuild(fp)
        print("[REBUILD OK]", len(m.layers), "layers:", [l.__class__.__name__ for l in m.layers])
        x = np.random.rand(2, *INPUT_SHAPE).astype("float32")
        y = m.predict(x, verbose=0)
        print("[PREDICT OK] out:", np.asarray(y).shape)
        out = r".\tools\lemon_rebuilt_" + fp.split("\\")[-1].replace(".h5", ".keras")
        m.save(out)
        print("[SAVED]", out)
    except Exception:
        import traceback
        print("[FAIL]")
        traceback.print_exc(limit=5)
