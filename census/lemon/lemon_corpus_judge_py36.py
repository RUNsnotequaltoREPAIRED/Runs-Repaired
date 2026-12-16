# LEMON 重建语料判定（原版口径：py36 + Keras2.2.4 + TF1.14）
# 对 corpus 全部 h5 做 load + predict，输出 valid/invalid 与失败原因
import glob
import os
import traceback

import numpy as np

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import keras
from keras import backend as K

K.set_image_data_format("channels_last")


def custom_objects():
    def no_activation(x):
        return x

    def leakyrelu(x):
        return K.relu(x, alpha=0.01)

    return {"no_activation": no_activation, "leakyrelu": leakyrelu}


files = sorted(glob.glob(r".\tools\lemon_corpus\mut_model\*.h5"))

x = np.random.rand(2, 28, 28, 1).astype("float32")

ok, bad = [], []
for f in files:
    name = os.path.basename(f)
    try:
        m = keras.models.load_model(f, custom_objects=custom_objects())
        y = m.predict(x, verbose=0)
        shape = np.asarray(y).shape
        ok.append((name, shape))
        print(f"[VALID]   {name}  out={shape}  layers={len(m.layers)}")
    except Exception:
        tb = traceback.format_exc(limit=2).strip().splitlines()
        reason = tb[-1][:120] if tb else "?"
        bad.append((name, reason))
        print(f"[INVALID] {name}  ::  {reason}")
    finally:
        K.clear_session()

print("=" * 60)
print(f"TOTAL {len(files)}: valid={len(ok)} invalid={len(bad)}")
