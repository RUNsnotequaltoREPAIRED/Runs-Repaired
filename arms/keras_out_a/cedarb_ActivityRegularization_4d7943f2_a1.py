import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/4d7943f2d9709433a9940495f5b7584548f3b273.p', 'rb'))
if not isinstance(data, dict):
    data = {}
for k in ('l1', 'l2'):
    if k in data:
        v = data[k]
        try:
            v = float(v)
        except (TypeError, ValueError):
            v = 0.0
        if not np.isfinite(v) or v < 0:
            v = 0.0
        data[k] = v
data.setdefault('l1', 0.0)
data.setdefault('l2', 0.0)
tensorflow.keras.layers.ActivityRegularization(**data)