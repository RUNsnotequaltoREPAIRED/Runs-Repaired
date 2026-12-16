import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/0bc27506b354e25e6ae7bbf66ca2a72f3fb36501.p', 'rb'))

def sanitize(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return 0.0
    if not np.isfinite(x) or x < 0:
        return 0.0
    return x

for k in ('l1', 'l2'):
    if k in data and data[k] is not None:
        data[k] = sanitize(data[k])

tensorflow.keras.layers.ActivityRegularization(**data)