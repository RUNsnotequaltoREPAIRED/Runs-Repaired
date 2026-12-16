import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/0bc27506b354e25e6ae7bbf66ca2a72f3fb36501.p', 'rb'))


def _sanitize_float(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return v
    if np.isnan(v) or np.isinf(v):
        return 0.0
    return abs(v)


for key in ('l1', 'l2'):
    if key in data and isinstance(data[key], (int, float, np.integer, np.floating)):
        data[key] = _sanitize_float(data[key])

tensorflow.keras.layers.ActivityRegularization(**data)