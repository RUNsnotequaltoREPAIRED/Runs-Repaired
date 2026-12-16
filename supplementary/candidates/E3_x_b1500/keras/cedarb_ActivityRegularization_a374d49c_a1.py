import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/a374d49c923a7d4efec7ca3b41709e58a5996074.p', 'rb'))


def _sanitize_reg(value):
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 0.0
    if np.isnan(v) or np.isinf(v):
        return 0.0
    if v < 0:
        v = abs(v)
    return v


for key in ('l1', 'l2'):
    if key in data and data[key] is not None:
        data[key] = _sanitize_reg(data[key])

tensorflow.keras.layers.ActivityRegularization(**data)