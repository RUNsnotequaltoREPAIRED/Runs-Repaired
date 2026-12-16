import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/da41b5b82dd0b1dec0b37d465c089cedd3cf120f.p', 'rb'))


def _sanitize_reg(value):
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return value
    if np.isnan(v) or np.isinf(v):
        return 0.0
    return abs(v)


for key in ('l1', 'l2'):
    if key in data and data[key] is not None:
        data[key] = _sanitize_reg(data[key])

tensorflow.keras.layers.ActivityRegularization(**data)