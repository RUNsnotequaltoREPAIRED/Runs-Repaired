import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/da41b5b82dd0b1dec0b37d465c089cedd3cf120f.p', 'rb'))


def _sanitize_reg_value(v):
    if v is None:
        return v
    try:
        v = float(v)
    except (TypeError, ValueError):
        return 0.0
    if np.isnan(v) or np.isinf(v):
        return 0.0
    # Regularizer coefficients must be non-negative floats
    return abs(v)


for key in ('l1', 'l2'):
    if key in data and data[key] is not None:
        data[key] = _sanitize_reg_value(data[key])

tensorflow.keras.layers.ActivityRegularization(**data)