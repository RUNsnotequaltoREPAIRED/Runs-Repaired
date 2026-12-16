import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/da41b5b82dd0b1dec0b37d465c089cedd3cf120f.p', 'rb'))

if not isinstance(data, dict):
    data = {}


def _sanitize_reg_arg(value):
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return 0.0
    if np.isnan(f) or np.isinf(f):
        return 0.0
    if f < 0:
        f = abs(f)
    return f


for key in ('l1', 'l2'):
    if key in data:
        data[key] = _sanitize_reg_arg(data[key])

tensorflow.keras.layers.ActivityRegularization(**data)