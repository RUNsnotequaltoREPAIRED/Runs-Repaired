import pickle
import numpy as np
import tensorflow


def _sanitize_regularizer_arg(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not np.isfinite(value) or value < 0.0:
        return 0.0
    return value


data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/0bc27506b354e25e6ae7bbf66ca2a72f3fb36501.p', 'rb'))

for key in ('l1', 'l2'):
    if key in data and data[key] is not None:
        data[key] = _sanitize_regularizer_arg(data[key])

tensorflow.keras.layers.ActivityRegularization(**data)