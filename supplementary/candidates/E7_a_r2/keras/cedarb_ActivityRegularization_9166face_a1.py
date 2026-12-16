import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/9166face5d0f93adeb2333cb2492ec3307096fc6.p', 'rb'))


def _sanitize_reg_value(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not np.isfinite(value) or value < 0.0:
        return 0.0
    return value


for key in ('l1', 'l2'):
    if key in data and data[key] is not None:
        data[key] = _sanitize_reg_value(data[key])

tensorflow.keras.layers.ActivityRegularization(**data)