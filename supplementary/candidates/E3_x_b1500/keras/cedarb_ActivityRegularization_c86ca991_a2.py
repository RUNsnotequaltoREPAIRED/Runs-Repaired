import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/c86ca99195be8152480bb1918cb5ec4f4045b00b.p', 'rb'))


def sanitize_regularizer_value(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return 0.0
    if np.isnan(v) or np.isinf(v) or v < 0.0:
        return 0.0
    return v


for key in ('l1', 'l2'):
    if key in data and data[key] is not None:
        data[key] = sanitize_regularizer_value(data[key])

tensorflow.keras.layers.ActivityRegularization(**data)