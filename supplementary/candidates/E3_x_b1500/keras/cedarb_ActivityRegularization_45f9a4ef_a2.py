import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/45f9a4efd4ab13a3dd119dd929c4f99540619d59.p', 'rb'))


def _sanitize_regularizer_value(value):
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return value
    if value < 0:
        return abs(value)
    return value


for key in ('l1', 'l2'):
    if key in data and data[key] is not None:
        data[key] = _sanitize_regularizer_value(data[key])

tensorflow.keras.layers.ActivityRegularization(**data)