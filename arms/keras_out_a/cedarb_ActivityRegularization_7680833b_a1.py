import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/7680833b7a81abb6119853e795288b01bc70eccd.p', 'rb'))


def _sanitize_float_arg(value):
    """Ensure a regularization float argument is a finite, non-negative float."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return value
    if np.isnan(value) or np.isinf(value):
        return 0.0
    if value < 0.0:
        value = abs(value)
    return value


for _key in ('l1', 'l2'):
    if _key in data:
        data[_key] = _sanitize_float_arg(data[_key])

tensorflow.keras.layers.ActivityRegularization(**data)