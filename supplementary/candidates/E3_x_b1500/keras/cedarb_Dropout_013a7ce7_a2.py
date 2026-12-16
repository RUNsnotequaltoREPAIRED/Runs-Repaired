import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/013a7ce7b5aa1717151db7200266594f26f0b4e0.p', 'rb'))


def _sanitize_rate(value):
    if isinstance(value, (list, tuple, np.ndarray)):
        value = value[0] if len(value) else 0.0
    try:
        value = float(value)
    except (TypeError, ValueError):
        value = 0.0
    if np.isnan(value) or np.isinf(value):
        value = 0.0
    value = min(max(value, 0.0), 1.0)
    return value


if 'rate' in data:
    data['rate'] = _sanitize_rate(data['rate'])
else:
    data['rate'] = 0.0

tensorflow.keras.layers.Dropout(**data)