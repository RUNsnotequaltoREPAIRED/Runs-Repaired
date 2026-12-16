import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.MaxPool1D/d611913b8ded628484120029f07a0b83e7750c37.p', 'rb'))


def sanitize_int(value, default=None):
    if value is None:
        return default
    try:
        v = int(value)
    except (TypeError, ValueError):
        return default
    if np.isnan(v) or v <= 0 or v > 1000000:
        return default
    return v


if 'strides' in data:
    s = data['strides']
    if isinstance(s, (list, tuple, np.ndarray)):
        data['strides'] = tuple(sanitize_int(x) for x in s)
    else:
        data['strides'] = sanitize_int(s)

if 'pool_size' in data:
    p = data['pool_size']
    if isinstance(p, (list, tuple, np.ndarray)):
        data['pool_size'] = tuple(sanitize_int(x, default=1) for x in p)
    else:
        data['pool_size'] = sanitize_int(p, default=1)

if 'padding' in data and data['padding'] not in ('valid', 'same'):
    data['padding'] = 'valid'

data.pop('input', None)
data.pop('input_shape', None)

tensorflow.keras.layers.MaxPool1D(**data)