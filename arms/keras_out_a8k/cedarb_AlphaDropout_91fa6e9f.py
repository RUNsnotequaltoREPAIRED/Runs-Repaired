import pickle

import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/91fa6e9fa9ae649139e586dd92dbf7c72a559d70.p', 'rb'))

if not isinstance(data, dict):
    data = {}


def _to_float(value, default):
    try:
        array = np.asarray(value, dtype=np.float64)
        if array.size == 0:
            return default
        return float(array.ravel()[0])
    except (TypeError, ValueError):
        return default


def _to_shape(value):
    if value is None:
        return None
    try:
        array = np.asarray(value)
        if array.size == 0 or array.dtype.kind not in 'iuf':
            return None
        return tuple(max(int(dim), 1) for dim in array.ravel())
    except (TypeError, ValueError):
        return None


rate = _to_float(data.get('rate', 0.0), 0.0)
rate = min(max(rate, 0.0), 0.99)

noise_shape = _to_shape(data.get('noise_shape'))

seed = _to_float(data.get('seed'), -1.0)
seed = None if seed < 0 else int(seed)

tensorflow.keras.layers.AlphaDropout(rate=rate, noise_shape=noise_shape, seed=seed)