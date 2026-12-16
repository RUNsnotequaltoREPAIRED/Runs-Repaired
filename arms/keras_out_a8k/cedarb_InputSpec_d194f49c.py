import pickle

import numpy as np
import tensorflow


PICKLE_PATH = ('tools/cedar_corpus/generated_input/args/'
               'tensorflow/2.1.0/tf.keras.layers.InputSpec/'
               'd194f49c8bdf7057d5389b355824d9c11758edfc.p')


def _sanitize(value):
    if isinstance(value, dict):
        return {key: _sanitize(val) for key, val in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        items = [_sanitize(item) for item in value]
        return items if isinstance(value, list) else tuple(items)
    if isinstance(value, (complex, np.complexfloating)):
        value = value.real
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return int(value) if np.isfinite(value) else None
    return value


data = pickle.load(open(PICKLE_PATH, 'rb'))
data = _sanitize(data)
tensorflow.keras.layers.InputSpec(**data)