import pickle
import numpy as np
import tensorflow


def _to_valid_float(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return 0.0
    if np.isnan(v) or np.isinf(v):
        return 0.0
    if v < 0.0:
        return 0.0
    if v > 1.0:
        return 0.5
    return v


data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/07f0603af1d8a8d86816d0ff3fd096c3bdc8c813.p', 'rb'))

if not isinstance(data, dict):
    data = {}

if 'rate' in data:
    data['rate'] = _to_valid_float(data['rate'])
else:
    data['rate'] = 0.5

if 'seed' in data:
    try:
        data['seed'] = int(data['seed'])
    except (TypeError, ValueError):
        data.pop('seed')

tensorflow.keras.layers.Dropout(**data)