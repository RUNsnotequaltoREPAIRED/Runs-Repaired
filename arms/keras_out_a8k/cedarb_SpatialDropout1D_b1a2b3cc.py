import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/b1a2b3cc1d5d9df2c21c6063e7db06f22221283d.p', 'rb'))


def _to_scalar(value, default=None):
    if isinstance(value, np.ndarray):
        flat = value.ravel()
        return flat[0].item() if flat.size > 0 else default
    if isinstance(value, (list, tuple)):
        return _to_scalar(value[0], default) if len(value) > 0 else default
    return value


if isinstance(data, dict):
    for key in list(data.keys()):
        data[key] = _to_scalar(data[key], None)

if isinstance(data, dict) and 'rate' in data:
    try:
        rate = float(data['rate'])
    except (TypeError, ValueError):
        rate = 0.5
    data['rate'] = min(max(rate, 0.0), 1.0)

tensorflow.keras.layers.SpatialDropout1D(**data)