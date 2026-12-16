import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/a5ddc689419c9578ae64091e294e140853a095df.p', 'rb'))

def _coerce(value):
    value = np.asarray(value)
    if value.ndim == 0 or value.size == 1:
        return value.item()
    if value.ndim == 1:
        return [_coerce(v) for v in value]
    return [_coerce(v) for v in value]

def _fix(d):
    for k, v in d.items():
        if isinstance(v, dict):
            d[k] = _fix(v)
        elif isinstance(v, (list, tuple)):
            d[k] = type(v)(_coerce(v)) if isinstance(v, list) else tuple(_coerce(v))
        elif isinstance(v, np.ndarray):
            d[k] = _coerce(v)
    return d

tensorflow.keras.layers.SpatialDropout1D(**_fix(data))