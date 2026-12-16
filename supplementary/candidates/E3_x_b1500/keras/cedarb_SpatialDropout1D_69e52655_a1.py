import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/69e52655bd026325b1cb01c004dfbd6cf0b5c400.p', 'rb'))


def _sanitize_value(v):
    if isinstance(v, (list, tuple)):
        if len(v) == 1:
            return _sanitize_value(v[0])
        if len(v) == 0:
            return 0.5
        return [_sanitize_value(x) for x in v]
    if isinstance(v, np.ndarray):
        if v.size == 1:
            return v.item()
        if v.size == 0:
            return 0.5
        return v
    return v


kwargs = {k: _sanitize_value(v) for k, v in data.items()}

rate = kwargs.get('rate', 0.5)
if not isinstance(rate, (int, float, np.floating, np.integer)) or not (0.0 <= float(rate) <= 1.0):
    rate = 0.5
kwargs['rate'] = float(rate)

tensorflow.keras.layers.SpatialDropout1D(**kwargs)