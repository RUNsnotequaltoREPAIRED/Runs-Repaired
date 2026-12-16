import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/bb7b12ee273f70fa4447921d443580e598ab98f0.p', 'rb'))

def _denumpify(v):
    if isinstance(v, np.ndarray):
        if v.ndim == 0:
            return v.item()
        if v.size == 1:
            return v.reshape(-1)[0].item()
        return [_denumpify(x) for x in v.tolist()]
    if isinstance(v, (list, tuple)):
        return type(v)(_denumpify(x) for x in v)
    if isinstance(v, dict):
        return {k: _denumpify(val) for k, val in v.items()}
    return v

data = _denumpify(data)

if 'rate' in data and isinstance(data['rate'], (list, tuple)):
    data['rate'] = float(data['rate'][0]) if len(data['rate']) == 1 else tuple(data['rate'])

tensorflow.keras.layers.SpatialDropout2D(**data)