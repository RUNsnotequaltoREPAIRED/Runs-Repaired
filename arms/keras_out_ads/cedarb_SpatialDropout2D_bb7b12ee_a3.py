import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/bb7b12ee273f70fa4447921d443580e598ab98f0.p', 'rb'))

def _to_scalar(v):
    if isinstance(v, np.ndarray):
        if v.size == 0:
            return 0.0
        return float(v.reshape(-1)[0])
    if isinstance(v, (list, tuple)):
        if len(v) == 0:
            return 0.0
        return float(v[0])
    return v

if isinstance(data, dict) and 'rate' in data:
    data['rate'] = _to_scalar(data['rate'])

tensorflow.keras.layers.SpatialDropout2D(**data)