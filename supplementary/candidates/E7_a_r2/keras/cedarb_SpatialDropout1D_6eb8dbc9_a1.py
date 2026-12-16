import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/6eb8dbc9531c138d6ca2d0a06249217e3a2e3c51.p', 'rb'))


def _to_scalar(value):
    if isinstance(value, np.ndarray):
        if value.size == 1:
            return value.item()
        return value.ravel()[0]
    if isinstance(value, (list, tuple)):
        if len(value) == 1:
            return value[0]
        return value[0]
    return value


if 'rate' in data:
    data['rate'] = float(_to_scalar(data['rate']))

tensorflow.keras.layers.SpatialDropout1D(**data)