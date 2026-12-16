import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/5cbbd7f1c2e5d86a6facbc3b45cee75210507393.p', 'rb'))


def _to_scalar(value):
    if value is None:
        return None
    arr = np.asarray(value)
    if arr.size == 0:
        return None
    return arr.ravel()[0].item()


if 'rate' in data:
    rate = _to_scalar(data['rate'])
    if rate is not None:
        data['rate'] = float(rate)
    else:
        data['rate'] = 0.5

if 'seed' in data and data['seed'] is not None:
    data['seed'] = int(_to_scalar(data['seed']))

tensorflow.keras.layers.SpatialDropout1D(**data)