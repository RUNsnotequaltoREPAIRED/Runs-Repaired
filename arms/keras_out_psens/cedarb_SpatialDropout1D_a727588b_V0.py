import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/a727588b70557da699d3d7f1c333ee32c82e75db.p', 'rb'))


def _to_scalar(value):
    if isinstance(value, np.ndarray):
        flat = value.ravel()
        value = flat[0] if flat.size > 0 else 0.0
    return value


data = {key: _to_scalar(val) for key, val in data.items()}

if 'rate' in data:
    rate = float(data['rate'])
    data['rate'] = min(max(rate, 0.0), 1.0)

tensorflow.keras.layers.SpatialDropout1D(**data)