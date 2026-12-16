import pickle
import numpy as np
import tensorflow


data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/a727588b70557da699d3d7f1c333ee32c82e75db.p', 'rb'))


def _to_scalar(value):
    if isinstance(value, np.ndarray):
        flat = value.flatten()
        if flat.size == 0:
            return 0.0
        return flat[0].item()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        if len(value) == 1:
            return _to_scalar(value[0])
        if len(value) > 1:
            return _to_scalar(value[0])
        return 0.0
    return value


data = {key: _to_scalar(val) for key, val in data.items()}
tensorflow.keras.layers.SpatialDropout1D(**data)