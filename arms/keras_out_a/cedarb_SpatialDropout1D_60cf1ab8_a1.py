import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/60cf1ab8664b7da32a66f9853a6a558dbd20fe6f.p', 'rb'))


def _sanitize(value):
    if isinstance(value, np.ndarray):
        if value.size == 1:
            return value.item()
        elif value.size > 1:
            return value.reshape(-1)[0].item()
        return value
    if isinstance(value, (list, tuple)) and len(value) == 1:
        return _sanitize(value[0])
    return value


data = {key: _sanitize(val) for key, val in data.items()}

tensorflow.keras.layers.SpatialDropout1D(**data)