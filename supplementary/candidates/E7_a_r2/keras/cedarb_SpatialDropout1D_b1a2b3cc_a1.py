import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/b1a2b3cc1d5d9df2c21c6063e7db06f22221283d.p', 'rb'))


def _scalarize(value):
    try:
        arr = np.asarray(value)
    except Exception:
        return value
    if arr.size == 1:
        return arr.reshape(()).item()
    return value


fixed_data = {key: _scalarize(val) for key, val in data.items()}

tensorflow.keras.layers.SpatialDropout1D(**fixed_data)