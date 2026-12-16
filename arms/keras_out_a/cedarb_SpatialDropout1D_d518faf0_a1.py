import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/d518faf08d3e66aab4b9db11eeb08c6dec753046.p', 'rb'))


def to_scalar(v):
    if isinstance(v, np.ndarray):
        flat = v.ravel()
        if flat.size == 0:
            return 0.0
        return flat[0].item()
    return v


data = {k: to_scalar(v) for k, v in data.items()}
tensorflow.keras.layers.SpatialDropout1D(**data)