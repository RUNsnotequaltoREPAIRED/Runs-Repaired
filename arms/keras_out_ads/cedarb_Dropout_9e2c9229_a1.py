import pickle
import numpy as np
import tensorflow


def _to_scalar(v):
    if isinstance(v, np.ndarray):
        if v.size == 1:
            return v.item()
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    return v


data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/9e2c92295028b2b404fd5c2779d723a7a409284f.p', 'rb'))
data = {k: _to_scalar(v) for k, v in data.items()}
tensorflow.keras.layers.Dropout(**data)