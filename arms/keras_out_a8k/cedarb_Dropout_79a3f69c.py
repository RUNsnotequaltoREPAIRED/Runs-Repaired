import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/79a3f69c1b073df0a16bdb47eb1b07c4e24cffaf.p', 'rb'))


def _sanitize(value):
    if isinstance(value, np.ndarray):
        if value.size == 1:
            return value.item()
        return value.ravel()[0]
    if isinstance(value, (list, tuple)) and len(value) > 0:
        return value[0]
    return value


data = {key: _sanitize(val) for key, val in data.items()}

tensorflow.keras.layers.Dropout(**data)