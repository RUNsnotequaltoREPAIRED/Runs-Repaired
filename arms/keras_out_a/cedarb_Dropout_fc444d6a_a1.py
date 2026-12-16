import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/fc444d6a68eacb25890327f43ad81f61334d3e23.p', 'rb'))


def to_scalar(value):
    if isinstance(value, np.ndarray):
        flat = value.reshape(-1)
        if flat.size == 0:
            return 0
        return flat[0].item()
    if isinstance(value, (list, tuple)):
        if len(value) == 1:
            return to_scalar(value[0])
        return value
    return value


data = {key: to_scalar(val) for key, val in data.items()}

tensorflow.keras.layers.Dropout(**data)