import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AveragePooling2D/00d3977e5bf51f05999588351f6d10ec7857edeb.p', 'rb'))


def _sanitize(value):
    if isinstance(value, (list, tuple)):
        return type(value)(_sanitize(v) for v in value)
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, int) and not isinstance(value, bool) and value <= 0:
        return 1
    return value


data = {key: _sanitize(val) for key, val in data.items()}

tensorflow.keras.layers.AveragePooling2D(**data)