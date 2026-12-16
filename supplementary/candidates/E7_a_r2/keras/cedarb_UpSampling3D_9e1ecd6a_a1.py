import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/9e1ecd6a56bcc4f17aa29d31f505275cca12ad98.p', 'rb'))


def _sanitize_size(value):
    if value is None:
        return None
    if isinstance(value, (list, tuple, np.ndarray)):
        sanitized = []
        for v in value:
            iv = int(v)
            if iv < 0:
                iv = abs(iv)
            if iv < 1:
                iv = 1
            sanitized.append(iv)
        return tuple(sanitized)
    iv = int(value)
    if iv < 0:
        iv = abs(iv)
    if iv < 1:
        iv = 1
    return iv


if 'size' in data:
    data['size'] = _sanitize_size(data['size'])

tensorflow.keras.layers.UpSampling3D(**data)