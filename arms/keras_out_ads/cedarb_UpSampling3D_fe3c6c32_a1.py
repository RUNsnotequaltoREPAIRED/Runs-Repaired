import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/fe3c6c32f54e7dea637dfd12190ac5c10bd6fdae.p', 'rb'))


def _sanitize(value):
    if isinstance(value, (tuple, list)):
        cleaned = []
        for v in value:
            iv = int(v)
            if iv <= 0:
                iv = abs(iv) if iv != 0 else 1
            cleaned.append(iv)
        return tuple(cleaned)
    iv = int(value)
    if iv <= 0:
        iv = abs(iv) if iv != 0 else 1
    return iv


if 'size' in data:
    data['size'] = _sanitize(data['size'])

tensorflow.keras.layers.UpSampling3D(**data)