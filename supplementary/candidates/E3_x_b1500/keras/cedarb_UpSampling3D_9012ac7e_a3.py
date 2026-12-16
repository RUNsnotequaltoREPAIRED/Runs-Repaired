import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/9012ac7e9cf9f4316e92a354bc8662302febd081.p', 'rb'))


def _sanitize_int(value, default=1):
    try:
        iv = int(value)
    except (TypeError, ValueError):
        return default
    if iv <= 0:
        return default
    return iv


if 'size' in data and data['size'] is not None:
    size = data['size']
    if isinstance(size, (tuple, list)):
        data['size'] = tuple(_sanitize_int(v) for v in size)
    else:
        data['size'] = _sanitize_int(size)

tensorflow.keras.layers.UpSampling3D(**data)