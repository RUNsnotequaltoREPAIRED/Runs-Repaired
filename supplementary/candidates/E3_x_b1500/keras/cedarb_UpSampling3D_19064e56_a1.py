import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/19064e56e5fa5d81a9be98827126c8464061a737.p', 'rb'))


def _sanitize_size(size, default=(2, 2, 2)):
    if size is None:
        return default
    if isinstance(size, (int, np.integer, float)):
        size = (size, size, size)
    try:
        size = tuple(size)
    except TypeError:
        return default
    if len(size) != 3:
        return default
    fixed = []
    for v in size:
        try:
            v = int(v)
        except (TypeError, ValueError):
            v = 2
        if v <= 0 or v > 100:
            v = 2
        fixed.append(v)
    return tuple(fixed)


if 'size' in data and data['size'] is not None:
    data['size'] = _sanitize_size(data['size'])

tensorflow.keras.layers.UpSampling3D(**data)