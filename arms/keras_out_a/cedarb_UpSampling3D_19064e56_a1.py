import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/19064e56e5fa5d81a9be98827126c8464061a737.p', 'rb'))


def _sanitize_size(value, default=(2, 2, 2)):
    if value is None:
        return default
    if isinstance(value, (int, np.integer)):
        value = (int(value), int(value), int(value))
        return value if all(v > 0 for v in value) else default
    try:
        size = tuple(int(v) for v in value)
    except Exception:
        return default
    if len(size) == 1:
        size = (size[0], size[0], size[0])
    if len(size) != 3 or any(v <= 0 for v in size):
        return default
    return size


if 'size' in data:
    data['size'] = _sanitize_size(data['size'])

tensorflow.keras.layers.UpSampling3D(**data)