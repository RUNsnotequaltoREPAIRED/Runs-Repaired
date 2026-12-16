import pickle
import numbers
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/98b47f6cb00fb3463c42a0d9121dde0f66b0a622.p', 'rb'))


def _sanitize_size_value(v):
    if isinstance(v, numbers.Integral) or isinstance(v, np.integer):
        v = int(v)
        if v <= 0:
            v = max(1, abs(v))
        return v
    return v


if 'size' in data and data['size'] is not None:
    size = data['size']
    if isinstance(size, (list, tuple)):
        data['size'] = tuple(_sanitize_size_value(v) for v in size)
    else:
        data['size'] = _sanitize_size_value(size)

tensorflow.keras.layers.UpSampling3D(**data)