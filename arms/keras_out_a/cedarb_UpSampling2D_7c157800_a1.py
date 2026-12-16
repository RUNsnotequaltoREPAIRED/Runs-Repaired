import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/7c157800c4ba73e560f80b34da65f9a64068e1f1.p', 'rb'))


def _sanitize_size_value(v):
    v = int(v)
    return v if v > 0 else 2


if 'size' in data and data['size'] is not None:
    size = data['size']
    if isinstance(size, (tuple, list)):
        size = tuple(_sanitize_size_value(v) for v in size)
    elif np.isscalar(size):
        size = _sanitize_size_value(size)
    data['size'] = size

tensorflow.keras.layers.UpSampling2D(**data)