import pickle
import numpy as np
import tensorflow


def _sanitize(data):
    data = dict(data)
    if 'size' in data:
        size = data['size']
        if isinstance(size, (int, np.integer)):
            size = (int(size),) * 3
        else:
            size = tuple(int(v) for v in size)
        if len(size) != 3:
            size = (size * 3)[:3]
        size = tuple(v if v > 0 else 1 for v in size)
        data['size'] = size
    return data


data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/98b47f6cb00fb3463c42a0d9121dde0f66b0a622.p', 'rb'))
tensorflow.keras.layers.UpSampling3D(**_sanitize(data))