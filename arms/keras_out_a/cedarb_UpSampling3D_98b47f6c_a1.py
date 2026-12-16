import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/98b47f6cb00fb3463c42a0d9121dde0f66b0a622.p', 'rb'))


def sanitize(value):
    if isinstance(value, dict):
        return {k: sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        seq = [sanitize(v) for v in value]
        if isinstance(value, tuple):
            return tuple(seq)
        return seq
    if isinstance(value, np.integer):
        return int(value)
    return value


data = sanitize(data)

if 'size' in data and data['size'] is not None:
    size = data['size']
    if isinstance(size, (int, np.integer)):
        data['size'] = max(1, int(size))
    elif isinstance(size, (list, tuple)):
        data['size'] = tuple(max(1, int(v)) for v in size)

tensorflow.keras.layers.UpSampling3D(**data)