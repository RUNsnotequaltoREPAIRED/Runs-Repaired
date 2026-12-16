import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/19064e56e5fa5d81a9be98827126c8464061a737.p', 'rb'))

def _sanitize_int(v, fallback=2):
    try:
        v = int(v)
    except (TypeError, ValueError):
        return fallback
    v = abs(v)
    if v == 0:
        return fallback
    # keep values small so layer construction stays valid
    return (v % 8) + 1

if 'size' in data and data['size'] is not None:
    size = data['size']
    if isinstance(size, (int, np.integer)):
        data['size'] = _sanitize_int(size)
    else:
        try:
            size = tuple(size)
        except TypeError:
            size = (size,)
        if len(size) != 3:
            size = (tuple(size) + (2, 2, 2))[:3]
        data['size'] = tuple(_sanitize_int(v) for v in size)
else:
    data['size'] = (2, 2, 2)

tensorflow.keras.layers.UpSampling3D(**data)