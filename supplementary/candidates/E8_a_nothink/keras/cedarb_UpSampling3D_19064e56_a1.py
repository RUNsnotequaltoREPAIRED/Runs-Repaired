import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/19064e56e5fa5d81a9be98827126c8464061a737.p', 'rb'))

def sanitize(value):
    if isinstance(value, (tuple, list)):
        return tuple(sanitize(v) for v in value)
    if isinstance(value, (np.integer, int)):
        v = int(value)
        return v if v > 0 else 2
    return value

data = {k: sanitize(v) for k, v in data.items()}

tensorflow.keras.layers.UpSampling3D(**data)