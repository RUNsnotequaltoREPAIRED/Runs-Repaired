import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/9012ac7e9cf9f4316e92a354bc8662302febd081.p', 'rb'))

def sanitize(v):
    v = int(v)
    if v <= 0 or v > 1000:
        v = 1
    return v

for key, val in data.items():
    if key in ('size',):
        if isinstance(val, (int, np.integer)):
            data[key] = sanitize(val)
        elif isinstance(val, (tuple, list)):
            data[key] = tuple(sanitize(x) for x in val)

tensorflow.keras.layers.UpSampling3D(**data)