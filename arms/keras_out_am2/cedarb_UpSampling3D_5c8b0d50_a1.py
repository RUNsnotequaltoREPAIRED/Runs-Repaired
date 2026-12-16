import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/5c8b0d5022b853d95c5d452cd9f14057a3faccd6.p', 'rb'))
if 'size' in data:
    size = data['size']
    sanitized = []
    for s in size:
        v = int(s)
        if v <= 0:
            v = 2
        sanitized.append(v)
    data['size'] = tuple(sanitized)
tensorflow.keras.layers.UpSampling3D(**data)