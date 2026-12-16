import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/5c8b0d5022b853d95c5d452cd9f14057a3faccd6.p', 'rb'))

if 'size' in data and data['size'] is not None:
    size = data['size']
    if isinstance(size, (int, np.integer)):
        size = (int(size), int(size), int(size))
    elif isinstance(size, (tuple, list)):
        if len(size) == 1:
            size = (int(size[0]), int(size[0]), int(size[0]))
        elif len(size) == 3:
            size = tuple(size)
        else:
            size = (2, 2, 2)
    else:
        size = (2, 2, 2)
    cleaned = []
    for s in size:
        try:
            v = int(s)
        except (TypeError, ValueError):
            v = 2
        if v <= 0:
            v = 2
        cleaned.append(v)
    size = tuple(cleaned)
    data['size'] = size

tensorflow.keras.layers.UpSampling3D(**data)